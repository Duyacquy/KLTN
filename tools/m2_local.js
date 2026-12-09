// Phân tích local M2 (+ thử M3) từ results/m2_dump + results/scd_dump. Chạy: node tools/m2_local.js [zscsd|stance]
// (1) M2 trên cặp có nhãn: từng seed / TB / ensemble 3 seed; so với luật đa số và quan hệ suy từ LRKF v1;
//     bootstrap THEO TARGET (cặp trong một cây không độc lập).
// (2) M3: chia người dùng mỗi target thành 2 phe (phân hoạch đồ thị có dấu: phổ + tinh chỉnh cục bộ), trọng số cạnh
//     từ M2 (log((1-p)/p), dương = cùng phe), cùng người = cùng phe (gộp nút theo user). So với chia phe chỉ từ cấu trúc
//     (mọi cạnh trả lời = khác phe, như COD) và cạnh nhãn thật (trần của phân hoạch).
//     Độ thuần phe = % nút F/A đúng hướng khi mỗi thành phần liên thông được chọn hướng ORACLE (1 bit / thành phần).
// (3) Pipeline thử: Neutral theo LRKF; chiều = phe × hướng thành phần (oracle = trần M4 | bằng chứng LRKF | LRKF + NLI).
const fs = require('fs');
const path = require('path');
const ROOT = path.resolve(__dirname, '..');
const J = f => JSON.parse(fs.readFileSync(path.join(ROOT, f), 'utf8'));
const DS = process.argv[2] ? [process.argv[2]] : ['zscsd', 'stance'];
const SCD = { zscsd: 'results/scd_dump/scd_dump_zh_LRKFv1_seed1234.json', stance: 'results/scd_dump/scd_dump_en_LRKFv1_seed42.json' };
const NB = 1000;   // số lần bootstrap

// ---------- tiện ích ----------
let _s = 12345;
const rnd = () => ((_s = (_s * 1103515245 + 12345) % 2147483648) / 2147483648);
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
const std = a => { const m = mean(a); return Math.sqrt(mean(a.map(x => (x - m) ** 2))); };
const f = (x, d = 2) => (Number.isFinite(x) ? x.toFixed(d) : 'nan');
const ms = a => `${f(mean(a))} ± ${f(std(a))}`;
const pad = (s, n) => String(s).padEnd(n);
function f1bin(y, yh) {        // macro-F1 2 lớp
  let r = 0;
  for (const c of [0, 1]) {
    let tp = 0, fp = 0, fn = 0;
    for (let i = 0; i < y.length; i++) { if (yh[i] === c && y[i] === c) tp++; else if (yh[i] === c) fp++; else if (y[i] === c) fn++; }
    r += tp ? 2 * tp / (2 * tp + fp + fn) : 0;
  }
  return 50 * r;
}
function f1macro3(y, yh) {     // macro-F1 3 lớp + F1 từng lớp
  const per = [0, 1, 2].map(c => {
    let tp = 0, fp = 0, fn = 0;
    for (let i = 0; i < y.length; i++) { if (yh[i] === c && y[i] === c) tp++; else if (yh[i] === c) fp++; else if (y[i] === c) fn++; }
    return tp ? 200 * tp / (2 * tp + fp + fn) : 0;
  });
  return { mf1: mean(per), per, acc: 100 * mean(y.map((v, i) => +(v === yh[i]))) };
}
function auc(y, s) {
  const idx = s.map((v, i) => i).sort((a, b) => s[a] - s[b]);
  let rank = 0, sumPos = 0, nPos = 0, i = 0;
  while (i < idx.length) {
    let j = i; while (j + 1 < idx.length && s[idx[j + 1]] === s[idx[i]]) j++;
    const r = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) if (y[idx[k]] === 1) { sumPos += r; nPos++; }
    i = j + 1;
  }
  const nNeg = y.length - nPos;
  return nPos && nNeg ? 100 * (sumPos - nPos * (nPos + 1) / 2) / (nPos * nNeg) : NaN;
}
const pairMetrics = (y, p) => ({ mf1: f1bin(y, p.map(v => +(v >= 0.5))), acc: 100 * mean(y.map((v, i) => +(v === +(p[i] >= 0.5)))), auc: auc(y, p) });

// ---------- M3: phân hoạch đồ thị có dấu ----------
function partition(users, W) {   // W: Map u -> Map v -> w (đối xứng). Trả: Map u -> {s: ±1, comp}
  const out = new Map(); let comp = 0;
  const seen = new Set();
  for (const u0 of users) {
    if (seen.has(u0)) continue;
    const C = [], st = [u0]; seen.add(u0);
    while (st.length) { const u = st.pop(); C.push(u); for (const [v, w] of (W.get(u) || new Map())) if (w !== 0 && !seen.has(v)) { seen.add(v); st.push(v); } }
    comp++;
    if (C.length === 1) { out.set(C[0], { s: 0, comp, size: 1 }); continue; }
    const id = new Map(C.map((u, i) => [u, i])), n = C.length;
    let c = 0; for (const u of C) { let r = 0; for (const [, w] of W.get(u)) r += Math.abs(w); c = Math.max(c, r); }
    let x = C.map((_, i) => Math.sin(i + 1));                       // lặp lũy thừa trên (W + cI) -> vector riêng lớn nhất
    for (let it = 0; it < 300; it++) {
      const y = x.map((xi) => c * xi);
      C.forEach((u, i) => { for (const [v, w] of W.get(u)) y[i] += w * x[id.get(v)]; });
      const nr = Math.hypot(...y) || 1; x = y.map(v => v / nr);
    }
    const s = x.map(v => (v >= 0 ? 1 : -1));
    for (let it = 0; it < 50; it++) {                                // tinh chỉnh cục bộ: lật nút nếu tăng Σ w s_u s_v
      let ch = 0;
      C.forEach((u, i) => { let h = 0; for (const [v, w] of W.get(u)) h += w * s[id.get(v)]; const ns = h >= 0 ? 1 : -1; if (h !== 0 && ns !== s[i]) { s[i] = ns; ch++; } });
      if (!ch) break;
    }
    C.forEach((u, i) => out.set(u, { s: s[i], comp, size: n }));
  }
  return out;
}

for (const ds of DS) {
  const M = J(`results/m2_dump/m2_dump_${ds}.json`), S = J(SCD[ds]);
  const V = M.best_variant, seeds = M.seeds;
  console.log('\n' + '='.repeat(104) + `\nDATASET ${ds} — biến thể M2 chọn theo dev: ${V} ; seed ${seeds.join('/')}\n` + '='.repeat(104));

  // ================= (1) M2 trên cặp có nhãn =================
  for (const sp of ['dev', 'test']) {
    const meta = M.meta[sp], nodes = S[sp];
    const L = meta.map((p, i) => [p, i]).filter(([p]) => p.y !== null);
    const y = L.map(([p]) => p.y), tg = L.map(([p]) => nodes[p.idx].target);
    const dOf = v => v.P[0] - v.P[1];
    const lrkf = L.map(([p]) => { const c = nodes[p.idx], pr = nodes[c.parent]; return 0.5 - 0.5 * Math.sign(dOf(c)) * Math.sign(dOf(pr)) + 1e-6 * (-dOf(c) * dOf(pr)); });
    const lrkfScore = L.map(([p]) => { const c = nodes[p.idx], pr = nodes[c.parent]; return -dOf(c) * dOf(pr); });
    console.log(`\n(1) M2 — ${sp.toUpperCase()}: ${L.length} cặp có nhãn, khác phe ${f(100 * mean(y), 1)}%, ${new Set(tg).size} target`);
    console.log(`  ${pad('Phương pháp', 34)}| ${pad('mF1', 15)}| ${pad('Acc', 15)}| AUC`);
    const lr = { mf1: f1bin(y, lrkf.map(v => +(v >= 0.5))), acc: 100 * mean(y.map((v, i) => +(v === +(lrkf[i] >= 0.5)))), auc: auc(y, lrkfScore) };
    console.log(`  ${pad('Suy từ dự đoán LRKF v1', 34)}| ${pad(f(lr.mf1), 15)}| ${pad(f(lr.acc), 15)}| ${f(lr.auc)}`);
    const ens = {};
    for (const v of M.variants) {
      const P = seeds.map(s => L.map(([, i]) => M.prob[`${v}|${s}`][sp][i]));
      const per = P.map(p => pairMetrics(y, p));
      ens[v] = L.map((_, k) => mean(P.map(p => p[k])));
      const e = pairMetrics(y, ens[v]);
      console.log(`  ${pad(`M2 ${v} (TB 3 seed)`, 34)}| ${pad(ms(per.map(r => r.mf1)), 15)}| ${pad(ms(per.map(r => r.acc)), 15)}| ${ms(per.map(r => r.auc))}`);
      console.log(`  ${pad(`M2 ${v} (ensemble 3 seed)`, 34)}| ${pad(f(e.mf1), 15)}| ${pad(f(e.acc), 15)}| ${f(e.auc)}`);
    }
    if (sp === 'test') {   // bootstrap theo target: M2 (ensemble, biến thể chọn) − LRKF
      const T = [...new Set(tg)], byT = new Map(T.map(t => [t, []]));
      tg.forEach((t, k) => byT.get(t).push(k));
      const dm = [], da = [];
      for (let b = 0; b < NB; b++) {
        const ks = []; for (let j = 0; j < T.length; j++) ks.push(...byT.get(T[Math.floor(rnd() * T.length)]));
        const yy = ks.map(k => y[k]); if (new Set(yy).size < 2) continue;
        const pm = ks.map(k => ens[V][k]), pl = ks.map(k => lrkf[k]);
        dm.push(f1bin(yy, pm.map(v => +(v >= 0.5))) - f1bin(yy, pl.map(v => +(v >= 0.5))));
        da.push(auc(yy, pm) - auc(yy, ks.map(k => lrkfScore[k])));
      }
      dm.sort((a, b) => a - b); da.sort((a, b) => a - b);
      const ci = a => `[${f(a[Math.floor(0.025 * a.length)])}, ${f(a[Math.floor(0.975 * a.length)])}]`;
      console.log(`  Bootstrap theo target (${NB} lần), M2 ${V} ensemble − LRKF: ΔmF1 ${f(mean(dm))} CI95 ${ci(dm)} ; ΔAUC ${f(mean(da))} CI95 ${ci(da)}`);
    }
  }

  // ================= (2)+(3) M3 + pipeline =================
  for (const sp of ['dev', 'test']) {
    const meta = M.meta[sp], nodes = S[sp];
    const targets = [...new Set(nodes.map(v => v.target))];
    const edgeSets = {                                       // tên -> hàm(i cặp, seed) -> trọng số (dương = cùng phe)
      'cấu trúc (mọi trả lời = khác phe)': () => -1,
      [`M2 ${V}`]: (i, s) => { const p = Math.min(Math.max(M.prob[`${V}|${s}`][sp][i], 1e-3), 1 - 1e-3); return Math.log((1 - p) / p); },
      'cạnh NHÃN THẬT (trần phân hoạch)': i => (meta[i].y === null ? 0 : (meta[i].y ? -3 : 3)),
    };
    const gold = nodes.map(v => v.label), dir = v => (v.label === 0 ? 1 : v.label === 1 ? -1 : 0);
    const evidence = { LRKF: v => v.P[0] - v.P[1], 'LRKF+NLI(μ=.5)': v => v.P[0] - v.P[1] + 0.5 * v.nli_stance };
    const base = nodes.map(v => { const a = v.P.indexOf(Math.max(...v.P)); return a; });
    const baseRes = f1macro3(gold, base);
    const fa = nodes.map((v, i) => i).filter(i => gold[i] !== 2);
    const baseDir = 100 * mean(fa.map(i => +(Math.sign(nodes[i].P[0] - nodes[i].P[1]) === dir(nodes[i]))));
    console.log(`\n(2)+(3) M3 — ${sp.toUpperCase()}: ${nodes.length} nút, ${fa.length} nút F/A, ${targets.length} target. ` +
      `LRKF v1: Macro-F1 ${f(baseRes.mf1)} (F ${f(baseRes.per[0])} A ${f(baseRes.per[1])} N ${f(baseRes.per[2])}), đúng chiều F/A ${f(baseDir, 1)}%`);
    console.log(`  ${pad('Cạnh', 36)}| ${pad('phủ F/A', 8)}| ${pad('#tp ≥2', 7)}| ${pad('thuần(oracle)', 14)}| ${pad('MF1 oracle-hướng', 17)}| ${pad('MF1 hướng LRKF', 16)}| ${pad('MF1 LRKF+NLI', 14)}| tp đúng hướng (LRKF+NLI)`);
    for (const [name, wfn] of Object.entries(edgeSets)) {
      const runSeeds = name.startsWith('M2') ? seeds : [seeds[0]];
      const acc = { cov: [], ncomp: [], pur: [], or: [], ev0: [], ev1: [], bit: [] };
      for (const s of runSeeds) {
        const camp = new Array(nodes.length).fill(null);   // {s, key}
        for (const t of targets) {
          const W = new Map(), add = (a, b, w) => { if (!W.has(a)) W.set(a, new Map()); W.get(a).set(b, (W.get(a).get(b) || 0) + w); };
          const users = new Set(nodes.filter(v => v.target === t).map(v => String(v.user)));
          meta.forEach((p, i) => {
            const c = nodes[p.idx]; if (c.target !== t) return;
            const a = String(c.user), b = String(c.parent_user); if (a === b) return;
            const w = wfn(i, s); if (!w) return; users.add(b); add(a, b, w); add(b, a, w);
          });
          const part = partition([...users], W);
          nodes.forEach((v, i) => { if (v.target !== t) return; const q = part.get(String(v.user)); if (q && q.size >= 2) camp[i] = { s: q.s, key: t + '#' + q.comp }; });
        }
        // hướng mỗi thành phần
        const keys = new Map();
        nodes.forEach((v, i) => { if (!camp[i]) return; const k = camp[i].key; if (!keys.has(k)) keys.set(k, { or: 0, e0: 0, e1: 0 }); const o = keys.get(k);
          o.or += camp[i].s * dir(v); o.e0 += camp[i].s * evidence.LRKF(v); o.e1 += camp[i].s * evidence['LRKF+NLI(μ=.5)'](v); });
        const pred = mode => nodes.map((v, i) => {
          if (base[i] === 2) return 2;
          let d;
          if (camp[i]) { const o = keys.get(camp[i].key)[mode]; d = camp[i].s * (o >= 0 ? 1 : -1); } else d = Math.sign(v.P[0] - v.P[1]) || 1;
          return d > 0 ? 0 : 1;
        });
        const camped = fa.filter(i => camp[i]);
        acc.cov.push(100 * camped.length / fa.length);
        acc.ncomp.push(keys.size);
        acc.pur.push(100 * mean(camped.map(i => +(camp[i].s * (keys.get(camp[i].key).or >= 0 ? 1 : -1) === dir(nodes[i])))));
        acc.or.push(f1macro3(gold, pred('or')).mf1);
        acc.ev0.push(f1macro3(gold, pred('e0')).mf1);
        acc.ev1.push(f1macro3(gold, pred('e1')).mf1);
        let ok = 0, tot = 0; for (const o of keys.values()) { if (o.or === 0) continue; tot++; ok += +((o.e1 >= 0) === (o.or >= 0)); }
        acc.bit.push(`${ok}/${tot}`);
      }
      const show = a => (a.length > 1 ? ms(a) : f(a[0]));
      console.log(`  ${pad(name, 36)}| ${pad(f(mean(acc.cov), 1) + '%', 8)}| ${pad(Math.round(mean(acc.ncomp)), 7)}| ${pad(show(acc.pur), 14)}| ${pad(show(acc.or), 17)}| ${pad(show(acc.ev0), 16)}| ${pad(show(acc.ev1), 14)}| ${acc.bit.join(' ')}`);
    }
  }
}
console.log('\nGhi chú: "thuần(oracle)" = % nút F/A (thuộc thành phần ≥2 người) đúng chiều khi mỗi thành phần lấy hướng oracle (1 bit) = trần M3+M4;' +
  '\n"MF1 oracle-hướng" = Macro-F1 3 lớp (Neutral theo LRKF) với hướng oracle; "hướng LRKF"/"LRKF+NLI" = hướng thành phần từ Σ phe × bằng chứng (hợp lệ, không nhãn).');
