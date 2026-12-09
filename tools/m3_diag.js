// CHẨN ĐOÁN M3: M3 (chia phe) có làm hỏng thông tin của M2 không, hay giả định nào sai?
// Chạy: node tools/m3_diag.js [zscsd|stance]. Đọc results/m2_dump + results/scd_dump (giống tools/m2_local.js).
// (A) Cấu trúc đồ thị người dùng: có chu trình (dư thừa để "bỏ phiếu" sửa lỗi) hay gần như cây?
// (B) Độ đúng TỪNG CẠNH (cặp có nhãn): M2 thô vs quan hệ SUY RA từ cách chia phe của M3 -> M3 làm tốt lên hay tệ đi?
// (C) Thuật toán chia có tìm được nghiệm tốt? So với 100 lần khởi tạo ngẫu nhiên + tinh chỉnh.
// (D) Các cách đặt trọng số cạnh (log-odds, chặn, cứng, hiệu chỉnh prior, bỏ cạnh có người trung lập...).
// (E) Giả định gộp theo người dùng: trần độ thuần nếu chia phe hoàn hảo theo người dùng.
const fs = require('fs');
const path = require('path');
const ROOT = path.resolve(__dirname, '..');
const J = f => JSON.parse(fs.readFileSync(path.join(ROOT, f), 'utf8'));
const DS = process.argv[2] ? [process.argv[2]] : ['zscsd', 'stance'];
const SCD = { zscsd: 'results/scd_dump/scd_dump_zh_LRKFv1_seed1234.json', stance: 'results/scd_dump/scd_dump_en_LRKFv1_seed42.json' };
let _s = 7;
const rnd = () => ((_s = (_s * 1103515245 + 12345) % 2147483648) / 2147483648);
const mean = a => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : NaN);
const std = a => { const m = mean(a); return Math.sqrt(mean(a.map(x => (x - m) ** 2))); };
const f = (x, d = 1) => (Number.isFinite(x) ? x.toFixed(d) : 'nan');
const ms = a => (a.length > 1 ? `${f(mean(a))}±${f(std(a))}` : f(a[0]));
const pad = (s, n) => String(s).padEnd(n);

// ---- đồ thị + phân hoạch ----
function components(V, W) {
  const seen = new Set(), comps = [];
  for (const u0 of V) {
    if (seen.has(u0)) continue;
    const C = [], st = [u0]; seen.add(u0);
    while (st.length) { const u = st.pop(); C.push(u); for (const [v, w] of (W.get(u) || new Map())) if (w !== 0 && !seen.has(v)) { seen.add(v); st.push(v); } }
    comps.push(C);
  }
  return comps;
}
const objective = (C, W, s) => { let o = 0; for (const u of C) for (const [v, w] of W.get(u) || []) if (w) o += w * s.get(u) * s.get(v); return o / 2; };
function greedy(C, W, s) {
  for (let it = 0; it < 100; it++) {
    let ch = 0;
    for (const u of C) { let h = 0; for (const [v, w] of W.get(u) || []) if (w) h += w * s.get(v); const ns = h >= 0 ? 1 : -1; if (h !== 0 && ns !== s.get(u)) { s.set(u, ns); ch++; } }
    if (!ch) break;
  }
  return s;
}
function spectral(C, W) {
  const id = new Map(C.map((u, i) => [u, i]));
  let c = 0; for (const u of C) { let r = 0; for (const [, w] of W.get(u) || []) r += Math.abs(w); c = Math.max(c, r); }
  let x = C.map((_, i) => Math.sin(i + 1));
  for (let it = 0; it < 300; it++) {
    const y = x.map(xi => c * xi);
    C.forEach((u, i) => { for (const [v, w] of W.get(u) || []) if (w) y[i] += w * x[id.get(v)]; });
    const nr = Math.hypot(...y) || 1; x = y.map(v => v / nr);
  }
  return greedy(C, W, new Map(C.map((u, i) => [u, x[i] >= 0 ? 1 : -1])));
}
function bestRestart(C, W, n = 100) {
  let best = null, bo = -Infinity;
  for (let r = 0; r < n; r++) {
    const s = greedy(C, W, new Map(C.map(u => [u, rnd() < 0.5 ? 1 : -1])));
    const o = objective(C, W, s); if (o > bo + 1e-9) { bo = o; best = new Map(s); }
  }
  return { s: best, o: bo };
}
function bridges(C, W) {     // cạnh cầu (không nằm trên chu trình nào) — Tarjan
  const disc = new Map(), low = new Map(), out = new Set(); let t = 0;
  const dfs = (u, p) => {
    disc.set(u, t); low.set(u, t); t++;
    for (const [v, w] of W.get(u) || []) {
      if (!w) continue;
      if (!disc.has(v)) { dfs(v, u); low.set(u, Math.min(low.get(u), low.get(v))); if (low.get(v) > disc.get(u)) out.add(u < v ? u + '|' + v : v + '|' + u); }
      else if (v !== p) low.set(u, Math.min(low.get(u), disc.get(v)));
    }
  };
  for (const u of C) if (!disc.has(u)) dfs(u, null);
  return out;
}

for (const ds of DS) {
  const M = J(`results/m2_dump/m2_dump_${ds}.json`), S = J(SCD[ds]);
  const V2 = M.best_variant, seeds = M.seeds;
  const trainPairs = M.results ? null : null; void trainPairs;
  const prior = { zscsd: 0.802, stance: 0.523 }[ds];          // % khác phe trên TRAIN (cặp có nhãn)
  console.log('\n' + '='.repeat(100) + `\n${ds} — M2 ${V2}, seed ${seeds.join('/')}\n` + '='.repeat(100));
  for (const sp of ['dev', 'test']) {
    const meta = M.meta[sp], nodes = S[sp];
    const dir = v => (v.label === 0 ? 1 : v.label === 1 ? -1 : 0);
    const lrkfN = v => v.P.indexOf(Math.max(...v.P)) === 2;
    const targets = [...new Set(nodes.map(v => v.target))];
    const pairsOf = new Map(targets.map(t => [t, []]));
    meta.forEach((p, i) => { const c = nodes[p.idx]; const a = String(c.user), b = String(c.parent_user); if (a !== b) pairsOf.get(c.target).push({ i, a, b, y: p.y, c, par: c.parent >= 0 ? nodes[c.parent] : null }); });
    console.log(`\n### ${sp.toUpperCase()}`);

    // (E) trần gộp theo người dùng
    let ok = 0, tot = 0;
    for (const t of targets) {
      const byU = new Map();
      nodes.forEach(v => { if (v.target === t && dir(v)) { const u = String(v.user); byU.set(u, (byU.get(u) || 0) + dir(v)); } });
      nodes.forEach(v => { if (v.target === t && dir(v)) { tot++; const m = byU.get(String(v.user)); ok += +(m === 0 ? 0.5 : Math.sign(m) === dir(v)); } });
    }
    console.log(`(E) Gộp theo người dùng: nếu mỗi người lấy chiều ĐA SỐ (nhãn thật) của chính họ -> đúng ${f(100 * ok / tot)}% nút F/A (trần của giả định).`);

    // (A) cấu trúc đồ thị
    {
      let V = 0, E = 0, Cn = 0, multi = 0, labBridge = 0, lab = 0;
      for (const t of targets) {
        const W = new Map(), add = (a, b) => { if (!W.has(a)) W.set(a, new Map()); W.get(a).set(b, (W.get(a).get(b) || 0) + 1); };
        for (const p of pairsOf.get(t)) { add(p.a, p.b); add(p.b, p.a); }
        const comps = components([...W.keys()], W);
        const br = new Set(); comps.forEach(C => bridges(C, W).forEach(x => br.add(x)));
        V += W.size; Cn += comps.length; for (const [u, m] of W) for (const [v, c] of m) if (u < v) { E++; if (c > 1) multi++; }
        for (const p of pairsOf.get(t)) if (p.y !== null) { lab++; labBridge += +br.has(p.a < p.b ? p.a + '|' + p.b : p.b + '|' + p.a); }
      }
      console.log(`(A) Đồ thị người dùng: ${V} người, ${E} cặp người có cạnh (${multi} cặp trả lời nhau >1 lần), ${Cn} thành phần; ` +
        `số chu trình độc lập E−V+C = ${E - V + Cn} (${f((E - V + Cn) / targets.length)} / target). ` +
        `Cặp có nhãn nằm trên CẠNH CẦU (không chu trình nào -> M3 không thể sửa): ${f(100 * labBridge / lab)}%`);
    }

    // trọng số
    const lo = (p) => { p = Math.min(Math.max(p, 1e-3), 1 - 1e-3); return Math.log((1 - p) / p); };
    const shift = Math.log((1 - prior) / prior);   // hiệu chỉnh prior: M2 train với trọng số lớp cân bằng -> p bị kéo về 50/50
    const WT = {
      'cấu trúc (−1)': () => -1,
      'M2 log-odds (bản đã chạy)': (p) => lo(p.prob),
      'M2 log-odds chặn |w|≤1': (p) => Math.max(-1, Math.min(1, lo(p.prob))),
      'M2 cứng ±1 (ngưỡng .5)': (p) => (p.prob >= 0.5 ? -1 : 1),
      'M2 log-odds + prior train': (p) => lo(p.prob) + shift,
      'M2 + prior, bỏ cạnh LRKF-Neutral': (p) => ((lrkfN(p.c) || (p.par && lrkfN(p.par))) ? 0 : lo(p.prob) + shift),
      'nhãn thật ±3, còn lại M2+prior': (p) => (p.y === null ? lo(p.prob) + shift : (p.y ? -3 : 3)),
    };
    console.log(`(B)(D) Độ đúng CẠNH trên cặp có nhãn và độ thuần phe (oracle 1 bit/thành phần). Prior khác phe train = ${prior}.`);
    console.log(`  ${pad('Trọng số cạnh', 36)}| ${pad('M2 thô: đúng cạnh', 18)}| ${pad('Sau M3: đúng cạnh', 18)}| ${pad('cạnh M3 lật đúng→sai / sai→đúng', 32)}| ${pad('thuần', 10)}| C: restart tốt hơn (% tp, thuần)`);
    for (const [name, wf] of Object.entries(WT)) {
      const R = { raw: [], m3: [], fl: [], pur: [], rs: [] };
      for (const sd of (name.startsWith('cấu') ? [seeds[0]] : seeds)) {
        const prob = M.prob[`${V2}|${sd}`][sp];
        let raw = 0, m3 = 0, n = 0, g2b = 0, b2g = 0, pOk = 0, pTot = 0, better = 0, comps = 0, pOkR = 0;
        for (const t of targets) {
          const W = new Map(), add = (a, b, w) => { if (!W.has(a)) W.set(a, new Map()); W.get(a).set(b, (W.get(a).get(b) || 0) + w); };
          for (const p of pairsOf.get(t)) { p.prob = prob[p.i]; const w = wf(p); if (w) { add(p.a, p.b, w); add(p.b, p.a, w); } }
          const s = new Map(), sR = new Map(), compOf = new Map();
          for (const C of components([...W.keys()], W)) {
            if (C.length < 2) continue;
            const a = spectral(C, W), b = bestRestart(C, W, 100);
            comps++; if (b.o > objective(C, W, a) + 1e-6) better++;
            C.forEach(u => { s.set(u, a.get(u)); sR.set(u, b.s.get(u)); compOf.set(u, C[0]); });
          }
          for (const p of pairsOf.get(t)) {
            if (p.y === null) continue;
            n++; const rw = name.startsWith('cấu') ? p.y === 1 : +(prob[p.i] >= 0.5) === p.y; raw += rw;
            if (s.has(p.a) && s.has(p.b)) { const mw = +(s.get(p.a) !== s.get(p.b)) === p.y; m3 += mw; if (rw && !mw) g2b++; if (!rw && mw) b2g++; } else m3 += rw;
          }
          for (const sol of [[s, 0], [sR, 1]]) {   // độ thuần với hướng oracle mỗi thành phần
            const o = new Map();
            nodes.forEach(v => { if (v.target !== t || !dir(v)) return; const u = String(v.user); if (!sol[0].has(u)) return; const k = compOf.get(u); o.set(k, (o.get(k) || 0) + sol[0].get(u) * dir(v)); });
            nodes.forEach(v => { if (v.target !== t || !dir(v)) return; const u = String(v.user); if (!sol[0].has(u)) return; const ok2 = +(sol[0].get(u) * (o.get(compOf.get(u)) >= 0 ? 1 : -1) === dir(v));
              if (sol[1]) pOkR += ok2; else { pOk += ok2; pTot++; } });
          }
        }
        R.raw.push(100 * raw / n); R.m3.push(100 * m3 / n); R.fl.push(`${g2b}/${b2g}`); R.pur.push(100 * pOk / pTot);
        R.rs.push(`${f(100 * better / comps, 0)}%,${f(100 * pOkR / pTot)}`);
      }
      console.log(`  ${pad(name, 36)}| ${pad(ms(R.raw), 18)}| ${pad(ms(R.m3), 18)}| ${pad(R.fl.join(' '), 32)}| ${pad(ms(R.pur), 10)}| ${R.rs.join(' ')}`);
    }
  }
}
console.log('\nGhi chú: "M2 thô: đúng cạnh" ở dòng cấu trúc = độ đúng của luật luôn khác phe. "Sau M3" = quan hệ suy ra từ phe (khác phe nếu s_a ≠ s_b).' +
  '\n"lật đúng→sai / sai→đúng" = số cặp M3 làm hỏng / sửa được so với M2 thô (từng seed). "C" = % thành phần mà 100 lần khởi tạo ngẫu nhiên' +
  '\ntìm được điểm Σw·s·s CAO HƠN nghiệm phổ+tinh chỉnh, và độ thuần của nghiệm tốt nhất đó.');
