// Bootstrap THEO TARGET cho chênh lệch độ thuần phe: M2+M3 (pair+ctx, 3 seed) − luật cấu trúc (mọi trả lời = khác phe).
// Độ thuần = % nút F/A (thuộc thành phần ≥2 người) đúng chiều khi mỗi thành phần lấy hướng oracle (giống tools/m2_local.js).
// Chạy từ gốc repo: node tools/m3_bootstrap.js
const fs = require('fs');
const J = f => JSON.parse(fs.readFileSync(f, 'utf8'));
const SCD = { zscsd: 'results/scd_dump/scd_dump_zh_LRKFv1_seed1234.json', stance: 'results/scd_dump/scd_dump_en_LRKFv1_seed42.json' };
let _s = 2024; const rnd = () => ((_s = (_s * 1103515245 + 12345) % 2147483648) / 2147483648);
const NB = 2000;

function partition(users, W) {
  const out = new Map(), seen = new Set(); let comp = 0;
  for (const u0 of users) {
    if (seen.has(u0)) continue;
    const C = [], st = [u0]; seen.add(u0);
    while (st.length) { const u = st.pop(); C.push(u); for (const [v, w] of (W.get(u) || new Map())) if (w && !seen.has(v)) { seen.add(v); st.push(v); } }
    comp++;
    if (C.length < 2) continue;
    const id = new Map(C.map((u, i) => [u, i]));
    let c = 0; for (const u of C) { let r = 0; for (const [, w] of W.get(u)) r += Math.abs(w); c = Math.max(c, r); }
    let x = C.map((_, i) => Math.sin(i + 1));
    for (let it = 0; it < 300; it++) { const y = x.map(v => c * v); C.forEach((u, i) => { for (const [v, w] of W.get(u)) if (w) y[i] += w * x[id.get(v)]; }); const n = Math.hypot(...y) || 1; x = y.map(v => v / n); }
    const s = x.map(v => (v >= 0 ? 1 : -1));
    for (let it = 0; it < 50; it++) { let ch = 0; C.forEach((u, i) => { let h = 0; for (const [v, w] of W.get(u)) if (w) h += w * s[id.get(v)]; const ns = h >= 0 ? 1 : -1; if (h && ns !== s[i]) { s[i] = ns; ch++; } }); if (!ch) break; }
    C.forEach((u, i) => out.set(u, { s: s[i], comp }));
  }
  return out;
}
// trả Map target -> [số nút đúng, tổng nút] cho một hàm trọng số
function purityByTarget(meta, nodes, wfn) {
  const dir = v => (v.label === 0 ? 1 : v.label === 1 ? -1 : 0);
  const res = new Map();
  for (const t of new Set(nodes.map(v => v.target))) {
    const W = new Map(), add = (a, b, w) => { if (!W.has(a)) W.set(a, new Map()); W.get(a).set(b, (W.get(a).get(b) || 0) + w); };
    meta.forEach((p, i) => { const c = nodes[p.idx]; if (c.target !== t) return; const a = String(c.user), b = String(c.parent_user); if (a === b) return; const w = wfn(i); add(a, b, w); add(b, a, w); });
    const part = partition([...W.keys()], W), o = new Map();
    nodes.forEach(v => { if (v.target !== t || !dir(v)) return; const q = part.get(String(v.user)); if (q) o.set(q.comp, (o.get(q.comp) || 0) + q.s * dir(v)); });
    let ok = 0, tot = 0;
    nodes.forEach(v => { if (v.target !== t || !dir(v)) return; const q = part.get(String(v.user)); if (!q) return; tot++; ok += +(q.s * (o.get(q.comp) >= 0 ? 1 : -1) === dir(v)); });
    res.set(t, [ok, tot]);
  }
  return res;
}

for (const ds of ['zscsd', 'stance']) {
  const M = J(`results/m2_dump/m2_dump_${ds}.json`), S = J(SCD[ds]), V = M.best_variant;
  for (const sp of ['dev', 'test']) {
    const meta = M.meta[sp], nodes = S[sp];
    const R = purityByTarget(meta, nodes, () => -1);
    const Ms = M.seeds.map(sd => purityByTarget(meta, nodes, i => { const p = Math.min(Math.max(M.prob[`${V}|${sd}`][sp][i], 1e-3), 1 - 1e-3); return Math.log((1 - p) / p); }));
    const T = [...R.keys()].filter(t => R.get(t)[1] > 0);
    const pur = ks => { let a = 0, b = 0, n = 0; for (const t of ks) { a += R.get(t)[0]; n += R.get(t)[1]; b += Ms.reduce((x, m) => x + m.get(t)[0], 0) / Ms.length; } return [100 * b / n, 100 * a / n]; };
    const [pm, pr] = pur(T), d = [];
    for (let k = 0; k < NB; k++) { const ks = T.map(() => T[Math.floor(rnd() * T.length)]); const [a, b] = pur(ks); d.push(a - b); }
    d.sort((a, b) => a - b);
    const lo = d[Math.floor(0.025 * NB)], hi = d[Math.floor(0.975 * NB)], pNeg = d.filter(x => x <= 0).length / NB;
    let win = 0, lose = 0; for (const t of T) { const m = Ms.reduce((x, mm) => x + mm.get(t)[0], 0) / Ms.length; if (m > R.get(t)[0]) win++; else if (m < R.get(t)[0]) lose++; }
    console.log(`${ds.padEnd(6)} ${sp.padEnd(4)}: ${T.length} target | độ thuần M2+M3 ${pm.toFixed(2)} vs luật ${pr.toFixed(2)} | Δ ${(pm - pr).toFixed(2)} CI95 [${lo.toFixed(2)}, ${hi.toFixed(2)}] ` +
      `| P(Δ≤0) ${pNeg.toFixed(3)} | target M2+M3 hơn / kém luật: ${win} / ${lose}`);
  }
}
