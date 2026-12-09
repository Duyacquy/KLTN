// THỬ TRƯỚC KHI THIẾT KẾ M1 MỚI: thông tin "quỹ đạo cả chuỗi" có cộng thêm vào LRKF + M1 cũ không?
// Hồi quy logistic khớp trên DEV (dev chỉ để học trọng số ghép), chấm trên TEST; bootstrap theo target.
// Chạy: node tools/m1_pretest.js > results/m1_pretest_output.txt
// M1 v2: node tools/m1_pretest.js --dump=results/m1v2_dump/m1v2_dump_ --variant=chain   ("M1" = ensemble biến thể đó)
const fs = require('fs');
const J = f => JSON.parse(fs.readFileSync(f, 'utf8'));
const f2 = x => (Number.isFinite(x) ? x.toFixed(2) : 'nan');
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
let _s = 11; const rnd = () => ((_s = (_s * 1103515245 + 12345) % 2147483648) / 2147483648);
function auc(y, s) {
  const n = y.length, idx = s.map((v, i) => i).sort((a, b) => s[a] - s[b]); let i = 0, sp = 0, P = 0;
  while (i < n) { let j = i; while (j + 1 < n && s[idx[j + 1]] === s[idx[i]]) j++; const r = (i + j) / 2 + 1; for (let k = i; k <= j; k++) if (y[idx[k]]) { sp += r; P++; } i = j + 1; }
  const N = n - P; return P && N ? 100 * (sp - P * (P + 1) / 2) / (P * N) : NaN;
}
function trainLR(X, y, iters = 1500, lr = 0.3, l2 = 1e-3) {
  const d = X[0].length, mu = Array(d).fill(0), sd = Array(d).fill(0);
  X.forEach(r => r.forEach((v, j) => (mu[j] += v / X.length))); X.forEach(r => r.forEach((v, j) => (sd[j] += (v - mu[j]) ** 2 / X.length)));
  const Z = X.map(r => r.map((v, j) => (v - mu[j]) / (Math.sqrt(sd[j]) || 1))), w = Array(d).fill(0); let b = 0;
  for (let it = 0; it < iters; it++) {
    const g = Array(d).fill(0); let gb = 0;
    Z.forEach((r, i) => { const p = 1 / (1 + Math.exp(-(b + r.reduce((a, v, j) => a + v * w[j], 0)))), e = p - y[i]; r.forEach((v, j) => (g[j] += e * v)); gb += e; });
    w.forEach((_, j) => (w[j] -= lr * (g[j] / Z.length + l2 * w[j]))); b -= lr * gb / Z.length;
  }
  return r => b + r.reduce((a, v, j) => a + (v - mu[j]) / (Math.sqrt(sd[j]) || 1) * w[j], 0);
}
// nhắc chủ đề (giống m1_local / m1_rethink)
const PREF = ['反对', '反感', '不喜欢', '讨厌', '抵制', '排斥', '厌恶', '不愿意', '不支持', '不赞成', '拒绝', '吐槽', '支持', '赞成', '喜欢', '建议', '应当', '应该', '认为', '质疑'];
const core = t => { for (const p of PREF) if (t.startsWith(p) && t.length > p.length + 1) return t.slice(p.length); return t; };
const STOPC = new Set('的了是在和与及对把被就都也还又很更最不没有这那个一上下中之为以于而或吗呢吧啊'.split(''));
const big = s => { const o = new Set(), c = [...s.replace(/[\s\p{P}\p{S}a-z0-9]/giu, '')]; for (let i = 0; i + 1 < c.length; i++) if (!(STOPC.has(c[i]) && STOPC.has(c[i + 1]))) o.add(c[i] + c[i + 1]); return o; };
const STOPW = new Set('the a an of to in on for is are was were be been and or but that this it its with as at by from will would can could should have has had not no do does did they them their he she his her we our you your i me my so if than then there what which who about into over just also more most very all any some such only user httpurl'.split(' '));
const cw = s => (s.toLowerCase().match(/[a-z][a-z']+/g) || []).filter(w => w.length > 2 && !STOPW.has(w));
function mentions(s, t, lang) {
  if (!s) return false;
  if (lang === 'en') { const T = new Set(cw(t)); return cw(s).some(w => T.has(w)); }
  const k = core(t); if (/^[\x00-\x7F]+$/.test(k)) return s.toLowerCase().includes(k.toLowerCase());
  const B = big(k), S = big(s); for (const b of B) if (S.has(b)) return true; return false;
}
const SRC = {
  zscsd: { dir: 'data/ZS-CSD/', files: ['dev_data.json', 'test_data.json'], scd: 'results/scd_dump/scd_dump_zh_LRKFv1_seed1234.json', lang: 'zh' },
  stance: { dir: 'data/Stanceosaurus_reconstructed_dialogues/', files: ['dev_conversations.json', 'test_conversations.json'], scd: 'results/scd_dump/scd_dump_en_LRKFv1_seed42.json', lang: 'en' },
};
const ARGS = process.argv.slice(2), arg = (k, d) => (ARGS.find(a => a.startsWith(`--${k}=`)) || `--${k}=${d}`).split('=')[1];
const DUMPP = arg('dump', 'results/m1_dump/m1_dump_'), VAR = arg('variant', '');
const lg = p => { const q = Math.min(1 - 1e-6, Math.max(1e-6, p)); return Math.log(q / (1 - q)); };
for (const ds of ['zscsd', 'stance']) {
  const C = SRC[ds], S = J(C.scd), M = J(`${DUMPP}${ds}.json`), V = VAR || M.best_variant;
  console.log(`
[M1 = ${V} từ ${DUMPP}${ds}.json]`);
  const D = { dev: J(C.dir + C.files[0]), test: J(C.dir + C.files[1]) };
  const feats = sp => D[sp].map((x, i) => {
    const s = x.sentences, n = s.length;
    let dist = 99; for (let k = 0; k < n; k++) if (mentions(s[n - 1 - k], x.target, C.lang)) { dist = k; break; }
    const sL = lg(1 - S[sp][i].P[2]), sM = lg(mean(M.seeds.map(sd => M.prob[`${V}|${sd}`][sp][i])));
    const p = S[sp][i].parent, pL = p != null && p >= 0 ? lg(1 - S[sp][p].P[2]) : 0;
    const d = n - 1;
    return { base: [sL], m1: [sL, sM],
      traj: [dist === 0, dist === 1, dist === 2, dist >= 3 && dist < 99, dist === 99, d === 0, d === 1, d === 2, d >= 3, p != null && p >= 0].map(Number).concat([pL]) };
  });
  const y = sp => D[sp].map(x => +(Number(x.label) !== 2));
  const Fd = feats('dev'), Ft = feats('test'), yd = y('dev'), yt = y('test');
  const sets = {
    'LRKF': f => f.base,
    'LRKF + M1': f => f.m1,
    'LRKF + quỹ đạo chuỗi': f => f.base.concat(f.traj),
    'LRKF + M1 + quỹ đạo chuỗi': f => f.m1.concat(f.traj),
    'chỉ quỹ đạo chuỗi (không văn bản)': f => f.traj,
  };
  console.log(`\n=== ${ds}: khớp trên DEV (${yd.length}), chấm TEST (${yt.length}) — AUC "có lập trường"`);
  const sc = {};
  for (const [name, g] of Object.entries(sets)) {
    const m = trainLR(Fd.map(g), yd); sc[name] = Ft.map(f => m(g(f)));
    console.log(`  ${name.padEnd(36)} dev ${f2(auc(yd, Fd.map(f => m(g(f)))))} | TEST ${f2(auc(yt, sc[name]))}`);
  }
  const T = [...new Set(D.test.map(x => x.target))], byT = new Map(T.map(t => [t, []])); D.test.forEach((x, i) => byT.get(x.target).push(i));
  for (const [a, b] of [['LRKF + quỹ đạo chuỗi', 'LRKF'], ['LRKF + M1 + quỹ đạo chuỗi', 'LRKF + M1']]) {
    const dd = [];
    for (let k = 0; k < 2000; k++) { const ix = []; for (let j = 0; j < T.length; j++) ix.push(...byT.get(T[Math.floor(rnd() * T.length)])); const yy = ix.map(i => yt[i]); dd.push(auc(yy, ix.map(i => sc[a][i])) - auc(yy, ix.map(i => sc[b][i]))); }
    dd.sort((p, q) => p - q);
    console.log(`  Δ (${a}) − (${b}): ${f2(mean(dd))} [${f2(dd[50])}, ${f2(dd[1949])}]  (bootstrap theo target)`);
  }
}
