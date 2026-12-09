// ĐÁNH GIÁ LOCAL M1 (có lập trường vs trung lập). Chạy từ gốc repo: node tools/m1_local.js [zscsd|stance]
// Cần: data/ZS-CSD/*.json, data/Stanceosaurus_reconstructed_dialogues/*.json, results/scd_dump (LRKF v1).
// (A) MỐC: luật đa số; LRKF v1 (1 − P(Neutral), ngưỡng argmax VÀ ngưỡng chọn trên dev);
//     hồi quy logistic trên ĐẶC TRƯNG THỦ CÔNG từ phân tích (docs/M1_PHAN_TICH.txt) — train trên TRAIN, ngưỡng trên DEV.
// (B) Nếu có results/m1_dump/m1_dump_<ds>.json: M1 từng biến thể × seed (+ ensemble); chi tiết theo độ sâu;
//     GHÉP vào LRKF (Neutral theo M1, chiều Favor/Against theo LRKF) -> Macro-F1 3 lớp; bootstrap theo target.
// Chỉ số riêng của M1: Presence mF1 (macro 2 lớp: có lập trường / trung lập), F1 Neutral, AUC (không phụ thuộc ngưỡng).
const fs = require('fs');
const J = f => JSON.parse(fs.readFileSync(f, 'utf8'));
// Tham số: [zscsd|stance] [--dump=<thư mục>/<tiền tố>]  (mặc định results/m1_dump/m1_dump_ ; M1 v2: --dump=results/m1v2_dump/m1v2_dump_)
const ARGS = process.argv.slice(2), DUMP = (ARGS.find(a => a.startsWith('--dump=')) || '--dump=results/m1_dump/m1_dump_').slice(7);
const DS = ARGS.filter(a => !a.startsWith('--')).length ? ARGS.filter(a => !a.startsWith('--')) : ['zscsd', 'stance'];
const SRC = {
  zscsd: { dir: 'data/ZS-CSD/', files: ['train_data.json', 'dev_data.json', 'test_data.json'], scd: 'results/scd_dump/scd_dump_zh_LRKFv1_seed1234.json', lang: 'zh' },
  stance: { dir: 'data/Stanceosaurus_reconstructed_dialogues/', files: ['train_conversations.json', 'dev_conversations.json', 'test_conversations.json'], scd: 'results/scd_dump/scd_dump_en_LRKFv1_seed42.json', lang: 'en' },
};
const f2 = x => (Number.isFinite(x) ? x.toFixed(2) : 'nan');
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
const std = a => { const m = mean(a); return Math.sqrt(mean(a.map(x => (x - m) ** 2))); };
const ms = a => (a.length > 1 ? `${f2(mean(a))}±${f2(std(a))}` : f2(a[0]));
let _s = 99; const rnd = () => ((_s = (_s * 1103515245 + 12345) % 2147483648) / 2147483648);

// ---------- chỉ số ----------
function auc(y, s) {
  const n = y.length, idx = s.map((v, i) => i).sort((a, b) => s[a] - s[b]); let i = 0, sp = 0, P = 0;
  while (i < n) { let j = i; while (j + 1 < n && s[idx[j + 1]] === s[idx[i]]) j++; const r = (i + j) / 2 + 1; for (let k = i; k <= j; k++) if (y[idx[k]]) { sp += r; P++; } i = j + 1; }
  const N = n - P; return P && N ? 100 * (sp - P * (P + 1) / 2) / (P * N) : NaN;
}
function f1c(y, p, c) { let tp = 0, fp = 0, fn = 0; for (let i = 0; i < y.length; i++) { if (p[i] === c && y[i] === c) tp++; else if (p[i] === c) fp++; else if (y[i] === c) fn++; } return tp ? 200 * tp / (2 * tp + fp + fn) : 0; }
const pres = (y, s, th) => { const p = s.map(v => +(v >= th)); return { mf1: (f1c(y, p, 0) + f1c(y, p, 1)) / 2, f1N: f1c(y, p, 0), acc: 100 * mean(y.map((v, i) => +(v === p[i]))), auc: auc(y, s) }; };
const bestTh = (y, s) => { let b = [-1, 0.5]; for (let t = 0.05; t < 0.951; t += 0.01) { const m = pres(y, s, t).mf1; if (m > b[0]) b = [m, t]; } return b[1]; };
// ghép: có lập trường (theo điểm s, ngưỡng th) -> chiều theo LRKF; ngược lại Neutral
function bestThPlug(gold, P, s) { let b = [-1, 0.5]; for (let t = 0.05; t < 0.951; t += 0.01) { const m = plug(gold, P, s, t).mf1; if (m > b[0]) b = [m, t]; } return b[1]; }
function plug(gold, P, s, th) {
  const pr = P.map((q, i) => (s[i] >= th ? (q[0] >= q[1] ? 0 : 1) : 2));
  const per = [0, 1, 2].map(c => f1c(gold, pr, c)); return { mf1: mean(per), per, pr };
}

// ---------- đặc trưng thủ công ----------
const PREF = ['反对', '反感', '不喜欢', '讨厌', '抵制', '排斥', '厌恶', '不愿意', '不支持', '不赞成', '拒绝', '吐槽', '支持', '赞成', '喜欢', '建议', '应当', '应该'];
const core = t => { for (const p of PREF) if (t.startsWith(p) && t.length > p.length + 1) return t.slice(p.length); return t; };
const STOPC = new Set('的了是在和与及对把被就都也还又很更最不没有这那个一上下中之为以于而或吗呢吧啊'.split(''));
const big = s => { const o = new Set(), c = [...s.replace(/[\s\p{P}\p{S}a-z0-9]/giu, '')]; for (let i = 0; i + 1 < c.length; i++) if (!(STOPC.has(c[i]) && STOPC.has(c[i + 1]))) o.add(c[i] + c[i + 1]); return o; };
const STOPW = new Set('the a an of to in on for is are was were be been and or but that this it its with as at by from will would can could should have has had not no do does did they them their he she his her we our you your i me my so if than then there what which who about into over just also more most very all any some such only user httpurl'.split(' '));
const cw = s => (s.toLowerCase().match(/[a-z][a-z']+/g) || []).filter(w => w.length > 2 && !STOPW.has(w));
function mentions(s, t, lang) {
  if (lang === 'en') { const T = new Set(cw(t)); return cw(s).some(w => T.has(w)); }
  const k = core(t); if (/^[\x00-\x7F]+$/.test(k)) return s.toLowerCase().includes(k.toLowerCase());
  const B = big(k), S = big(s); for (const b of B) if (S.has(b)) return true; return false;
}
function feats(x, lang) {
  const s = x.sentences, c = s[s.length - 1], par = s.length > 1 ? s[s.length - 2] : '', d = s.length - 1;
  const us = x.raw_usernames || x.speakers, self = s.length > 1 && String(us[us.length - 1]) === String(us[us.length - 2]);
  const len = lang === 'zh' ? [...c].length : (c.match(/\S+/g) || []).length;
  const neg = lang === 'zh' ? /不|没|别|非/.test(c) : /\b(not|no|never|nothing)\b|n't/i.test(c);
  const q = /[？?]|吗|什么|怎么|为什么|难道/.test(c);
  const laugh = /哈哈|笑死|hhh|\[笑|😂|doge|\blol\b|lmao/i.test(c);
  const url = /http|HTTPURL|www\./i.test(c);
  return [d === 0, d === 1, d === 2, d === 3, d >= 4, mentions(c, x.target, lang), par ? mentions(par, x.target, lang) : 0,
    Math.log(1 + len), neg, q, laugh, url, self, par ? Math.log(1 + (lang === 'zh' ? [...par].length : (par.match(/\S+/g) || []).length)) : 0].map(Number);
}
function trainLR(X, y, iters = 600, lr = 0.2, l2 = 1e-3) {
  const d = X[0].length, mu = Array(d).fill(0), sd = Array(d).fill(0);
  X.forEach(r => r.forEach((v, j) => (mu[j] += v / X.length))); X.forEach(r => r.forEach((v, j) => (sd[j] += (v - mu[j]) ** 2 / X.length)));
  const Z = X.map(r => r.map((v, j) => (v - mu[j]) / (Math.sqrt(sd[j]) || 1)));
  const w = Array(d).fill(0); let b = 0;
  const pos = mean(y), cw1 = 0.5 / pos, cw0 = 0.5 / (1 - pos);          // trọng số lớp cân bằng (như M1)
  for (let it = 0; it < iters; it++) {
    const g = Array(d).fill(0); let gb = 0;
    Z.forEach((r, i) => { const z = b + r.reduce((a, v, j) => a + v * w[j], 0), p = 1 / (1 + Math.exp(-z)), e = (p - y[i]) * (y[i] ? cw1 : cw0); r.forEach((v, j) => (g[j] += e * v)); gb += e; });
    w.forEach((_, j) => (w[j] -= lr * (g[j] / Z.length + l2 * w[j]))); b -= lr * gb / Z.length;
  }
  return r => 1 / (1 + Math.exp(-(b + r.reduce((a, v, j) => a + (v - mu[j]) / (Math.sqrt(sd[j]) || 1) * w[j], 0))));
}
const FEAT_NAMES = ['sâu0', 'sâu1', 'sâu2', 'sâu3', 'sâu4+', 'con nhắc chủ đề', 'cha nhắc chủ đề', 'log độ dài', 'phủ định', 'câu hỏi', 'cười', 'URL', 'tự trả lời', 'log độ dài cha'];

for (const ds of DS) {
  const C = SRC[ds], D = {}, S = J(C.scd);
  ['train', 'dev', 'test'].forEach((sp, k) => (D[sp] = J(C.dir + C.files[k])));
  for (const sp of ['dev', 'test']) if (D[sp].length !== S[sp].length) throw new Error(`${ds} ${sp}: JSON ${D[sp].length} ≠ scd_dump ${S[sp].length}`);
  const Y = sp => D[sp].map(x => +(Number(x.label) !== 2));
  const depth = sp => D[sp].map(x => x.sentences.length - 1);
  const tg = sp => D[sp].map(x => x.target);
  console.log('\n' + '='.repeat(110) + `\nM1 — ${ds}: dev ${D.dev.length} mẫu (có lập trường ${f2(100 * mean(Y('dev')))}%), test ${D.test.length} (${f2(100 * mean(Y('test')))}%)\n` + '='.repeat(110));
  const lrkfS = sp => S[sp].map(v => 1 - v.P[2]);
  const lrkfArg = sp => S[sp].map(v => +(v.P.indexOf(Math.max(...v.P)) !== 2));
  // ---- (A) mốc ----
  const Xtr = D.train.map(x => feats(x, C.lang)), model = trainLR(Xtr, Y('train'));
  const lrS = sp => D[sp].map(x => model(feats(x, C.lang)));
  const rows = [];
  const thL = bestTh(Y('dev'), lrkfS('dev')), thF = bestTh(Y('dev'), lrS('dev'));
  const goldL = sp => D[sp].map(x => Number(x.label));
  const addRow = (name, sF, th) => {
    const r = {}, bin = new Set(sF('dev')).size <= 2, thP = bin ? 0.5 : bestThPlug(goldL('dev'), S.dev.map(v => v.P), sF('dev'));
    for (const sp of ['dev', 'test']) { r[sp] = pres(Y(sp), sF(sp), th); r[sp].plug = plug(goldL(sp), S[sp].map(v => v.P), sF(sp), thP).mf1; }
    r.thP = thP;
    rows.push([name + (r.thP !== 0.5 ? ` [ghép: ngưỡng ${f2(r.thP)}]` : ''), r]);
  };
  addRow('Luật: luôn có lập trường', sp => D[sp].map(() => 1), 0.5);
  addRow('LRKF v1 (argmax)', sp => lrkfArg(sp), 0.5);
  addRow(`LRKF v1 (ngưỡng dev ${f2(thL)})`, lrkfS, thL);
  addRow(`Đặc trưng thủ công + LR (ngưỡng dev ${f2(thF)})`, lrS, thF);
  const hdr = `  ${'Phương pháp'.padEnd(46)}| dev mF1 | dev AUC || test mF1 | F1-Neu | Acc   | AUC   || GHÉP vào LRKF: Macro-F1 3 lớp dev / test`;
  console.log('(A) MỐC'); console.log(hdr);
  for (const [n, r] of rows) console.log(`  ${n.padEnd(46)}| ${f2(r.dev.mf1).padStart(7)} | ${f2(r.dev.auc).padStart(7)} || ${f2(r.test.mf1).padStart(8)} | ${f2(r.test.f1N).padStart(6)} | ${f2(r.test.acc).padStart(5)} | ${f2(r.test.auc).padStart(5)} || ${f2(r.dev.plug)} / ${f2(r.test.plug)}`);
  console.log('  (dòng "LRKF v1 (argmax)" phần ghép = chính LRKF v1: ' + f2(plug(goldL('test'), S.test.map(v => v.P), lrkfArg('test'), 0.5).mf1) + ' trên test)');
  // theo độ sâu (test)
  const byDepth = (name, s, th) => {
    const y = Y('test'), d = depth('test'); const out = [];
    for (const [lab, sel] of [['sâu 0', v => v === 0], ['sâu 1', v => v === 1], ['sâu ≥2', v => v >= 2]]) {
      const ix = d.map((v, i) => i).filter(i => sel(d[i])); if (ix.length < 5) continue;
      const yy = ix.map(i => y[i]), ss = ix.map(i => s[i]); out.push(`${lab} (${ix.length}): mF1 ${f2(pres(yy, ss, th).mf1)} AUC ${f2(auc(yy, ss))}`);
    }
    console.log(`  theo độ sâu, ${name.padEnd(28)}: ${out.join(' | ')}`);
  };
  byDepth('LRKF v1 (ngưỡng dev)', lrkfS('test'), thL); byDepth('đặc trưng thủ công', lrS('test'), thF);

  // ---- (B) M1 ----
  // Gộp mọi file m1_dump_<ds>*.json (chạy tách biến thể bằng VARIANTS -> nhiều file có hậu tố).
  const dir = DUMP.slice(0, DUMP.lastIndexOf('/')), pre = DUMP.slice(DUMP.lastIndexOf('/') + 1) + ds, fn = `${dir}/${pre}*.json`;
  const files = fs.existsSync(dir) ? fs.readdirSync(dir).filter(f => f.startsWith(pre) && f.endsWith('.json')).sort() : [];
  if (!files.length) { console.log(`\n(B) Chưa có ${fn} — chạy notebook M1 rồi đặt file vào results/m1_dump/.`); continue; }
  const M = { variants: [], prob: {}, results: {}, seeds: null, meta: null };
  for (const f of files) {
    const m = J(`${dir}/${f}`);
    if (M.seeds && JSON.stringify(M.seeds) !== JSON.stringify(m.seeds)) throw new Error(`${f}: seed khác các file trước`);
    M.seeds = m.seeds; M.meta = M.meta || m.meta;
    for (const v of m.variants) if (!M.variants.includes(v)) M.variants.push(v);
    Object.assign(M.prob, m.prob); Object.assign(M.results, m.results);
  }
  const ORD = ['tgt', 'tgt+par', 'tgt+par+gp', 'ctx-all', 'chain']; M.variants.sort((a, b) => (ORD.indexOf(a) + 99 * (ORD.indexOf(a) < 0)) - (ORD.indexOf(b) + 99 * (ORD.indexOf(b) < 0)));
  const devMean = v => M.results[v].reduce((s, r) => s + r.dev.mf1, 0) / M.results[v].length;
  M.best_variant = M.variants.reduce((a, b) => devMean(b) > devMean(a) ? b : a);   // chọn lại theo dev trên TẤT CẢ biến thể
  console.log(`\n(B) đọc ${files.join(', ')}`);
  console.log(`\n(B) M1 — ${fn} (biến thể chọn theo dev mF1 TB seed, trên mọi file: ${M.best_variant})`);
  console.log(hdr.replace('Phương pháp', 'M1 (ngưỡng chọn trên dev)'));
  const ens = {};
  for (const v of M.variants) {
    const R = { dm: [], da: [], tm: [], tn: [], ta: [], tu: [], pd: [], pt: [] };
    const probs = M.seeds.map(sd => M.prob[`${v}|${sd}`]);
    for (const pr of probs) {
      const th = bestTh(Y('dev'), pr.dev), a = pres(Y('dev'), pr.dev, th), b = pres(Y('test'), pr.test, th);
      R.dm.push(a.mf1); R.da.push(a.auc); R.tm.push(b.mf1); R.tn.push(b.f1N); R.ta.push(b.acc); R.tu.push(b.auc);
      const tp = bestThPlug(goldL('dev'), S.dev.map(q => q.P), pr.dev);
      R.pd.push(plug(goldL('dev'), S.dev.map(q => q.P), pr.dev, tp).mf1); R.pt.push(plug(goldL('test'), S.test.map(q => q.P), pr.test, tp).mf1);
    }
    console.log(`  ${(v + ' (TB 3 seed)').padEnd(46)}| ${ms(R.dm).padStart(7)} | ${ms(R.da)} || ${ms(R.tm)} | ${ms(R.tn)} | ${ms(R.ta)} | ${ms(R.tu)} || ${ms(R.pd)} / ${ms(R.pt)}`);
    ens[v] = { dev: Y('dev').map((_, i) => mean(probs.map(p => p.dev[i]))), test: Y('test').map((_, i) => mean(probs.map(p => p.test[i]))) };
    const th = bestTh(Y('dev'), ens[v].dev); ens[v].th = th; ens[v].thP = bestThPlug(goldL('dev'), S.dev.map(q => q.P), ens[v].dev);
    const a = pres(Y('dev'), ens[v].dev, th), b = pres(Y('test'), ens[v].test, th);
    console.log(`  ${(v + ' (ensemble 3 seed)').padEnd(46)}| ${f2(a.mf1).padStart(7)} | ${f2(a.auc).padStart(7)} || ${f2(b.mf1).padStart(8)} | ${f2(b.f1N).padStart(6)} | ${f2(b.acc).padStart(5)} | ${f2(b.auc).padStart(5)} || ` +
      `${f2(plug(goldL('dev'), S.dev.map(q => q.P), ens[v].dev, ens[v].thP).mf1)} / ${f2(plug(goldL('test'), S.test.map(q => q.P), ens[v].test, ens[v].thP).mf1)}`);
    byDepth(`M1 ${v} ensemble`, ens[v].test, th);
  }
  // bootstrap theo target: M1 (biến thể chọn, ensemble) − LRKF (ngưỡng dev)
  const V = M.best_variant, T = [...new Set(tg('test'))], byT = new Map(T.map(t => [t, []]));
  tg('test').forEach((t, i) => byT.get(t).push(i));
  const y = Y('test'), gold = goldL('test'), P = S.test.map(q => q.P), sM = ens[V].test, sL = lrkfS('test');
  const thLP = bestThPlug(goldL('dev'), S.dev.map(q => q.P), lrkfS('dev'));
  const pm = plug(gold, P, sM, ens[V].thP).pr, pl = plug(gold, P, sL, thLP).pr;
  const dA = [], dF = [], dP = [];
  for (let k = 0; k < 2000; k++) {
    const ix = []; for (let j = 0; j < T.length; j++) ix.push(...byT.get(T[Math.floor(rnd() * T.length)]));
    const yy = ix.map(i => y[i]), gg = ix.map(i => gold[i]);
    dA.push(auc(yy, ix.map(i => sM[i])) - auc(yy, ix.map(i => sL[i])));
    dF.push(pres(yy, ix.map(i => sM[i]), ens[V].th).mf1 - pres(yy, ix.map(i => sL[i]), thL).mf1);
    const m3 = pr => mean([0, 1, 2].map(c => f1c(gg, ix.map(i => pr[i]), c)));
    dP.push(m3(pm) - m3(pl));
  }
  const ci = a => { a.sort((x, z) => x - z); return `${f2(mean(a))} [${f2(a[Math.floor(0.025 * a.length)])}, ${f2(a[Math.floor(0.975 * a.length)])}]`; };
  console.log(`  Bootstrap theo target (2000 lần), M1 ${V} ensemble − LRKF v1 (ngưỡng dev): ΔAUC ${ci(dA)} | ΔPresence-mF1 ${ci(dF)} | ΔMacro-F1 3 lớp khi ghép ${ci(dP)}`);
  // So từng biến thể với biến thể MỐC (tgt+par nếu có, chạy trong cùng notebook) — ensemble, bootstrap theo target
  const REF = M.variants.includes('tgt+par') ? 'tgt+par' : M.variants[0];
  for (const v of M.variants) {
    if (v === REF) continue;
    const dd = [], dm = [];
    for (let k = 0; k < 2000; k++) {
      const ix = []; for (let j = 0; j < T.length; j++) ix.push(...byT.get(T[Math.floor(rnd() * T.length)]));
      const yy = ix.map(i => y[i]);
      dd.push(auc(yy, ix.map(i => ens[v].test[i])) - auc(yy, ix.map(i => ens[REF].test[i])));
      dm.push(pres(yy, ix.map(i => ens[v].test[i]), ens[v].th).mf1 - pres(yy, ix.map(i => ens[REF].test[i]), ens[REF].th).mf1);
    }
    console.log(`  Bootstrap theo target, ${v} − ${REF} (ensemble): ΔAUC ${ci(dd)} | ΔPresence-mF1 ${ci(dm)}`);
  }
  // AUC test theo "khoảng cách tới lượt gần nhất nhắc chủ đề" — kiểm mô hình chuỗi học NỘI DUNG (trôi/kế thừa) chứ không chỉ vị trí
  const distOf = x => { const s = x.sentences; for (let k = 0; k < s.length; k++) if (mentions(s[s.length - 1 - k], x.target, C.lang)) return k; return 99; };
  const dist = D.test.map(distOf), bk = k => (k === 0 ? 'tự nhắc' : k === 1 ? '1 lượt trước' : k === 2 ? '2 lượt trước' : k < 99 ? '≥3 lượt' : 'không lượt nào');
  console.log('  AUC test theo khoảng cách tới lượt nhắc chủ đề:');
  for (const b of ['tự nhắc', '1 lượt trước', '2 lượt trước', '≥3 lượt', 'không lượt nào']) {
    const ix = dist.map((k, i) => i).filter(i => bk(dist[i]) === b); if (ix.length < 30) continue;
    const yy = ix.map(i => y[i]);
    console.log(`    ${b.padEnd(14)} (n=${String(ix.length).padStart(4)}, ${f2(100 * mean(yy))}% LT): LRKF ${f2(auc(yy, ix.map(i => sL[i])))} | ` +
      M.variants.map(v => `${v} ${f2(auc(yy, ix.map(i => ens[v].test[i])))}`).join(' | '));
  }

  // ---- (C) Bước 8b đã chốt trước (M1_THIET_KE mục 8b, mục 7: "C1 trượt -> thử trộn 1 lần trước khi bỏ") ----
  // điểm trộn = sigmoid(α·logit(M1 ensemble) + (1−α)·logit(1 − P_LRKF(Neutral))); α chọn trên DEV theo AUC; ngưỡng trên DEV.
  const cl = p => Math.min(1 - 1e-6, Math.max(1e-6, p)), lg = p => Math.log(cl(p) / (1 - cl(p))), sg = z => 1 / (1 + Math.exp(-z));
  const mixS = (sp, a) => ens[V][sp].map((m, i) => sg(a * lg(m) + (1 - a) * lg(1 - S[sp][i].P[2])));
  const grid = []; for (let a = 0; a <= 1.0001; a += 0.05) grid.push([+a.toFixed(2), auc(Y('dev'), mixS('dev', a))]);
  const [aBest] = grid.reduce((b, g) => (g[1] > b[1] ? g : b));
  console.log(`\n(C) TRỘN M1 ${V} (ensemble) với LRKF, α chọn trên DEV theo AUC: α = ${aBest}  (dev AUC theo α: ${grid.filter((_, k) => k % 4 === 0).map(g => `${g[0]}:${f2(g[1])}`).join(' ')})`);
  const mD = mixS('dev', aBest), mT = mixS('test', aBest), thX = bestTh(Y('dev'), mD), thXP = bestThPlug(goldL('dev'), S.dev.map(q => q.P), mD);
  const a1 = pres(Y('dev'), mD, thX), b1 = pres(Y('test'), mT, thX);
  console.log(hdr.replace('Phương pháp', 'Trộn (ngưỡng chọn trên dev)'));
  console.log(`  ${`trộn α=${aBest}`.padEnd(46)}| ${f2(a1.mf1).padStart(7)} | ${f2(a1.auc).padStart(7)} || ${f2(b1.mf1).padStart(8)} | ${f2(b1.f1N).padStart(6)} | ${f2(b1.acc).padStart(5)} | ${f2(b1.auc).padStart(5)} || ` +
    `${f2(plug(goldL('dev'), S.dev.map(q => q.P), mD, thXP).mf1)} / ${f2(plug(gold, P, mT, thXP).mf1)}`);
  const pmx = plug(gold, P, mT, thXP).pr, dA2 = [], dF2 = [], dP2 = [];
  for (let k = 0; k < 2000; k++) {
    const ix = []; for (let j = 0; j < T.length; j++) ix.push(...byT.get(T[Math.floor(rnd() * T.length)]));
    const yy = ix.map(i => y[i]), gg = ix.map(i => gold[i]), m3 = pr => mean([0, 1, 2].map(c => f1c(gg, ix.map(i => pr[i]), c)));
    dA2.push(auc(yy, ix.map(i => mT[i])) - auc(yy, ix.map(i => sL[i])));
    dF2.push(pres(yy, ix.map(i => mT[i]), thX).mf1 - pres(yy, ix.map(i => sL[i]), thL).mf1);
    dP2.push(m3(pmx) - m3(pl));
  }
  console.log(`  Bootstrap theo target, trộn − LRKF v1 (ngưỡng dev): ΔAUC ${ci(dA2)} | ΔPresence-mF1 ${ci(dF2)} | ΔMacro-F1 3 lớp khi ghép ${ci(dP2)}`);
  // M1 và LRKF sai cùng chỗ hay khác chỗ? (test, mỗi bên ở ngưỡng dev của mình)
  const eM = sM.map((s, i) => +((s >= ens[V].th) !== !!y[i])), eL = sL.map((s, i) => +((s >= thL) !== !!y[i]));
  const rk = a => { const o = a.map((v, i) => i).sort((p, q) => a[p] - a[q]), r = Array(a.length); o.forEach((i, k) => (r[i] = k)); return r; };
  const rM = rk(sM), rL = rk(sL), mr = (rM.length - 1) / 2;
  const sp_ = rM.reduce((s, v, i) => s + (v - mr) * (rL[i] - mr), 0) / Math.sqrt(rM.reduce((s, v) => s + (v - mr) ** 2, 0) * rL.reduce((s, v) => s + (v - mr) ** 2, 0));
  const both = mean(eM.map((v, i) => v * eL[i])), onlyM = mean(eM.map((v, i) => v * (1 - eL[i]))), onlyL = mean(eL.map((v, i) => v * (1 - eM[i])));
  console.log(`  Tương quan hạng (Spearman) điểm M1–LRKF trên test: ${f2(sp_)} | lỗi: cả hai sai ${f2(100 * both)}%, chỉ M1 sai ${f2(100 * onlyM)}%, chỉ LRKF sai ${f2(100 * onlyL)}%`);
  // AUC theo độ sâu tách 2 và ≥3: M1 chỉ thấy tối đa 2 bài trước, LRKF thấy cả hội thoại -> nếu khoảng cách dồn ở ≥3 thì do độ dài ngữ cảnh
  const dT = depth('test'), out = [];
  for (const [lab, sel] of [['sâu 0', v => v === 0], ['sâu 1', v => v === 1], ['sâu 2', v => v === 2], ['sâu ≥3', v => v >= 3]]) {
    const ix = dT.map((v, i) => i).filter(i => sel(dT[i])), yy = ix.map(i => y[i]);
    out.push(`${lab} (${ix.length}, ${f2(100 * mean(yy))}% LT): LRKF ${f2(auc(yy, ix.map(i => sL[i])))} | M1 ${f2(auc(yy, ix.map(i => sM[i])))} | trộn ${f2(auc(yy, ix.map(i => mT[i])))}`);
  }
  console.log(`  AUC test theo độ sâu:\n    ${out.join('\n    ')}`);
}
console.log('\nGhi chú: "GHÉP vào LRKF" = bài được chấm có lập trường (điểm ≥ ngưỡng) lấy chiều Favor/Against theo LRKF v1 (pF vs pA),' +
  '\ncòn lại Neutral -> Macro-F1 3 lớp (thước đo cuối của bài toán). Ngưỡng chọn trên DEV: theo Presence mF1 cho chỉ số riêng của M1, theo Macro-F1 3 lớp (ghép) cho cột GHÉP.');
