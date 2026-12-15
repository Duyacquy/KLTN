// Tổng hợp ABLATION LRKF (bỏ từng luồng LKL / CRL / LRL) và so với LRKF đầy đủ của bảng chính.
//   Dump ablation : results/ablation_dump/abl_dump_{zh,en}_no{LKL,CRL,LRL}_seed{S}_p3.json
//                   <- notebooks/05_ablation/lrkf-ablation-*.ipynb (sinh bởi tools/nbgen/make_lrkf_ablation.py)
//   LRKF đầy đủ   : results/scd_dump/scd_dump_zh_LRKFv1_seed1234_p3.json (ZS-CSD, 45.61)
//                   results/scd_dump/scd_dump_en_LRKFunified_seed42_p3.json (Stanceosaurus, 58.98)
// Chạy (từ gốc repo): node tools/lrkf_ablation.js [thư mục dump ablation]
// In cho mỗi dataset: F1 từng nhãn, Macro-F1, Acc (ZS-CSD thêm Noun/Claim) của LRKF đầy đủ và từng bản bỏ luồng;
// Δ = (bỏ luồng) − (đầy đủ), khoảng tin cậy 95% bằng bootstrap theo TARGET (lấy mẫu lại cả target, 2000 lần;
// cùng cách với bảng kiểm định 9.4) và P(Δ ≥ 0) = tỉ lệ lần bootstrap mà bỏ luồng KHÔNG làm giảm.
// Chỉ đo dao động do mẫu test (1 lần chạy, seed cố định), không đo dao động giữa các lần huấn luyện.
const fs = require('fs');
const path = require('path');

const DIR = process.argv[2] || path.join('results', 'ablation_dump');
const FULL = { zh: 'results/scd_dump/scd_dump_zh_LRKFv1_seed1234_p3.json',
               en: 'results/scd_dump/scd_dump_en_LRKFunified_seed42_p3.json' };
const SEED = { zh: 1234, en: 42 };
const NAME = { zh: 'ZS-CSD', en: 'Stanceosaurus' };
const LBL = { zh: ['Favor', 'Against', 'Neutral'], en: ['Supporting', 'Refuting', 'Other'] };
const ORDER = ['LKL', 'CRL', 'LRL'];
const B = 2000;

function f1s(y, p, idx) {
  const tp = [0, 0, 0], fp = [0, 0, 0], fn = [0, 0, 0];
  let ok = 0;
  for (const i of idx) {
    if (y[i] === p[i]) { tp[y[i]]++; ok++; } else { fp[p[i]]++; fn[y[i]]++; }
  }
  const per = [0, 1, 2].map(c => (2 * tp[c] + fp[c] + fn[c]) ? 100 * 2 * tp[c] / (2 * tp[c] + fp[c] + fn[c]) : 0);
  return { per, macro: (per[0] + per[1] + per[2]) / 3, acc: idx.length ? 100 * ok / idx.length : 0 };
}
const argmax = P => P.map(r => r.indexOf(Math.max(...r)));
const f2 = x => x.toFixed(2).padStart(6);
const sg = x => (x >= 0 ? '+' : '') + x.toFixed(2);

// PRNG cố định để kết quả bootstrap lặp lại được
function mulberry32(a) {
  return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

if (!fs.existsSync(DIR)) { console.error(`Không thấy thư mục ${DIR}`); process.exit(1); }
const abl = { zh: {}, en: {} };
for (const f of fs.readdirSync(DIR).filter(f => /^abl_dump_.*\.json$/.test(f)).sort()) {
  const D = JSON.parse(fs.readFileSync(path.join(DIR, f), 'utf8'));
  if (D.seed !== SEED[D.lang]) { console.log(`(bỏ qua ${f}: seed ${D.seed}, bảng chính dùng ${SEED[D.lang]})`); continue; }
  if (D.patience !== 3) { console.log(`(bỏ qua ${f}: patience ${D.patience})`); continue; }
  abl[D.lang][D.drop.toUpperCase()] = { f, D };
}

for (const lang of ['zh', 'en']) {
  const runs = abl[lang];
  if (!Object.keys(runs).length) { console.log(`\n${NAME[lang]}: chưa có dump ablation.`); continue; }
  const F = JSON.parse(fs.readFileSync(FULL[lang], 'utf8'));
  const T = F.test;
  const y = T.map(x => x.label);
  const all = T.map((_, i) => i);
  const groups = new Map();
  T.forEach((x, i) => { if (!groups.has(x.target)) groups.set(x.target, []); groups.get(x.target).push(i); });
  const keys = [...groups.keys()];
  const models = [['LRKF đầy đủ', argmax(T.map(x => x.P)), F.patience]];
  for (const k of ORDER) {
    if (!runs[k]) continue;
    const A = runs[k].D.test;
    if (A.length !== T.length || A.some((x, i) => x.label !== T[i].label || x.target !== T[i].target ||
        (x.id !== undefined && T[i].id !== undefined && x.id !== T[i].id)))
      throw new Error(`${runs[k].f}: tập test không cùng thứ tự với ${FULL[lang]}`);
    models.push([`bỏ ${k}`, argmax(A.map(x => x.P)), runs[k].D.patience]);
  }
  const zh = lang === 'zh';
  const noun = all.filter(i => T[i].ttype === 'n'), claim = all.filter(i => T[i].ttype === 'c');
  console.log(`\n=== ${NAME[lang]} (seed ${SEED[lang]}, test n=${T.length}, ${keys.length} target) ===`);
  console.log('Mô hình          ' + LBL[lang].map(s => s.slice(0, 10).padStart(11)).join('') + '   Macro    Acc' +
              (zh ? '   Noun  Claim' : '') + '    Δ Macro');
  const base = f1s(y, models[0][1], all);
  for (const [nm, p] of models) {
    const m = f1s(y, p, all);
    console.log(nm.padEnd(16) + m.per.map(v => f2(v).padStart(11)).join('') + ' ' + f2(m.macro) + ' ' + f2(m.acc) +
                (zh ? ' ' + f2(f1s(y, p, noun).macro) + ' ' + f2(f1s(y, p, claim).macro) : '') +
                (nm === models[0][0] ? '' : '   ' + sg(m.macro - base.macro)));
  }
  console.log(`Δ (bỏ luồng − đầy đủ), bootstrap theo target ${B} lần, CI 95%:`);
  for (const [nm, p] of models.slice(1)) {
    const rnd = mulberry32(12345);
    const ds = [];
    for (let b = 0; b < B; b++) {
      const sel = [];
      for (let j = 0; j < keys.length; j++) sel.push(...groups.get(keys[Math.floor(rnd() * keys.length)]));
      ds.push(f1s(y, p, sel).macro - f1s(y, models[0][1], sel).macro);
    }
    ds.sort((a, b) => a - b);
    const d = f1s(y, p, all).macro - base.macro;
    const ge0 = ds.filter(v => v >= 0).length / B;
    console.log(`  ${nm.padEnd(8)} Δ ${sg(d).padStart(6)}  [${sg(ds[Math.floor(0.025 * B)])}, ${sg(ds[Math.ceil(0.975 * B) - 1])}]` +
                `  P(Δ ≥ 0) = ${ge0.toFixed(3)}` + (ds[Math.ceil(0.975 * B) - 1] < 0 ? '  -> giảm có ý nghĩa' : ''));
  }
  const miss = ORDER.filter(k => !runs[k]);
  if (miss.length) console.log(`  (chưa có dump: bỏ ${miss.join(', ')})`);
}
