// Tổng hợp SITPCL (tái hiện theo code gốc) qua các seed, từ file sitpcl_dump_*.json
// (xuất bởi notebooks/00_baselines/sitpcl-{zscsd,stance}-seed{42,1234,2025}.ipynb).
// Chạy (từ gốc repo):  node tools/sitpcl_seeds.js            (mặc định đọc results/sitpcl_dump/)
//                      node tools/sitpcl_seeds.js <thư mục>
// In: từng seed (epoch chọn theo dev, dev Macro-F1, test F1 từng nhãn, Macro-F1, Acc; ZS-CSD thêm Noun/Claim)
// rồi TRUNG BÌNH ± ĐỘ LỆCH CHUẨN (mẫu, n−1) qua các seed. Số test = số ở epoch có dev Macro-F1 tốt nhất (như code gốc).
// Bỏ qua file smoke (smoke_sitpcl_dump_*) và file có smoke=true. Gom theo (dataset, rep, loss, amp): không trộn cấu hình.
// Số tham chiếu bài ZS-CSD (Table 4, TB 5 seed): SITPCL Macro-F1 43.81 (Mixed) / 47.54 (Noun) / 41.47 (Claim).
const fs = require('fs');
const path = require('path');

const DIR = process.argv[2] || path.join('results', 'sitpcl_dump');
if (!fs.existsSync(DIR)) { console.error(`Không thấy thư mục ${DIR}`); process.exit(1); }
const files = fs.readdirSync(DIR).filter(f => /^sitpcl_dump_.*\.json$/.test(f)).sort();
if (!files.length) { console.error(`Không có sitpcl_dump_*.json trong ${DIR}`); process.exit(1); }

const NAME = { zh: 'ZS-CSD', en: 'Stanceosaurus' };
const LBL = { zh: ['Favor', 'Against', 'Neutral'], en: ['Supporting', 'Refuting', 'Other'] };
const mean = a => a.reduce((s, x) => s + x, 0) / a.length;
const std = a => a.length > 1 ? Math.sqrt(a.reduce((s, x) => s + (x - mean(a)) ** 2, 0) / (a.length - 1)) : NaN;
const f2 = x => (x == null || Number.isNaN(x)) ? '   -  ' : x.toFixed(2).padStart(6);

const groups = new Map();
for (const f of files) {
  const D = JSON.parse(fs.readFileSync(path.join(DIR, f), 'utf8'));
  if (D.smoke) { console.log(`(bỏ qua ${f}: smoke)`); continue; }
  const key = `${D.lang}|rep=${D.rep}|loss=${D.loss}|amp=${D.amp}`;
  if (!groups.has(key)) groups.set(key, []);
  groups.get(key).push({ file: f, ...D });
}

for (const [key, runs] of [...groups].sort()) {
  runs.sort((a, b) => Number(a.seed) - Number(b.seed));
  const lang = runs[0].lang, L = LBL[lang], zh = lang === 'zh';
  const seeds = runs.map(r => r.seed);
  const dup = seeds.filter((s, i) => seeds.indexOf(s) !== i);
  console.log('='.repeat(118));
  console.log(`SITPCL | ${NAME[lang]} | ${key.split('|').slice(1).join(' ')} | ${runs.length} seed: ${seeds.join(', ')}` +
    (dup.length ? `   !! TRÙNG SEED ${dup.join(', ')} — kiểm tra lại file` : ''));
  const head = ['epoch', 'dev mF1', L[0], L[1], L[2], 'Macro-F1', 'Acc'].concat(zh ? ['Noun', 'Claim'] : []);
  console.log('  ' + 'seed'.padEnd(8) + head.map(h => h.padStart(11)).join(''));
  const rowsOf = r => {
    const t = r.best_test;
    return [r.best_epoch, r.best_dev.macro_f1, t.per_class[0], t.per_class[1], t.per_class[2], t.macro_f1, t.acc]
      .concat(zh ? [t.noun, t.claim] : []);
  };
  const M = runs.map(rowsOf);
  for (let i = 0; i < runs.length; i++) {
    console.log('  ' + String(runs[i].seed).padEnd(8) +
      M[i].map((x, j) => (j === 0 ? String(x).padStart(6) : f2(x)).padStart(11)).join(''));
  }
  console.log('  ' + '-'.repeat(110));
  const cols = M[0].map((_, j) => M.map(r => r[j]));
  console.log('  ' + 'TB±ĐLC'.padEnd(8) + cols.map((c, j) => j === 0 ? ''.padStart(11)
    : `${mean(c).toFixed(2)}±${Number.isNaN(std(c)) ? '-' : std(c).toFixed(2)}`.padStart(11)).join(''));
  if (zh) console.log('  Tham chiếu bài ZS-CSD (TB 5 seed): Macro-F1 43.81 | Noun 47.54 | Claim 41.47');
  if (runs.length < 3) console.log(`  (mới có ${runs.length}/3 seed)`);
}
