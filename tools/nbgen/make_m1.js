// Sinh 2 notebook M1 (có lập trường vs trung lập), code dùng CHUNG tools/nbgen/m1_presence.py.
// Thiết kế: docs/M1_THIET_KE.txt. Chạy: node tools/nbgen/make_m1.js   (từ thư mục gốc repo)
const fs = require('fs');
const path = require('path');
const { NB } = require('./paths');   // vị trí notebook trong notebooks/<nhóm>/
const H = f => fs.readFileSync(path.join(__dirname, f), 'utf8').replace(/\r\n/g, '\n');
const toSrc = t => { const L = t.split('\n'); return L.map((l, i) => i < L.length - 1 ? l + '\n' : l); };
const newId = () => Math.random().toString(16).slice(2, 10);
const cell = (type, t) => type === 'code'
  ? { cell_type: 'code', execution_count: null, id: newId(), metadata: {}, outputs: [], source: toSrc(t.replace(/\n+$/, '')) }
  : { cell_type: 'markdown', id: newId(), metadata: {}, source: toSrc(t) };

const MD = ds => [
  `# M1 — Có lập trường hay trung lập? (${ds})`,
  '',
  '**Mục tiêu module:** đoán bài cuối **có đứng về một phía** với chủ đề (Favor/Against) hay **trung lập**. ' +
  'Trần nếu M1 hoàn hảo (giữ chiều của LRKF): ZS-CSD 45.61 → 68.00, Stanceosaurus 62.15 → 81.54. Thiết kế: `docs/M1_THIET_KE.txt`.',
  '',
  '**Biến thể** (mỗi biến thể 3 seed, mỗi bước thêm đúng 1 nguồn thông tin): `tgt` (chủ đề + bài cuối), ' +
  '`tgt+par` (+ bài cha: lập trường qua hội thoại, tiếp nối chuỗi trung lập), `tgt+par+gp` (+ bài ông).',
  '',
  '**Mốc phải vượt** (test): LRKF v1 tách Neutral — ZS AUC 73.73, Stanceosaurus AUC 82.67; ' +
  'đặc trưng thủ công + hồi quy logistic — ZS 71.68, Stance 74.77.',
  '',
  '**Cần lấy:** bảng cuối notebook (kèm dòng `best epoch`) + **tải file `m1_dump_*.json`** (tab Output) rồi đặt vào `results/m1_dump/`.',
  '',
  '**Cài đặt Kaggle:** GPU T4/P100, Internet ON, thêm dataset ' +
  (ds === 'ZS-CSD' ? 'ZS-CSD (train_data.json…)' : 'Stanceosaurus reconstructed (train_conversations.json…)') + '. ' +
  'Nếu sợ hết giờ: thêm `VARIANTS = [...]` ở cell 2 để chạy từng phần (tên file dump sẽ có hậu tố biến thể).',
].join('\n');

for (const [ds, key, fn] of [['ZS-CSD', 'zscsd', 'm1-presence-zscsd.ipynb'], ['Stanceosaurus', 'stance', 'm1-presence-stance.ipynb']]) {
  const nb = {
    cells: [
      cell('markdown', MD(ds)),
      cell('code', `!pip install -q transformers scikit-learn${key === 'stance' ? ' emoji' : ''}\nDATASET = '${key}'`),
      cell('code', H('m1_presence.py')),
    ],
    metadata: { kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' }, language_info: { name: 'python' } },
    nbformat: 4, nbformat_minor: 5,
  };
  fs.writeFileSync(NB(fn), JSON.stringify(nb, null, 1) + '\n');
  console.log('wrote', path.relative(path.resolve(__dirname, '..', '..'), NB(fn)));
}
