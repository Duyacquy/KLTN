// Sinh 2 notebook M1 v2 bước 1 (trí nhớ đọc cả chuỗi), code dùng CHUNG tools/nbgen/m1_chain.py.
// Thiết kế + tiêu chí: docs/M1V2_BUOC1.txt. Chạy: node tools/nbgen/make_m1v2.js   (từ thư mục gốc repo)
const fs = require('fs');
const path = require('path');
const { NB } = require('./paths');
const H = f => fs.readFileSync(path.join(__dirname, f), 'utf8').replace(/\r\n/g, '\n');
const toSrc = t => { const L = t.split('\n'); return L.map((l, i) => i < L.length - 1 ? l + '\n' : l); };
const newId = () => Math.random().toString(16).slice(2, 10);
const cell = (type, t) => type === 'code'
  ? { cell_type: 'code', execution_count: null, id: newId(), metadata: {}, outputs: [], source: toSrc(t.replace(/\n+$/, '')) }
  : { cell_type: 'markdown', id: newId(), metadata: {}, source: toSrc(t) };

const MD = ds => [
  `# M1 v2 — Bước 1: "có lập trường" với trí nhớ đọc cả chuỗi (${ds})`,
  '',
  '**Vấn đề nhắm tới (R2):** bài không nhắc chủ đề nhưng vẫn có lập trường nhờ hội thoại (đồng tình với bài cha có lập trường), ' +
  'và ngược lại cuộc cãi trôi dần khỏi chủ đề qua nhiều lượt. M1 cũ chỉ thấy 1–2 bài trước. Thiết kế: `docs/M1V2_BUOC1.txt`.',
  '',
  '**3 biến thể × 3 seed**, mỗi biến thể khác M1 cũ đúng 1 điểm:',
  '- `tgt+par`: M1 cũ (chạy lại cùng điều kiện, làm mốc)',
  '- `ctx-all`: + chữ của các lượt cũ hơn bài cha (thêm THÔNG TIN)',
  '- `chain`: + GRU một chiều đọc cả chuỗi, mỗi lượt mã hoá như `tgt+par` (thêm TRÍ NHỚ)',
  '',
  '**Cần lấy:** bảng cuối notebook (kèm dòng `best epoch`) + **tải file `m1v2_dump_*.json`** (tab Output) rồi đặt vào `results/m1v2_dump/`.',
  '',
  '**Cài đặt Kaggle:** GPU T4/P100, Internet ON, thêm dataset ' +
  (ds === 'ZS-CSD' ? 'ZS-CSD (train_data.json…)' : 'Stanceosaurus reconstructed (train_conversations.json…)') + '. ' +
  'Nếu sợ hết giờ: thêm `VARIANTS = [...]` ở cell 2 để chạy từng phần (tên file dump có hậu tố biến thể; phân tích local tự gộp).',
].join('\n');

for (const [ds, key, fn] of [['ZS-CSD', 'zscsd', 'm1-chain-zscsd.ipynb'], ['Stanceosaurus', 'stance', 'm1-chain-stance.ipynb']]) {
  const nb = {
    cells: [
      cell('markdown', MD(ds)),
      cell('code', `!pip install -q transformers scikit-learn${key === 'stance' ? ' emoji' : ''}\nDATASET = '${key}'`),
      cell('code', H('m1_chain.py')),
    ],
    metadata: { kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' }, language_info: { name: 'python' } },
    nbformat: 4, nbformat_minor: 5,
  };
  fs.writeFileSync(NB(fn), JSON.stringify(nb, null, 1) + '\n');
  console.log('wrote', path.relative(path.resolve(__dirname, '..', '..'), NB(fn)));
}
