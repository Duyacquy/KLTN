// Sinh 2 notebook M2 (quan hệ cùng phe / khác phe giữa bình luận cha và con), code dùng CHUNG tools/nbgen/m2_pair.py.
// Chạy: node tools/nbgen/make_m2.js   (từ thư mục gốc repo)
const fs = require('fs');
const path = require('path');
const { NB } = require('./paths');   // vị trí notebook trong notebooks/<nhóm>/
const ROOT = path.resolve(__dirname, '..', '..');
const H = f => fs.readFileSync(path.join(__dirname, f), 'utf8').replace(/\r\n/g, '\n');
const toSrc = t => { const L = t.split('\n'); return L.map((l, i) => i < L.length - 1 ? l + '\n' : l); };
const newId = () => Math.random().toString(16).slice(2, 10);
const cell = (type, t) => type === 'code'
  ? { cell_type: 'code', execution_count: null, id: newId(), metadata: {}, outputs: [], source: toSrc(t.replace(/\n+$/, '')) }
  : { cell_type: 'markdown', id: newId(), metadata: {}, source: toSrc(t) };

const MD = ds =>
  `# M2 — Quan hệ cùng phe / khác phe giữa hai bình luận (${ds})\n\n` +
  '**Mục tiêu module:** với mỗi cặp (bình luận cha, bình luận con trả lời nó) của **hai người khác nhau**, đoán hai người **cùng phe** hay ' +
  '**khác phe** đối với chủ đề. Quan hệ này **không cần hiểu chủ đề** ("Chuẩn luôn" / "Nói láo" đọc là biết) nên kỳ vọng **chuyển giao zero-shot**.\n\n' +
  '**Nhãn cặp** suy ra từ nhãn lập trường có sẵn của 2 bình luận (mỗi bình luận là câu cuối của một mẫu): cùng nhãn F/A → cùng phe, khác → khác phe; ' +
  'có Neutral → không có nhãn cặp. Nhãn train để học, dev để chọn epoch/biến thể, **test chỉ để chấm**.\n\n' +
  '**Biến thể** (mỗi biến thể 3 seed): `pair` (chỉ cha + con), `pair+target` (thêm chủ đề), `pair+ctx` (thêm bình luận mà cha đang trả lời).\n\n' +
  '**Mốc phải vượt** (cặp trả lời người khác trên test): luật "luôn theo đa số train"; quan hệ suy từ dự đoán LRKF v1 (ZS acc 48.8 / mF1 44.2; Stance acc 56.0 / mF1 55.9).\n\n' +
  '**Cần lấy:** bảng cuối notebook + **tải file `m2_dump_*.json`** (tab Output) để thử M3 trên máy local.\n\n' +
  '**Cài đặt Kaggle:** GPU T4/P100, Internet ON, thêm dataset ' + (ds === 'ZS-CSD' ? 'ZS-CSD (train_data.json…)' : 'Stanceosaurus reconstructed (train_conversations.json…)') + '.';

for (const [ds, key, fn] of [['ZS-CSD', 'zscsd', 'm2-pair-zscsd.ipynb'], ['Stanceosaurus', 'stance', 'm2-pair-stance.ipynb']]) {
  const nb = {
    cells: [
      cell('markdown', MD(ds)),
      cell('code', `!pip install -q transformers scikit-learn${key === 'stance' ? ' emoji' : ''}\nDATASET = '${key}'`),
      cell('code', H('m2_pair.py')),
    ],
    metadata: { kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' }, language_info: { name: 'python' } },
    nbformat: 4, nbformat_minor: 5,
  };
  fs.writeFileSync(NB(fn), JSON.stringify(nb, null, 1) + '\n');
  console.log('wrote', fn);
}
