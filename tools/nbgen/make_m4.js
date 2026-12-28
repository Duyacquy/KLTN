// Sinh 2 notebook M4 (phe nào ủng hộ chủ đề), code dùng CHUNG tools/nbgen/m4_data.py + m4_camp.py.
// Thiết kế + tiêu chí chốt trước: docs/M4_THIET_KE.txt. Chạy: node tools/nbgen/make_m4.js   (từ thư mục gốc repo)
const fs = require('fs');
const path = require('path');
const { NB } = require('./paths');   // vị trí notebook trong notebooks/<nhóm>/
const H = f => fs.readFileSync(path.join(__dirname, f), 'utf8').replace(/\r\n/g, '\n');
const toSrc = t => { const L = t.split('\n'); return L.map((l, i) => i < L.length - 1 ? l + '\n' : l); };
let n = 0;                            // id cố định -> sinh lại không làm git thấy thay đổi giả
const cell = (type, t) => type === 'code'
  ? { cell_type: 'code', execution_count: null, id: `m4-cell-${n++}`, metadata: {}, outputs: [], source: toSrc(t.replace(/\n+$/, '')) }
  : { cell_type: 'markdown', id: `m4-cell-${n++}`, metadata: {}, source: toSrc(t) };

const MD = ds => [
  `# M4 — Phe nào ủng hộ chủ đề? (${ds})`,
  '',
  '**Mục tiêu module:** M2 + M3 chia người tham gia thành 2 phe nhưng không biết phe nào ủng hộ chủ đề. M4 chấm mỗi bài một ' +
  'điểm hướng; phe có điểm trung bình cao hơn là phe ủng hộ. Thiết kế: `docs/M4_THIET_KE.txt`.',
  '',
  '**2 biến thể × 5 phần chia chéo = 10 lần train**, cùng lô, khác đúng 1 điểm: `bai` (loss từng bài), ' +
  '`phe` (+ loss: trung bình phe ủng hộ > trung bình phe phản đối trong cùng chủ đề).',
  '',
  '**Notebook không in số nào trên test.** Điểm test nằm trong file riêng và chỉ được mở nếu qua cổng G0 ' +
  '(ZS ≥ 88/134 chủ đề, Stance ≥ 108/123 chủ đề, tính trên train ngoài mẫu + dev).',
  '',
  '**Cần lấy:** bảng cuối notebook + **tải mọi file `m4_dump_*.json` và `m4_test_*.json`** (tab Output), đặt vào `results/m4_dump/`, ' +
  'rồi chạy `python -X utf8 tools/m4_local.py`.',
  '',
  '**Cài đặt Kaggle:** GPU T4/P100, Internet ON, thêm dataset ' +
  (ds === 'ZS-CSD' ? 'ZS-CSD (train_data.json…)' : 'Stanceosaurus reconstructed (train_conversations.json…)') + '. ' +
  "File được lưu sau mỗi biến thể. Nếu sợ hết giờ: thêm `VARIANTS = ['bai']` (lượt khác `['phe']`) ở cell 2.",
  ...(ds === 'ZS-CSD' ? [] : ['', '**`vinai/bertweet-base` là gated repo:** đồng ý điều khoản ở trang mô hình trên Hugging Face, tạo token Read, ' +
    'thêm vào Kaggle Secrets với tên `HF_TOKEN` (Add-ons → Secrets) và **bật cho notebook này**. Cell 3 kiểm tra việc này trước khi train.']),
].join('\n');

for (const [ds, key, fn] of [['ZS-CSD', 'zscsd', 'm4-camp-zscsd.ipynb'], ['Stanceosaurus', 'stance', 'm4-camp-stance.ipynb']]) {
  n = 0;
  const nb = {
    cells: [
      cell('markdown', MD(ds)),
      cell('code', `!pip install -q transformers scikit-learn${key === 'stance' ? ' emoji' : ''}\nDATASET = '${key}'`),
      ...(key === 'stance' ? [cell('code', H('hf_login_cell.py'))] : []),      // bertweet-base là gated repo
      cell('code', H('m4_data.py')),
      cell('code', H('m4_camp.py')),
    ],
    metadata: { kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' }, language_info: { name: 'python' } },
    nbformat: 4, nbformat_minor: 5,
  };
  fs.mkdirSync(path.dirname(NB(fn)), { recursive: true });
  fs.writeFileSync(NB(fn), JSON.stringify(nb, null, 1) + '\n');
  console.log('wrote', path.relative(path.resolve(__dirname, '..', '..'), NB(fn)));
}
