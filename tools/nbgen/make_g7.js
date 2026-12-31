// Sinh 2 notebook thử "khen hay chê sự việc gốc" (tools/nbgen/g7_huong.py). Thiết kế + tiêu chí chốt trước: docs/G7_DINH_HUONG_THEO_PHE.txt.
//   node tools/nbgen/make_g7.js        Chạy từ thư mục gốc repo.
const fs = require('fs');
const path = require('path');
const { NB, ROOT } = require('./paths');
const H = f => fs.readFileSync(path.join(__dirname, f), 'utf8').replace(/\r\n/g, '\n');
const toSrc = t => { const L = t.split('\n'); return L.map((l, i) => i < L.length - 1 ? l + '\n' : l); };
let n = 0;
const cell = (type, t) => type === 'code'
  ? { cell_type: 'code', execution_count: null, id: `g7-cell-${n++}`, metadata: {}, outputs: [], source: toSrc(t.replace(/\n+$/, '')) }
  : { cell_type: 'markdown', id: `g7-cell-${n++}`, metadata: {}, source: toSrc(t) };
const MD = (ds, key) => [
  `# G7: câu này khen hay chê sự việc gốc? — ${ds}`,
  '',
  '**Câu hỏi:** mạng đoán sai phe ở chủ đề lạ. Một nguyên nhân: cùng một lời chê X, chủ đề "X" thì nhãn là phản đối, chủ đề "反对X" thì nhãn là ủng hộ. Nếu đưa nhãn về cùng chiều (khen / chê sự việc gốc) thì PLM có học được điều dùng được cho chủ đề mới không?',
  '',
  '**Hai nhánh, chỉ khác nhãn:** `cung_chieu` và `nhu_cu` (đối chứng). 5 phần × 3 seed × 2 nhánh = 30 mạng nhỏ, 3 epoch cố định, không dùng dev để chọn gì.',
  '',
  `**Thời gian ước tính:** ${key === 'zscsd' ? 'khoảng 1–1.5 giờ' : 'khoảng 1.5–2 giờ'} (chưa đo thật; notebook in thời gian còn lại sau mỗi mạng).` + (key === 'zscsd' ? ' **Chạy notebook này trước.**' : ' **Chỉ chạy khi ZS-CSD đã đạt tiêu chí C1.**'),
  '',
  '**Cài đặt Kaggle:** GPU T4 hoặc P100, Internet ON, thêm dataset ' + (key === 'zscsd' ? 'ZS-CSD (train_data.json…)' : 'Stanceosaurus reconstructed (train_conversations.json…)') +
  '. Bấm **Save Version → Save & Run All** rồi tắt máy được.',
  ...(key === 'zscsd' ? [] : ['', '**`vinai/bertweet-base` là gated repo:** bật secret `HF_TOKEN` cho notebook này (Add-ons → Secrets), như các notebook trước. Cell 3 kiểm tra việc này trước khi train.']),
  '',
  `**Tải về đúng 1 file:** \`g7_${key}_huong.zip\` (tab Output) → để vào thư mục gốc repo. **Notebook không đọc file test.**`,
].join('\n');
for (const [ds, key] of [['ZS-CSD', 'zscsd'], ['Stanceosaurus', 'stance']]) {
  n = 0;
  const nb = {
    cells: [
      cell('markdown', MD(ds, key)),
      cell('code', `import time\nT0 = time.time()\n!pip install -q transformers scikit-learn${key === 'stance' ? ' emoji' : ''}\nDATASET = '${key}'`),
      ...(key === 'stance' ? [cell('code', H('hf_login_cell.py'))] : []),
      cell('code', H('m4_data.py')), cell('code', H('bt_data.py')), cell('code', H('g7_huong.py')),
    ],
    metadata: { kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' }, language_info: { name: 'python' } },
    nbformat: 4, nbformat_minor: 5,
  };
  const out = NB(`g7-huong-${key}.ipynb`); fs.mkdirSync(path.dirname(out), { recursive: true });
  fs.writeFileSync(out, JSON.stringify(nb, null, 1) + '\n'); console.log('wrote', path.relative(ROOT, out));
}
