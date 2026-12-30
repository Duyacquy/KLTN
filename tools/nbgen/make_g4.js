// Sinh 2 notebook thử "mỗi câu là một chủ đề" (tools/nbgen/g4_cau.py). Thiết kế + tiêu chí chốt trước: docs/G4_CAU_LAM_CHU_DE.txt.
//   node tools/nbgen/make_g4.js        Chạy từ thư mục gốc repo.
const fs = require('fs');
const path = require('path');
const { NB, ROOT } = require('./paths');
const H = f => fs.readFileSync(path.join(__dirname, f), 'utf8').replace(/\r\n/g, '\n');
const toSrc = t => { const L = t.split('\n'); return L.map((l, i) => i < L.length - 1 ? l + '\n' : l); };
let n = 0;
const cell = (type, t) => type === 'code'
  ? { cell_type: 'code', execution_count: null, id: `g4-cell-${n++}`, metadata: {}, outputs: [], source: toSrc(t.replace(/\n+$/, '')) }
  : { cell_type: 'markdown', id: `g4-cell-${n++}`, metadata: {}, source: toSrc(t) };
const MD = (ds, key) => [
  `# G4: mỗi câu là một chủ đề — ${ds}`,
  '',
  '**Câu hỏi:** mạng đoán sai phe ở chủ đề lạ vì chỉ có khoảng 100 chủ đề để học. Nếu cho mỗi câu có lập trường đóng vai một chủ đề (hàng nghìn "chủ đề", nhãn suy từ chính tập train) thì mạng có đọc được phe ở chủ đề lạ không?',
  '',
  '**Hai nhánh, cùng lô, cùng seed:** `goc` (chỉ chủ đề thật, đối chứng) và `cau` (thêm câu làm chủ đề). 18 lượt × 2 nhánh = 36 mạng, lượt quan trọng chạy trước.',
  '',
  `**Thời gian ước tính:** ${key === 'zscsd' ? 'khoảng 6–8 giờ' : 'khoảng 9–11 giờ'} (chưa đo thật; notebook in thời gian còn lại sau mỗi mạng). Notebook **tự dừng trước giờ thứ 11** và vẫn ra file zip dùng được.`,
  '',
  '**Cài đặt Kaggle:** GPU T4 hoặc P100, Internet ON, thêm dataset ' + (key === 'zscsd' ? 'ZS-CSD (train_data.json…)' : 'Stanceosaurus reconstructed (train_conversations.json…)') +
  '. Bấm **Save Version → Save & Run All** rồi tắt máy được. Hai notebook chạy cùng lúc được.',
  ...(key === 'zscsd' ? [] : ['', '**`vinai/bertweet-base` là gated repo:** bật secret `HF_TOKEN` cho notebook này (Add-ons → Secrets), như các notebook trước. Cell 3 kiểm tra việc này trước khi train.']),
  '',
  `**Tải về đúng 1 file:** \`g4_${key}_cau.zip\` (tab Output) → để vào thư mục gốc repo. **Notebook không đọc file test.**`,
].join('\n');
for (const [ds, key] of [['ZS-CSD', 'zscsd'], ['Stanceosaurus', 'stance']]) {
  n = 0;
  const nb = {
    cells: [
      cell('markdown', MD(ds, key)),
      cell('code', `import time\nT0 = time.time()\n!pip install -q transformers scikit-learn${key === 'stance' ? ' emoji' : ''}\nDATASET = '${key}'`),
      ...(key === 'stance' ? [cell('code', H('hf_login_cell.py'))] : []),
      cell('code', H('m4_data.py')), cell('code', H('bt_data.py')), cell('code', H('g4_cau.py')),
    ],
    metadata: { kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' }, language_info: { name: 'python' } },
    nbformat: 4, nbformat_minor: 5,
  };
  const out = NB(`g4-cau-${key}.ipynb`); fs.mkdirSync(path.dirname(out), { recursive: true });
  fs.writeFileSync(out, JSON.stringify(nb, null, 1) + '\n'); console.log('wrote', path.relative(ROOT, out));
}
