// Sinh 2 notebook vòng 1 của giải pháp 2. Phần huấn luyện = mục (1) - (5) của tools/nbgen/bt_model.py, NGUYÊN VĂN + tools/nbgen/g2_model.py; nhãn mềm nhúng từ results/g2_soft/.
// Thiết kế + tiêu chí chốt trước: docs/GIAI_PHAP_2.txt.   Chạy: python -X utf8 tools/nbgen/g2_soft.py ; node tools/nbgen/make_g2.js   (từ thư mục gốc repo)
const fs = require('fs');
const path = require('path');
const { NB, ROOT } = require('./paths');
const H = f => fs.readFileSync(path.join(__dirname, f), 'utf8').replace(/\r\n/g, '\n');
const toSrc = t => { const L = t.split('\n'); return L.map((l, i) => i < L.length - 1 ? l + '\n' : l); };
let n = 0;
const cell = (type, t) => type === 'code'
  ? { cell_type: 'code', execution_count: null, id: `g2-cell-${n++}`, metadata: {}, outputs: [], source: toSrc(t.replace(/\n+$/, '')) }
  : { cell_type: 'markdown', id: `g2-cell-${n++}`, metadata: {}, source: toSrc(t) };
const CUT = '# ---------------- (6) Chạy hết', bt = H('bt_model.py');
if (bt.split(CUT).length !== 2) throw new Error('bt_model.py: không tìm thấy đúng 1 mục (6)');
const HAVE = bt.slice(bt.indexOf('def have(name):'), bt.indexOf('JOBS = [(run, k)'));      // hàm chép file đã có từ phiên trước
const CORE = bt.split(CUT)[0] + '# ---------------- (6) File đã có thì bỏ qua ----------------\n' + HAVE;

const MD = (ds, key) => [
  `# Giải pháp 2, vòng 1 — ${ds}`,
  '',
  '**Hai câu hỏi** (thiết kế và tiêu chí chốt trước: `docs/GIAI_PHAP_2.txt`):',
  '1. Hệ 6 mạng theo vai có hơn việc chỉ ghép 3 bản N0 giống nhau không? → **V1:** N0 thêm 2 seed × 5 phần = 10 lần huấn luyện.',
  '2. Dồn được hệ đó về **một mạng** không? → **V2:** nhãn thật / nhãn thật + nhãn mềm ngoài chủ đề / nhãn thật + làm mượt đều, 3 seed = 9 lần.',
  '',
  '**19 lần huấn luyện.** Lần nào bị sập (loss gần như không giảm) thì tự chạy lại 1 lần với seed khác, giữ cả hai file.',
  '',
  '**Notebook không in số nào trên test.** Nhãn test bị bỏ ngay khi nạp dữ liệu.',
  '',
  `**Cần tải về đúng 1 file:** \`g2_${key}_V1V2.zip\` (tab Output) → để vào thư mục gốc \`D:/KLTN\`, rồi chạy \`python -X utf8 tools/g2_local.py\`.`,
  '',
  '**Cài đặt Kaggle:** GPU T4 hoặc P100, Internet ON, thêm dataset ' + (key === 'zscsd' ? 'ZS-CSD (train_data.json…)' : 'Stanceosaurus reconstructed (train_conversations.json…)') +
  '. Dùng **Save Version → Save & Run All**. Tối đa 2 notebook chạy cùng lúc.',
  '',
  '**Hết giờ giữa chừng:** file được lưu sau mỗi lần huấn luyện. Tạo phiên mới, gắn Output của phiên cũ làm Input (Add Input → Your Work) rồi chạy lại: phần đã có được bỏ qua. ' +
  "Hoặc chia sẵn làm 2 phiên: đổi `VIEC` ở cell 2 thành `'V1'` rồi `'V2'`; mỗi phiên ra một file zip riêng, tải về cả hai.",
  ...(key === 'zscsd' ? [] : ['', '**`vinai/bertweet-base` là gated repo:** bật secret `HF_TOKEN` cho notebook này (Add-ons → Secrets), như các notebook trước. Cell 3 kiểm tra việc này trước khi train.']),
].join('\n');

for (const [ds, key] of [['ZS-CSD', 'zscsd'], ['Stanceosaurus', 'stance']]) {
  n = 0;
  const soft = JSON.parse(fs.readFileSync(path.join(ROOT, 'results', 'g2_soft', `soft_${key}.json`), 'utf8'));
  if (soft.dataset !== key) throw new Error('nhãn mềm sai bộ dữ liệu');
  const fn = `g2-${key}.ipynb`;
  const nb = {
    cells: [
      cell('markdown', MD(ds, key)),
      cell('code', `!pip install -q transformers scikit-learn${key === 'stance' ? ' emoji' : ''}\nDATASET = '${key}'\nVIEC = 'V1V2'        # hoặc 'V1', 'V2' nếu muốn chia làm 2 phiên\nPART, RUNS = 'A', ['N0']`),
      ...(key === 'stance' ? [cell('code', H('hf_login_cell.py'))] : []),
      cell('code', H('m4_data.py')),
      cell('code', H('bt_data.py')),
      cell('code', CORE),
      cell('code', '# Nhãn mềm ngoài chủ đề (tools/nbgen/g2_soft.py), nhúng sẵn. Chỉ có bài TRAIN; sha dùng để chắc chắn khớp dữ liệu trên Kaggle.\nSOFT = ' + JSON.stringify(soft)),
      cell('code', H('g2_model.py')),
    ],
    metadata: { kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' }, language_info: { name: 'python' } },
    nbformat: 4, nbformat_minor: 5,
  };
  fs.mkdirSync(path.dirname(NB(fn)), { recursive: true });
  fs.writeFileSync(NB(fn), JSON.stringify(nb, null, 1) + '\n');
  console.log('wrote', path.relative(ROOT, NB(fn)));
}
