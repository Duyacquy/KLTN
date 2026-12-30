// Sinh notebook vòng 2 của giải pháp 2, đợt A. Phần huấn luyện = mục (1) - (5) của tools/nbgen/bt_model.py, NGUYÊN VĂN.
//   node tools/nbgen/make_v2.js thay      A1: 60 mạng thầy (v2_teacher.py)
//   node tools/nbgen/make_v2.js hai       THẾ HỆ HAI, bước 1 (chỉ ZS): 15 học trò (phần định nghĩa của v2_student.py NGUYÊN VĂN + v2_hai.py). Thiết kế: docs/G2_THE_HE_HAI_THIET_KE.txt
//   node tools/nbgen/make_v2.js tro       A3: 30 học trò  (v2_student.py); cần results/g2_v2_soft/soft_<ds>.json do tools/v2_soft.py tạo từ kết quả A1
// Thiết kế + tiêu chí chốt trước: docs/G2_VONG2_THIET_KE.txt.   Chạy từ thư mục gốc repo.
const fs = require('fs');
const path = require('path');
const { NB, ROOT } = require('./paths');
const H = f => fs.readFileSync(path.join(__dirname, f), 'utf8').replace(/\r\n/g, '\n');
const toSrc = t => { const L = t.split('\n'); return L.map((l, i) => i < L.length - 1 ? l + '\n' : l); };
let n = 0;
const cell = (type, t) => type === 'code'
  ? { cell_type: 'code', execution_count: null, id: `v2-cell-${n++}`, metadata: {}, outputs: [], source: toSrc(t.replace(/\n+$/, '')) }
  : { cell_type: 'markdown', id: `v2-cell-${n++}`, metadata: {}, source: toSrc(t) };
const CUT = '# ---------------- (6) Chạy hết', bt = H('bt_model.py');
if (bt.split(CUT).length !== 2) throw new Error('bt_model.py: không tìm thấy đúng 1 mục (6)');
const HAVE = bt.slice(bt.indexOf('def have(name):'), bt.indexOf('JOBS = [(run, k)'));      // hàm chép file đã có từ phiên trước
const CORE = bt.split(CUT)[0] + '# ---------------- (6) File đã có thì bỏ qua ----------------\n' + HAVE;

const viec = process.argv[2];
if (!['thay', 'tro', 'hai'].includes(viec)) throw new Error("cần tham số 'thay' (bước A1), 'tro' (bước A3) hoặc 'hai' (thế hệ hai, chỉ ZS)");
const HOC = H('v2_student.py'); if (HOC.split('\nJOBS3 = ').length !== 2) throw new Error('v2_student.py: không tìm thấy đúng 1 dòng JOBS3');
const CODE = { thay: ['v2_teacher.py'], tro: ['v2_student.py'], hai: ['v2_hai.py'] }[viec].map(H); if (viec === 'hai') CODE.unshift(HOC.split('\nJOBS3 = ')[0]);      // chỉ lấy phần định nghĩa hàm, không chạy 30 học trò cũ
const DESC = {
  thay: {
    ten: 'bước A1: 60 mạng thầy', gio: { zscsd: 'khoảng 6,5 giờ', stance: 'khoảng 9,5 giờ' },
    than: [
      '**Việc:** huấn luyện 6 mạng của bậc thang × 10 cặp phần bị bỏ ra = **60 lần**. Mỗi mạng học 3 phần, dự đoán 2 phần còn lại.',
      '',
      '**Để làm gì:** tạo nhãn mềm mà KHÔNG mạng thầy nào thấy phần sẽ dùng để chấm học trò (thiết kế: `docs/G2_VONG2_THIET_KE.txt` mục 1).',
    ],
    sau: '`python -X utf8 tools/v2_soft.py` rồi `node tools/nbgen/make_v2.js tro`',
    chia: 'Muốn chạy hai phiên cho nhanh: đổi `CAP` ở cell 2 thành `[0, 1, 2, 3, 4]` và `[5, 6, 7, 8, 9]`; mỗi phiên ra một file zip tên khác nhau, tải về cả hai.',
  },
  tro: {
    ten: 'bước A3: 30 học trò', gio: { zscsd: 'khoảng 4 giờ', stance: 'khoảng 7 giờ' },
    than: [
      '**Việc:** 5 phần × 3 bản × {nhãn mềm; làm mượt đều} = **30 lần**. Mỗi mạng (kiến trúc N0) học 4 phần, dự đoán phần còn lại.',
      '',
      '**Đối chứng nhãn cứng đã có sẵn** (N0 × 3 bản × 5 phần của bậc thang và vòng 1). Mỗi học trò dùng đúng seed của bản đối chứng cùng phần: cùng khởi tạo, cùng lô, chỉ khác nhãn học.',
    ],
    sau: '`python -X utf8 tools/v2_local.py` (chấm cổng A và K2)',
    chia: 'Muốn chạy hai phiên cho nhanh: đổi `BAN` ở cell 2 thành `[0]` và `[1, 2]`; mỗi phiên ra một file zip tên khác nhau, tải về cả hai.',
  },
  hai: {
    ten: 'học trò thế hệ hai, bước 1: 15 học trò', gio: { zscsd: 'khoảng 2 giờ' },
    than: [
      '**Việc:** 5 phần × 3 bản = **15 lần**. Mỗi mạng (kiến trúc N0, PLM cỡ base) học 4 phần, dự đoán phần còn lại.',
      '',
      '**Khác học trò vòng 2 đúng một điểm:** mỗi epoch, mỗi hội thoại được viết chủ đề bằng một cách phát biểu bốc ngẫu nhiên ("X" hoặc "反对X"); cách ngược chiều thì đổi chỗ ủng hộ và phản đối trong nhãn học. Cùng seed, cùng lô, cùng số bước. Thiết kế và tiêu chí chốt trước: `docs/G2_THE_HE_HAI_THIET_KE.txt`.',
    ],
    sau: '`python -X utf8 tools/v2_hai.py`',
    chia: '',
  },
}[viec];
const MD = (ds, key) => [
  `# Giải pháp 2, vòng 2, ${DESC.ten} — ${ds}`,
  '',
  ...DESC.than,
  '',
  `**Thời gian ước tính:** ${DESC.gio[key]} (ngoại suy từ vòng 1; notebook in thời gian còn lại sau mỗi lần). Notebook **tự dừng trước giờ thứ 11** và vẫn ra file zip.`,
  '',
  '**Notebook không tạo và không in số nào trên test.** Lần nào bị sập (loss gần như không giảm) thì tự chạy lại 1 lần với seed khác, giữ cả hai file.',
  '',
  `**Cần tải về đúng 1 file:** \`v2_${key}_${viec}.zip\` (tab Output) → để vào \`results/g2_v2_dump/\` (hoặc thư mục gốc repo), rồi chạy ${DESC.sau}.`,
  '',
  '**Cài đặt Kaggle:** GPU T4 hoặc P100, Internet ON, thêm dataset ' + (key === 'zscsd' ? 'ZS-CSD (train_data.json…)' : 'Stanceosaurus reconstructed (train_conversations.json…)') +
  '. Dùng **Save Version → Save & Run All**. Tối đa 2 notebook chạy cùng lúc.',
  '',
  '**Chưa đủ khi hết giờ:** dòng cuối cùng ghi "CHƯA ĐỦ". Tạo phiên mới, gắn Output của phiên cũ làm Input (Add Input → Your Work) rồi chạy lại: phần đã có được bỏ qua. ' + DESC.chia,
  ...(key === 'zscsd' ? [] : ['', '**`vinai/bertweet-base` là gated repo:** bật secret `HF_TOKEN` cho notebook này (Add-ons → Secrets), như các notebook trước. Cell 3 kiểm tra việc này trước khi train.']),
].join('\n');

for (const [ds, key] of [['ZS-CSD', 'zscsd'], ['Stanceosaurus', 'stance']].slice(0, viec === 'hai' ? 1 : 2)) {
  n = 0;
  const SET = viec === 'thay'
    ? "PART, RUNS = 'A', ['N0', 'N1E', 'N1D', 'N2D', 'N3E', 'N3D']\nCAP = list(range(10))      # 10 cặp phần bị bỏ ra; chia phiên thì đổi ở đây"
    : "PART, RUNS = 'A', ['N0']\nBAN = [0, 1, 2]      # 3 bản (seed); chia phiên thì đổi ở đây";
  let soft = [];
  if (viec !== 'thay') {
    const s = JSON.parse(fs.readFileSync(path.join(process.env.V2_SOFT || path.join(ROOT, 'results', 'g2_v2_soft'), `soft_${key}.json`), 'utf8'));
    if (s.dataset !== key) throw new Error('nhãn mềm sai bộ dữ liệu');
    if (s.smoke && !process.env.V2_OUT) throw new Error('nhãn mềm này từ lần chạy thử, không được dùng để sinh notebook thật');
    const js = JSON.stringify(s); if (/['\\]/.test(js)) throw new Error('nhãn mềm có ký tự không nhúng được');
    soft = [cell('code', '# Nhãn mềm cho từng phần giữ lại (tools/v2_soft.py, đã qua phép thử rò rỉ), nhúng sẵn. Chỉ có bài TRAIN; sha dùng để chắc chắn khớp dữ liệu trên Kaggle.\nSOFT = json.loads(\'' + js + '\')')];
  }
  const nb = {
    cells: [
      cell('markdown', MD(ds, key)),
      cell('code', `import time\nT0 = time.time()\n!pip install -q transformers scikit-learn${key === 'stance' ? ' emoji' : ''}\nDATASET = '${key}'\n${SET}`),
      ...(key === 'stance' ? [cell('code', H('hf_login_cell.py'))] : []),
      cell('code', H('m4_data.py')),
      cell('code', H('bt_data.py')),
      cell('code', CORE),
      ...soft,
      ...CODE.map(s => cell('code', s)),
    ],
    metadata: { kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' }, language_info: { name: 'python' } },
    nbformat: 4, nbformat_minor: 5,
  };
  const fn = `v2-${viec}-${key}.ipynb`, out = process.env.V2_OUT ? path.join(process.env.V2_OUT, fn) : NB(fn);      // V2_SOFT, V2_OUT: chỉ dùng khi chạy thử
  fs.mkdirSync(path.dirname(out), { recursive: true });
  fs.writeFileSync(out, JSON.stringify(nb, null, 1) + '\n');
  console.log('wrote', path.relative(ROOT, out));
}
