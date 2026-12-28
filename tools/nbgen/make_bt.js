// Sinh 4 notebook bậc thang N0 - N3 (A: N0 + N1, B: N2 + N3), code dùng CHUNG tools/nbgen/m4_data.py + bt_data.py + bt_model.py.
// Thiết kế + tiêu chí chốt trước: docs/BAC_THANG_THIET_KE.txt. Chạy: node tools/nbgen/make_bt.js   (từ thư mục gốc repo)
const fs = require('fs');
const path = require('path');
const { NB } = require('./paths');   // vị trí notebook trong notebooks/<nhóm>/
const H = f => fs.readFileSync(path.join(__dirname, f), 'utf8').replace(/\r\n/g, '\n');
const toSrc = t => { const L = t.split('\n'); return L.map((l, i) => i < L.length - 1 ? l + '\n' : l); };
let n = 0;                            // id cố định -> sinh lại không làm git thấy thay đổi giả
const cell = (type, t) => type === 'code'
  ? { cell_type: 'code', execution_count: null, id: `bt-cell-${n++}`, metadata: {}, outputs: [], source: toSrc(t.replace(/\n+$/, '')) }
  : { cell_type: 'markdown', id: `bt-cell-${n++}`, metadata: {}, source: toSrc(t) };

const DESC = {
  A: ['N0 và N1', '`N0` kiểu cũ: đọc riêng từng lượt, trộn vector, softmax 3 lớp · `N1E` PLM riêng cho câu "có lập trường không?" · `N1D` PLM riêng cho câu "nghiêng về đâu?".'],
  B: ['N2 và N3', '`N2D` như N1D + dạy trực tiếp quan hệ cùng / khác phe · `N3E` đọc chung chủ đề, cha, lượt cũ và bài, câu "có lập trường không?" · `N3D` đọc chung, hai đầu: hướng và quan hệ.'],
};
const MD = (ds, part) => [
  `# Bậc thang ${DESC[part][0]} — ${ds} (notebook ${part})`,
  '',
  '**Mục tiêu:** kiểm xem mỗi module có làm đúng việc mang tên nó hay không, khi mỗi bậc chỉ đổi một thứ. Thiết kế và tiêu chí chốt trước: `docs/BAC_THANG_THIET_KE.txt`.',
  '',
  `**3 mô hình × 5 phần chia chéo = 15 lần huấn luyện.** ${DESC[part][1]}`,
  '',
  '**Notebook không in số nào trên test.** Dự đoán test nằm trong file riêng, chưa mở. Nhãn test bị bỏ ngay khi nạp dữ liệu.',
  '',
  `**Cần tải về đúng 1 file:** \`bt_${ds === 'ZS-CSD' ? 'zscsd' : 'stance'}_${part}.zip\` (tab Output) → để nguyên vào \`results/bt_dump/\`, rồi chạy \`python -X utf8 tools/bt_local.py\`.`,
  '',
  '**Cài đặt Kaggle:** GPU T4 hoặc P100, Internet ON, thêm dataset ' +
  (ds === 'ZS-CSD' ? 'ZS-CSD (train_data.json…)' : 'Stanceosaurus reconstructed (train_conversations.json…)') + '. ' +
  'Nên dùng **Save Version → Save & Run All**. Tối đa 2 notebook chạy cùng lúc.',
  '',
  '**Hết giờ giữa chừng:** file được lưu sau mỗi lần huấn luyện. Tạo phiên mới, gắn Output của phiên cũ làm Input (Add Input → Your Work) rồi chạy lại: phần đã có được bỏ qua. ' +
  'Hoặc chia sẵn: thêm `FOLDS = [0, 1, 2]` (phiên khác `[3, 4]`) ở cell 2; khi đó tên file zip vẫn vậy, nhớ đổi tên trước khi để chung thư mục.',
  ...(ds === 'ZS-CSD' ? [] : ['', '**`vinai/bertweet-base` là gated repo:** đồng ý điều khoản ở trang mô hình trên Hugging Face, tạo token Read, ' +
    'thêm vào Kaggle Secrets với tên `HF_TOKEN` (Add-ons → Secrets) và **bật cho notebook này**. Cell 3 kiểm tra việc này trước khi train.']),
].join('\n');

for (const [ds, key] of [['ZS-CSD', 'zscsd'], ['Stanceosaurus', 'stance']]) for (const part of ['A', 'B']) {
  n = 0;
  const fn = `bt-${part}-${key}.ipynb`;
  const nb = {
    cells: [
      cell('markdown', MD(ds, part)),
      cell('code', `!pip install -q transformers scikit-learn${key === 'stance' ? ' emoji' : ''}\nDATASET = '${key}'\nPART = '${part}'`),
      ...(key === 'stance' ? [cell('code', H('hf_login_cell.py'))] : []),      // bertweet-base là gated repo
      cell('code', H('m4_data.py')),
      cell('code', H('bt_data.py')),
      cell('code', H('bt_model.py')),
    ],
    metadata: { kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' }, language_info: { name: 'python' } },
    nbformat: 4, nbformat_minor: 5,
  };
  fs.mkdirSync(path.dirname(NB(fn)), { recursive: true });
  fs.writeFileSync(NB(fn), JSON.stringify(nb, null, 1) + '\n');
  console.log('wrote', path.relative(path.resolve(__dirname, '..', '..'), NB(fn)));
}
