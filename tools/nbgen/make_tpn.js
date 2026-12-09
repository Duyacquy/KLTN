// Sinh 2 notebook (ZS-CSD): TPN (chuẩn hoá cực target) + cell COD + cell chẩn đoán TPN
//   tpn-v1-zscsd.ipynb : nền LRKF v1 (relational-knowledge-fusion-with-zscsd.ipynb)
//   tpn-v2-zscsd.ipynb : nền LRKF v2 (rkf-zscsd-C-paperlayers.ipynb)
// Chạy: node tools/nbgen/make_tpn.js   (từ thư mục gốc repo)
const fs = require('fs');
const path = require('path');
const { NB } = require('./paths');   // vị trí notebook trong notebooks/<nhóm>/
const ROOT = path.resolve(__dirname, '..', '..');
const H = f => fs.readFileSync(path.join(__dirname, f), 'utf8').replace(/\r\n/g, '\n');

const toSrc = t => { const L = t.split('\n'); return L.map((l, i) => i < L.length - 1 ? l + '\n' : l); };
const src = c => Array.isArray(c.source) ? c.source.join('') : c.source;
const load = f => JSON.parse(fs.readFileSync(NB(f), 'utf8'));
const save = (f, nb) => { fs.writeFileSync(NB(f), JSON.stringify(nb, null, 1) + '\n'); console.log('wrote', f); };
const newId = () => Math.random().toString(16).slice(2, 10);
const codeCell = t => ({ cell_type: 'code', execution_count: null, id: newId(), metadata: {}, outputs: [], source: toSrc(t.replace(/\n+$/, '')) });

function replaceOnce(nb, a, b) {
  let hits = 0;
  for (const c of nb.cells) {
    const s = src(c);
    const n = s.split(a).length - 1;
    if (n) { hits += n; c.source = toSrc(s.split(a).join(b)); }
  }
  if (hits !== 1) throw new Error(`"${a.slice(0, 70)}" khớp ${hits} lần (cần đúng 1)`);
}

const MD = base =>
  `# TPN — Chuẩn hoá cực của target trên nền ${base} (ZS-CSD)\n\n` +
  `**Chỉ khác ${base} ở một điểm: TPN** (Target Polarity Normalization).\n\n` +
  '**Phát hiện dẫn tới TPN (đo trực tiếp trên train):** 52 chủ đề xuất hiện ở cả 2 dạng "X" và "反对X / 讨厌X". ' +
  'Đó là **cùng hội thoại, cùng nội dung** (3.050 cặp mẫu giống hệt nhau, ~51% train) nhưng nhãn Favor/Against **đảo ngược ở 2.103/2.104 cặp**. ' +
  'Cùng một câu mang cả 2 nhãn, chỉ khác tiền tố của target → mô hình không học được chiều từ nội dung, và thực tế nó đoán chiều theo **vị trí trong cây** ' +
  '(LRKF v1: bài gốc → Against 44/45 cây, lượt 2 → Favor 93%; chiều đúng chỉ 52.7%).\n\n' +
  '**TPN:** tách target thành lõi + cực bằng danh sách tiền tố (反对/反感/不喜欢/讨厌/抵制/排斥/厌恶/不愿意/不支持/不赞成/拒绝/吐槽 → cực âm; ' +
  '支持/赞成/喜欢/建议/应当/应该 → cực dương). Mô hình đọc **lõi** và học nhãn đã quy về lõi (đảo F/A khi cực âm) — các cặp soi gương trở thành nhất quán. ' +
  'Khi đánh giá, dự đoán **và** nhãn được đảo về không gian gốc trước khi tính F1, nên số liệu so được trực tiếp với các bản trước. ' +
  'TPN chỉ dùng chữ của target (đầu vào), áp dụng như nhau cho train/dev/test.\n\n' +
  '**Lưu ý minh bạch:** sau chuẩn hoá, 13/45 cây test có lõi target đã xuất hiện trong train (vd "不喜欢吴艳妮" → "吴艳妮"). Đây là tính chất của bộ dữ liệu; ' +
  'cell chẩn đoán báo riêng kết quả trên cây có lõi đã thấy / chưa thấy để đánh giá phần zero-shot thật.\n\n' +
  '**Cell sau train:** (1) COD trên checkpoint tốt nhất — nếu TPN cho mô hình đọc được chiều, cấu trúc phe sẽ khuếch đại; (2) chẩn đoán TPN.\n\n' +
  '**Kết quả cần lấy:** bảng "TÌM THẤY BEST MODEL MỚI" cuối cùng (= kết quả TPN), toàn bộ output cell COD và cell `[TPN] CHẨN ĐOÁN`, ' +
  'và 3 dòng `--> [TPN] ...` lúc nạp dữ liệu.\n\n---\n\n';

function build(srcNb, out, oldType, newType, baseName) {
  const nb = load(srcNb);
  replaceOnce(nb, `"model_type": "${oldType}",`, `"model_type": "${newType}",`);
  replaceOnce(nb, 'class DataProcessorP2:', H('tpn_helpers.py') + '\nclass DataProcessorP2:');
  replaceOnce(nb, "        content = json.load(open(file_path, 'r', encoding='utf-8'))\n",
    "        content = json.load(open(file_path, 'r', encoding='utf-8'))\n" +
    "        n_flip = tpn_apply(content)   # [TPN]\n" +
    "        print(f'--> [TPN] {mode}: {n_flip}/{len(content)} mẫu có target phủ định -> quy về lõi, đảo nhãn F/A')\n");
  replaceOnce(nb, "            'target_type': dialogue.get('target_type', 'n')\n        }",
    "            'target_type': dialogue.get('target_type', 'n'),\n            'tpn_flip': dialogue.get('tpn_flip', False)   # [TPN]\n        }");
  replaceOnce(nb, "            'target_type': target_types\n        }",
    "            'target_type': target_types,\n            'tpn_flip': [item['tpn_flip'] for item in batch]   # [TPN]\n        }");
  replaceOnce(nb, "                labels = data['label'].detach().cpu().numpy().reshape(-1)\n",
    "                labels = data['label'].detach().cpu().numpy().reshape(-1)\n" +
    "                _fl = np.array(data['tpn_flip'], dtype=bool)   # [TPN] quy dự đoán VÀ nhãn về không gian gốc trước khi tính F1\n" +
    "                seq_output = np.where(_fl & (seq_output < 2), 1 - seq_output, seq_output)\n" +
    "                labels = np.where(_fl & (labels < 2), 1 - labels, labels)\n");
  nb.cells.push(codeCell(H('cod_cell.py')));
  nb.cells.push(codeCell(H('tpn_diag_cell.py')));
  const c0 = nb.cells[0];
  c0.source = toSrc(MD(baseName) + src(c0));
  save(out, nb);
}

build('relational-knowledge-fusion-with-zscsd.ipynb', 'tpn-v1-zscsd.ipynb', 'Relational_Knowledge_Fusion', 'LRKFv1_TPN', 'LRKF v1');
build('rkf-zscsd-C-paperlayers.ipynb', 'tpn-v2-zscsd.ipynb', 'RKF_PaperLayers', 'LRKFv2_TPN', 'LRKF v2 (paper layers)');
