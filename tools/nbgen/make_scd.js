// Sinh 2 notebook dùng CÙNG MỘT phương pháp SCD (Social-Consistency Decoding) trên nền LRKF v1:
//   scd-zscsd.ipynb  : relational-knowledge-fusion-with-zscsd.ipynb (train y hệt) + adapter ZS + scd_cell.py
//   scd-stance.ipynb : relational-knowledge-fusion-with-stanceosaurus.ipynb (train y hệt) + adapter Stance + scd_cell.py
// Cell phương pháp (scd_cell.py) GIỐNG HỆT nhau ở 2 notebook; adapter chỉ đọc dữ liệu về định dạng chung.
// Chạy: node tools/nbgen/make_scd.js   (từ thư mục gốc repo)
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

const MD = ds =>
  `# LRKF v1 + SCD — Social-Consistency Decoding (${ds})\n\n` +
  '**Một phương pháp, hai dataset.** Notebook ZS-CSD và Stanceosaurus dùng **cùng một cell SCD** (giống hệt từng dòng); ' +
  'chỉ cell adapter đọc dữ liệu là khác. Phần train **y hệt LRKF v1**; SCD chạy lúc dự đoán trên checkpoint tốt nhất, ' +
  'nên LRKF v1 và LRKF v1 + SCD được so trên **cùng checkpoint** (không bị nhiễu giữa các lần train). Chi phí 0 đồng, không LLM.\n\n' +
  '**Ý tưởng:** lập trường của một bài không chỉ nằm trong câu chữ mà còn ở **người viết** và **vị trí xã hội** của họ trong hội thoại. ' +
  'SCD gộp 3 nguồn bằng chứng về chiều lập trường (Favor/Supporting vs Against/Refuting):\n' +
  '1. **Bài:** xác suất của LRKF v1 + bằng chứng NLI zero-shot (mDeBERTa XNLI, không fine-tune, độc lập với target đã thấy khi train);\n' +
  '2. **Người viết:** cộng bằng chứng mọi bài của cùng người trong cùng target (đo trên train: một người giữ cùng chiều ~94% ở cả 2 dataset);\n' +
  '3. **Mạng trả lời:** trường trung bình Ising trên đồ thị người dùng, hệ số ghép J **đo từ train** ' +
  '(ZS-CSD: trả lời thường là phản bác → J < 0; Stanceosaurus: gần như không quan hệ → J ≈ 0). Không giả định trước.\n\n' +
  'Neutral/Other giữ nguyên theo LRKF v1. Mọi siêu tham số (μ, kiểu NLI, γ, κ) chọn trên dev, có lựa chọn "base" = LRKF v1.\n\n' +
  '**Lưu ý thiết lập:** SCD dùng thêm các bài khác trong cùng target/cây (chỉ đầu vào, không nhãn) — suy luận cấp hội thoại. ' +
  'Tiền lệ: collective stance classification (Murakami & Raymond 2010; Walker et al. 2012; Sridhar et al. 2015) — phải trích dẫn.\n\n' +
  '**Kết quả cần lấy:** toàn bộ output cell SCD (cuối notebook): thống kê train, bảng ABLATION, dòng `KẾT QUẢ SCD`, bảng kết quả và phần chẩn đoán; ' +
  'và **tải file `scd_dump_*.json`** (tab Output) — xác suất LRKF + điểm NLI của dev/test, để thử biến thể SCD trên máy local.\n\n---\n\n';

// ---- ZS-CSD ----
{
  const nb = load('relational-knowledge-fusion-with-zscsd.ipynb');
  replaceOnce(nb, '"model_type": "Relational_Knowledge_Fusion",', '"model_type": "LRKFv1_SCD",');
  nb.cells.push(codeCell(H('scd_adapter_zscsd.py')));
  nb.cells.push(codeCell(H('scd_cell.py')));
  nb.cells[0].source = toSrc(MD('ZS-CSD') + src(nb.cells[0]));
  save('scd-zscsd.ipynb', nb);
}

// ---- Stanceosaurus ----
{
  const nb = load('relational-knowledge-fusion-with-stanceosaurus.ipynb');
  replaceOnce(nb, "            'label': int(s['label'])\n        })",
    "            'label': int(s['label']),\n" +
    "            'scd_sentences': list(s['sentences']),   # [SCD] câu gốc (không chèn title) + mã người dùng toàn cục\n" +
    "            'scd_users': list(s['raw_usernames'])\n        })");
  replaceOnce(nb, "'./best_relational_fusion_stanceosaurus.pt'", "'./best_scd_stanceosaurus.pt'");
  replaceOnce(nb, "'stanceosaurus_p2_relational_fusion_results.csv'", "'stanceosaurus_scd_results.csv'");
  nb.cells.push(codeCell(H('scd_adapter_stance.py')));
  nb.cells.push(codeCell(H('scd_cell.py')));
  nb.cells[0].source = toSrc(MD('Stanceosaurus') + src(nb.cells[0]));
  save('scd-stance.ipynb', nb);
}
