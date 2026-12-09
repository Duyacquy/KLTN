// Sinh 2 notebook (ZS-CSD), nền = LRKF v1 nguyên bản (relational-knowledge-fusion-with-zscsd.ipynb):
//   cod-zscsd.ipynb      : LRKF v1 (train y hệt) + cell COD (Phe + Hướng, suy luận cấp cây hội thoại)
//   cod-nli-zscsd.ipynb  : như trên + cell NLI (bằng chứng chiều zero-shot từ mô hình NLI đa ngôn ngữ) trước COD
// Chạy: node tools/nbgen/make_cod.js   (từ thư mục gốc repo)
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

const MOTIV =
  '**Quan sát dẫn tới phương pháp (đo trên dữ liệu, xem HANDOFF):**\n' +
  '- ZS-CSD dev/test: **mỗi target là đúng 1 cây hội thoại** (1 bài gốc, ~57 nút); mỗi nút là một mẫu. Mã người nói thống nhất trên cả cây (~29 người/cây).\n' +
  '- **Một người giữ cùng lập trường trên cả cây ở 98–99%** trường hợp (dev/test). Trả lời người khác → khác phe ~75%.\n' +
  '- Chiều Favor/Against của mô hình trên target mới ≈ tung đồng xu (~48–50%), nhưng **phe suy từ việc ai trả lời ai (không đọc nội dung) + chỉ 1 bit hướng cho mỗi cây** đã đúng 75.3% chiều trên test.\n' +
  '- ⇒ Phần cần hiểu target (khó nhất trong zero-shot) chỉ còn **1 bit mỗi cây**, được ước lượng bằng cách gộp bằng chứng của ~37 nút có lập trường trong cây, ' +
  'có dấu theo phe. Phần còn lại là cấu trúc xã hội, không phụ thuộc target.\n\n' +
  '**COD (Camp–Orientation Decoding)** chạy lúc dự đoán trên checkpoint LRKF v1 (không train lại): Neutral theo LRKF v1; chiều = sign(d_v + κ·t_u) ' +
  'với t_u là chiều của người viết, suy ra từ (user) gộp bài của cùng người, (camp) phe phổ + 1 bit hướng/cây, hoặc (ising) trường trung bình kết hợp cả hai. ' +
  'Mọi siêu tham số chọn trên dev, có cả lựa chọn "base" = LRKF v1.\n\n' +
  '**Lưu ý thiết lập:** COD dùng thêm các nhánh khác của **cùng cây hội thoại** (chỉ đầu vào, không dùng nhãn) — suy luận cấp cây (thread-level), ' +
  'giống hướng collective stance classification (Murakami & Raymond 2010; Walker et al. 2012; Sridhar et al. 2015). Cần nêu rõ khi so với baseline chỉ dùng 1 đường đi.\n\n';

const OUT = '**Kết quả cần lấy:** toàn bộ output cell COD (cuối notebook): bảng cấu hình, dòng `KẾT QUẢ COD`, bảng Table 2 và phần `CHẨN ĐOÁN TRÊN TEST`. ';

function build(out, modelType, withNli) {
  const nb = load('relational-knowledge-fusion-with-zscsd.ipynb');
  replaceOnce(nb, '"model_type": "Relational_Knowledge_Fusion",', `"model_type": "${modelType}",`);
  if (withNli) nb.cells.push(codeCell(H('nli_cell.py')));
  nb.cells.push(codeCell(H('cod_cell.py')));
  const c0 = nb.cells[0];
  c0.source = toSrc(
    (withNli
      ? '# LRKF v1 + NLI + COD — Phe + Hướng với bằng chứng chiều từ NLI (ZS-CSD)\n\n' +
        '**Chỉ khác `cod-zscsd` ở một điểm:** thêm cell NLI (trước COD) tính bằng chứng chiều e_v cho mỗi nút bằng mô hình NLI đa ngôn ngữ ' +
        '(mDeBERTa-v3 XNLI, zero-shot, không fine-tune): giả thuyết "我支持{target}。" / "我反对{target}。". e_v được cộng vào bằng chứng với trọng số μ (chọn trên dev, có μ = 0). ' +
        'Lý do: bit hướng của cây cần một nguồn hiểu target **độc lập** với LRKF.\n\n' +
        OUT + 'Thêm: các dòng `[NLI]` (độ đúng chiều của NLI một mình).\n\n'
      : '# LRKF v1 + COD — Phe + Hướng, suy luận cấp cây hội thoại (ZS-CSD)\n\n' +
        '**Train y hệt LRKF v1** (`relational-knowledge-fusion-with-zscsd`, seed 1234). Sau khi train, cell COD chạy trên checkpoint tốt nhất.\n\n' +
        OUT + '\n\n') +
    MOTIV + '---\n\n' + src(c0));
  save(out, nb);
}

build('cod-zscsd.ipynb', 'LRKFv1_COD', false);
build('cod-nli-zscsd.ipynb', 'LRKFv1_COD_NLI', true);
