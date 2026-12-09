// Sinh 2 notebook:
//   stsp2-crf-zscsd.ipynb : S3 (ZS-CSD) + cell CRF suy luận chung lúc dự đoán (không train lại)
//   stsp2-s2-stance.ipynb : S3 (Stanceosaurus), chỉ đổi β (stsp_aux_weight) 0.5 -> 0.2
// Chạy: node tools/nbgen/make_stsp2_crf_s2.js   (từ thư mục gốc repo)
const fs = require('fs');
const path = require('path');
const { NB } = require('./paths');   // vị trí notebook trong notebooks/<nhóm>/
const ROOT = path.resolve(__dirname, '..', '..');

const toSrc = t => { const L = t.split('\n'); return L.map((l, i) => i < L.length - 1 ? l + '\n' : l); };
const load = f => JSON.parse(fs.readFileSync(NB(f), 'utf8'));
const save = (f, nb) => { fs.writeFileSync(NB(f), JSON.stringify(nb, null, 1) + '\n'); console.log('wrote', f); };
const newId = () => Math.random().toString(16).slice(2, 10);

function replaceOnce(nb, a, b) {
  let hits = 0;
  for (const c of nb.cells) {
    const s = c.source.join('');
    const n = s.split(a).length - 1;
    if (n) { hits += n; c.source = toSrc(s.split(a).join(b)); }
  }
  if (hits !== 1) throw new Error(`"${a.slice(0, 60)}" khớp ${hits} lần (cần đúng 1)`);
}

function prependMd(nb, md) {
  const c0 = nb.cells[0];
  if (c0.cell_type !== 'markdown') throw new Error('cell 0 không phải markdown');
  c0.source = toSrc(md + c0.source.join(''));
}

// ---------------- 1. ZS-CSD + CRF ----------------
{
  const nb = load('stsp2-s3-zscsd.ipynb');
  replaceOnce(nb, '"model_type": "STSP_v2_S3",', '"model_type": "STSP_v2_CRF",');
  prependMd(nb,
    '# STSP v2 + CRF — suy luận chung trên cả hội thoại (ZS-CSD)\n\n' +
    '**Train y hệt S3.** Sau khi train, cell cuối dùng lại checkpoint tốt nhất (không train lại) và dự đoán lượt cuối bằng ' +
    '**CRF trên cả hội thoại**:\n\n' +
    '- **Unary:** xác suất của mô hình cho **mọi** lượt (logit cục bộ ℓ_i, hiệu chỉnh nhiệt độ T trên dev).\n' +
    '- **Cạnh:** *reply* (lượt i−1 → i, khác người nói) và *self* (lượt gần nhất trước đó của cùng người nói).\n' +
    '- **Pairwise:** ma trận 3×3 (có cả Neutral) đếm trên **train** cho từng loại cạnh, dạng PMI: log P(a,b) − log P(a) − log P(b).\n' +
    '- **Điểm** = Σ unary + λ·Σ pairwise; dự đoán = argmax xác suất biên của lượt cuối (tính chính xác bằng duyệt mọi tổ hợp nhãn).\n' +
    '- **λ chọn trên dev**; nếu không λ nào hơn S3 trên dev thì giữ S3.\n\n' +
    '**Khác S4:** S4 lấy gợi ý từ *một* lượt nguồn gần nhất và tin hẳn vào dự đoán của nó (nguồn sai ~50% → lỗi lan theo). ' +
    'CRF cân bằng chứng của *mọi* lượt cùng lúc: một lượt nguồn bị đoán sai có thể được các lượt khác kéo lại. ' +
    'Đây là dạng *collective stance classification* (Sridhar, Getoor & Walker 2015; Walker et al. 2012) — cần trích dẫn.\n\n' +
    'ℓ_n, S3 và CRF đều chạy trên **cùng một checkpoint** nên so sánh theo cặp, không bị nhiễu giữa các lần train.\n\n' +
    '**Kết quả cần lấy:** dòng `KẾT QUẢ STSP + CRF` và bảng Table 2 ngay dưới (cuối notebook). ' +
    'Bảng in mỗi lần "TÌM THẤY BEST MODEL MỚI" trong lúc train là của S3.\n\n---\n\n');
  const code = fs.readFileSync(path.join(__dirname, 'crf_cell_zscsd.py'), 'utf8').replace(/\n+$/, '');
  nb.cells.push({ cell_type: 'code', execution_count: null, id: newId(), metadata: {}, outputs: [], source: toSrc(code) });
  save('stsp2-crf-zscsd.ipynb', nb);
}

// ---------------- 2. Stanceosaurus S2 (β = 0.2) ----------------
{
  const nb = load('stsp2-s3-stance.ipynb');
  replaceOnce(nb, "'stsp_aux_weight': 0.5,", "'stsp_aux_weight': 0.2,   # [S2] 0.5 -> 0.2");
  replaceOnce(nb, 'best_stsp2_s3_stanceosaurus.pt', 'best_stsp2_s2_stanceosaurus.pt');
  replaceOnce(nb, 'stanceosaurus_stsp2_s3_results.csv', 'stanceosaurus_stsp2_s2_results.csv');
  replaceOnce(nb, "model_name = 'STSP v2 S3 (lan truyền chỉ Favor/Against)'", "model_name = 'STSP v2 S2 (S3 + β=0.2)'");
  prependMd(nb,
    '# STSP v2 — S2: giảm trọng số loss lượt trung gian β 0.5 → 0.2 (Stanceosaurus)\n\n' +
    '**Chỉ khác S3 ở một điểm:** `stsp_aux_weight` (β) 0.5 → 0.2.\n\n' +
    '**Lý do:** trên Stanceosaurus, oracle cho thấy lan truyền chỉ có trần khoảng +0.5 F1, nên muốn vượt RKF-C (63.06) phải sửa phần nền. ' +
    'Qua mọi lần chạy STSP, ℓ_n (chỉ logit cục bộ) chỉ đạt 60.5–61.9, thấp hơn RKF-C 1–2.5 điểm. Nghi phạm: loss phụ trên lượt trung gian ' +
    '(β = 0.5) kéo biểu diễn lệch khỏi nhiệm vụ lượt cuối.\n\n' +
    '**Đọc kết quả:** dòng `Macro-F1 chỉ dùng ℓ_n` trong phân tích [STSP v2] — nếu lên ~63 thì giả thuyết đúng; ' +
    'và dòng `KẾT QUẢ P2` (Macro-F1 cuối cùng).\n\n---\n\n');
  save('stsp2-s2-stance.ipynb', nb);
}
