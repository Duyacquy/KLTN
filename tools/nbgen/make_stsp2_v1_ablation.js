// Ablation 2x2 trên nền LRKF v1 (ZS-CSD) để tìm thứ làm tụt ℓ_n từ ~45.4 (LRKF v1) xuống 41.31 (stsp2-v1-zscsd).
//                      | không loss phụ (β=0)        | loss phụ lượt trung gian (β=0.5)
//   không lan truyền   | LRKF v1 ≈ 45.4 (đã có)      | B: stsp2-v1-auxonly-zscsd
//   có lan truyền STSP | A: stsp2-v1-noaux-zscsd     | stsp2-v1-zscsd = 41.31 / 41.90 (đã có)
// Chạy: node tools/nbgen/make_stsp2_v1_ablation.js   (từ thư mục gốc repo; cần stsp2-v1-zscsd.ipynb)
const fs = require('fs');
const path = require('path');
const { NB } = require('./paths');   // vị trí notebook trong notebooks/<nhóm>/
const ROOT = path.resolve(__dirname, '..', '..');

const toSrc = t => { const L = t.split('\n'); return L.map((l, i) => i < L.length - 1 ? l + '\n' : l); };
const src = c => Array.isArray(c.source) ? c.source.join('') : c.source;
const load = () => JSON.parse(fs.readFileSync(NB('stsp2-v1-zscsd.ipynb'), 'utf8'));
const save = (f, nb) => { fs.writeFileSync(NB(f), JSON.stringify(nb, null, 1) + '\n'); console.log('wrote', f); };

function replaceOnce(nb, a, b) {
  let hits = 0;
  for (const c of nb.cells) {
    const s = src(c);
    const n = s.split(a).length - 1;
    if (n) { hits += n; c.source = toSrc(s.split(a).join(b)); }
  }
  if (hits !== 1) throw new Error(`"${a.slice(0, 70)}" khớp ${hits} lần (cần đúng 1)`);
}

function replaceMd(nb, md) {
  const c0 = nb.cells[0];
  if (c0.cell_type !== 'markdown') throw new Error('cell 0 không phải markdown');
  const s = src(c0);
  const cut = s.indexOf('---\n\n');                 // bỏ phần mô tả của stsp2-v1-zscsd, giữ phần sau
  if (cut < 0) throw new Error('không thấy dấu --- trong cell 0');
  c0.source = toSrc(md + s.slice(cut + 5));
}

const TABLE =
  '| | không loss phụ (β=0) | loss phụ lượt trung gian (β=0.5) |\n' +
  '|---|---|---|\n' +
  '| **không lan truyền** | LRKF v1 ≈ 45.4 | **B** (`stsp2-v1-auxonly`) |\n' +
  '| **có lan truyền STSP** | **A** (`stsp2-v1-noaux`) | stsp2-v1: ℓ_n 41.31 / cuối 41.90 |\n\n';

// ---------------- A: STSP, β = 0 ----------------
{
  const nb = load();
  replaceOnce(nb, '"model_type": "STSP_v2_S3_v1base",', '"model_type": "STSP_v1base_noaux",');
  replaceOnce(nb, '"stsp_aux_weight": 0.5,', '"stsp_aux_weight": 0.0,   # [A] 0.5 -> 0');
  replaceMd(nb,
    '# Ablation A — STSP trên nền v1, KHÔNG loss phụ (β = 0) (ZS-CSD)\n\n' +
    '**Chỉ khác `stsp2-v1-zscsd` ở một điểm:** `stsp_aux_weight` 0.5 → 0. Lan truyền STSP vẫn giữ nguyên; ' +
    'loss chỉ tính trên lượt cuối.\n\n' +
    '`stsp2-v1-zscsd` có ℓ_n 41.31, thấp hơn LRKF v1 (≈ 45.4) khoảng 4 điểm, gấp đôi mức nhiễu giữa các lần chạy. ' +
    'Có 2 nghi phạm, nên A và B mỗi bản bỏ đi một:\n\n' + TABLE +
    '**Đọc:** dòng `Macro-F1 chỉ dùng ℓ_n` và `có lan truyền` trong khối `[STSP v2] PHÂN TÍCH`, cùng bảng in ở lần ' +
    '"TÌM THẤY BEST MODEL MỚI" cuối cùng. Nếu ℓ_n quay về ~45, loss phụ là thủ phạm.\n\n---\n\n');
  save('stsp2-v1-noaux-zscsd.ipynb', nb);
}

// ---------------- B: không lan truyền (pol_scale cố định 0), β = 0.5 ----------------
{
  const nb = load();
  replaceOnce(nb, '"model_type": "STSP_v2_S3_v1base",', '"model_type": "LRKFv1_auxonly",');
  replaceOnce(nb,
    '        self.pol_scale = nn.Parameter(torch.tensor(float(init_scale)))   # [S3] độ mạnh của lan truyền cực, học được\n',
    '        # [B] TẮT lan truyền: pol_scale cố định = 0 -> m = 0 -> z_i = log_softmax(ℓ_i) đúng bằng ℓ_i.\n' +
    '        #     Loss phụ vẫn tính trên mọi lượt trung gian (β = 0.5), nhưng giờ là trên ℓ_k.\n' +
    '        self.pol_scale = nn.Parameter(torch.tensor(0.0), requires_grad=False)\n');
  replaceMd(nb,
    '# Ablation B — LRKF v1 + loss phụ lượt trung gian, KHÔNG lan truyền (ZS-CSD)\n\n' +
    '**Chỉ khác `stsp2-v1-zscsd` ở một điểm:** tắt lan truyền (`pol_scale` cố định = 0, không học), nên đầu ra mọi lượt ' +
    'đúng bằng ℓ_i. Loss phụ β = 0.5 trên các lượt trung gian vẫn giữ. Tức là LRKF v1 + loss phụ.\n\n' +
    '`stsp2-v1-zscsd` có ℓ_n 41.31, thấp hơn LRKF v1 (≈ 45.4) khoảng 4 điểm, gấp đôi mức nhiễu giữa các lần chạy. ' +
    'Có 2 nghi phạm, nên A và B mỗi bản bỏ đi một:\n\n' + TABLE +
    '**Đọc:** dòng `Macro-F1 chỉ dùng ℓ_n` (ở bản này `có lan truyền` phải bằng đúng ℓ_n, lan truyền đổi 0 mẫu) và bảng in ở lần ' +
    '"TÌM THẤY BEST MODEL MỚI" cuối cùng. Nếu tụt về ~41, loss phụ là thủ phạm. Các dòng trọng số α / quan hệ π ở bản này ' +
    'là của module chưa học, bỏ qua.\n\n---\n\n');
  save('stsp2-v1-auxonly-zscsd.ipynb', nb);
}
