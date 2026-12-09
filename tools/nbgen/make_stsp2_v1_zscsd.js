// Sinh stsp2-v1-zscsd.ipynb: STSP v2 S3 (ZS-CSD) đặt trên NỀN LRKF v1 thay vì LRKF v2 (RKF-C).
// Đảo đúng 3 thay đổi của thí nghiệm C (xem diff relational-knowledge-fusion-with-zscsd vs rkf-zscsd-C-paperlayers):
//   1. CRL: bỏ σ ngoài cùng của lớp GCN thứ 2
//   2. LRL: RGCN 1 lớp (RGCNLayer) thay vì RGCN2
//   3. Multi-hop: điểm c = σ(proj_k(H ⊙ anchor)) (có Linear học được) như v1, thay cho công thức (6)-(7)
// Mọi thứ khác (STSP S3, config, seed 1234) giữ nguyên.
// Chạy: node tools/nbgen/make_stsp2_v1_zscsd.js   (từ thư mục gốc repo)
const fs = require('fs');
const path = require('path');
const { NB } = require('./paths');   // vị trí notebook trong notebooks/<nhóm>/
const ROOT = path.resolve(__dirname, '..', '..');

const toSrc = t => { const L = t.split('\n'); return L.map((l, i) => i < L.length - 1 ? l + '\n' : l); };
const src = c => Array.isArray(c.source) ? c.source.join('') : c.source;

function replaceOnce(nb, a, b) {
  let hits = 0;
  for (const c of nb.cells) {
    const s = src(c);
    const n = s.split(a).length - 1;
    if (n) { hits += n; c.source = toSrc(s.split(a).join(b)); }
  }
  if (hits !== 1) throw new Error(`"${a.slice(0, 70)}" khớp ${hits} lần (cần đúng 1)`);
}

const nb = JSON.parse(fs.readFileSync(NB('stsp2-s3-zscsd.ipynb'), 'utf8'));

replaceOnce(nb, '"model_type": "STSP_v2_S3",', '"model_type": "STSP_v2_S3_v1base",');

// 1. CRL: bỏ σ ngoài cùng
replaceOnce(nb,
  '        h = self.act(adj_norm @ self.w1(h))   # [C] σ ngoài cùng như công thức (3)\n',
  '        h = adj_norm @ self.w1(h)   # [V1] không có σ ngoài cùng (như LRKF v1)\n');

// 2. LRL: RGCN 1 lớp
replaceOnce(nb,
  '        self.lrl = RGCN2(dim, num_relations=config.num_relations_logical)   # [C]\n',
  '        self.lrl = RGCNLayer(dim, num_relations=config.num_relations_logical)   # [V1] RGCN 1 lớp như LRKF v1\n');

// 3. Multi-hop kiểu v1
replaceOnce(nb,
  '        self.lam = lam\n        self.norm = nn.LayerNorm(dim)\n\n    def forward(self, Hl, Hs, Hr, anchor_idx):',
  '        self.lam = lam\n        self.norm = nn.LayerNorm(dim)\n' +
  '        self.proj = nn.ModuleList([nn.Linear(dim, 1) for _ in range(3)])   # [V1]\n\n' +
  '    def forward(self, Hl, Hs, Hr, anchor_idx):');
replaceOnce(nb,
  '                # [C] công thức (6)-(7): c = H·h_xn ; H <- λ·LN(σ(c ⊙ H)) + H\n' +
  '                c = (Hk * anchor).sum(-1, keepdim=True)\n' +
  '                update = self.norm(torch.sigmoid(c * Hk))\n',
  '                # [V1] c = σ(proj_k(H ⊙ h_xn)) ; H <- λ·LN(c ⊙ H) + H   (như LRKF v1)\n' +
  '                scores = self.proj[k](Hk * anchor).squeeze(-1)\n' +
  '                c = torch.sigmoid(scores).unsqueeze(-1)\n' +
  '                update = self.norm(c * Hk)\n');

const c0 = nb.cells[0];
if (c0.cell_type !== 'markdown') throw new Error('cell 0 không phải markdown');
c0.source = toSrc(
  '# STSP v2 S3 trên nền LRKF v1 (ZS-CSD)\n\n' +
  '**Chỉ khác `stsp2-s3-zscsd` ở phần nền:** dùng lại 3 lớp của LRKF v1 thay vì LRKF v2 (RKF-C):\n' +
  '- CRL: lớp GCN thứ 2 không có σ ngoài cùng;\n' +
  '- LRL: RGCN 1 lớp (v2: 2 lớp);\n' +
  '- Multi-hop: c = σ(Linear(H ⊙ h_xn)) như v1 (v2: công thức (6)–(7) của paper).\n\n' +
  '**Lý do:** trên ZS-CSD, LRKF v1 đạt 45.15 / 45.61 (2 lần chạy) còn LRKF v2 chỉ 42.92; STSP (đặt trên v2) có ℓ_n 42–44, ' +
  'tức ngang nền của nó. Phần thua LRKF trên ZS là do nền v2, không do STSP.\n\n' +
  '**Đọc kết quả:** bảng in ở lần "TÌM THẤY BEST MODEL MỚI" **cuối cùng** + khối `[STSP v2] PHÂN TÍCH` ' +
  '(dòng `Macro-F1 chỉ dùng ℓ_n` cho biết nền v1 + STSP có giữ được ~45 không). Mốc: LRKF v1 ≈ 45.4 (TB 2 lần).\n\n---\n\n' +
  src(c0));

const out = NB('stsp2-v1-zscsd.ipynb');
fs.writeFileSync(out, JSON.stringify(nb, null, 1) + '\n');
console.log('wrote', out);
