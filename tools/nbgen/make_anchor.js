// Sinh 2 notebook (ZS-CSD), đều từ stsp2-v1-diag-zscsd.ipynb (chạy make_wa_diag.js trước):
//   stsp2-v1-anchor-zscsd.ipynb : train y hệt diag + cell giải mã "neo + quan hệ" lúc dự đoán (chọn trên dev)
//   stsp2-v1-relsup-zscsd.ipynb : như anchor + loss GIÁM SÁT QUAN HỆ cùng phía/ngược phía cho π (γ = 0.5)
// Chạy: node tools/nbgen/make_anchor.js   (từ thư mục gốc repo)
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

function setMd(nb, md) {
  const c0 = nb.cells[0];
  const s0 = src(c0);
  const cut = s0.indexOf('---\n\n');
  if (c0.cell_type !== 'markdown' || cut < 0) throw new Error('cell 0 không đúng dạng');
  c0.source = toSrc(md + s0.slice(cut + 5));
}

const DEC_MD =
  '**Giải mã "neo + quan hệ" (cell giữa, HỢP LỆ, báo cáo được).** Chẩn đoán lần trước cho thấy chiều Favor/Against của chính lượt cuối ' +
  'chỉ đúng 48.4% (ngang tung đồng xu), trong khi lấy chiều của **lượt trước tự tin nhất (neo)** × quan hệ π đúng 53.2% ' +
  '(60.9% ở 10% neo tự tin nhất). Cell giải mã: Neutral hay không theo ℓ_n; nếu ℓ_n có lập trường và neo đủ tự tin (|p_F − p_A| ≥ τ) ' +
  'thì chiều = chiều neo × quan hệ (π hoặc luật người nói). τ và nguồn quan hệ **chọn trên dev**; test chạy 1 lần. ' +
  'ℓ_n, S3 và giải mã đều trên **cùng checkpoint** nên so sánh theo cặp.\n\n';
const OUT_MD =
  '**Kết quả cần lấy:** (1) bảng `[A-DEC] CHỌN CẤU HÌNH TRÊN DEV` + dòng `KẾT QUẢ NEO + QUAN HỆ` + 2 dòng so sánh; ' +
  '(2) output cell cuối (a), (b), (c); (3) các dòng `[Đường cong]` và khối `[STSP v2] PHÂN TÍCH` cuối.\n\n---\n\n';

function addDecode(nb) {
  // chèn cell giải mã TRƯỚC cell chẩn đoán (cell cuối)
  nb.cells.splice(nb.cells.length - 1, 0, codeCell(H('anchor_decode_cell.py')));
}

// ---------------- 1. anchor ----------------
{
  const nb = load('stsp2-v1-diag-zscsd.ipynb');
  replaceOnce(nb, '"model_type": "STSP_v1_diag",', '"model_type": "STSP_v1_anchor",');
  addDecode(nb);
  setMd(nb,
    '# Neo + quan hệ — giải mã lúc dự đoán (ZS-CSD)\n\n' +
    '**Train y hệt `stsp2-v1-zscsd` / `stsp2-v1-diag-zscsd`** (STSP S3 nền LRKF v1, seed 1234).\n\n' + DEC_MD + OUT_MD);
  save('stsp2-v1-anchor-zscsd.ipynb', nb);
}

// ---------------- 2. relsup ----------------
{
  const nb = load('stsp2-v1-diag-zscsd.ipynb');
  replaceOnce(nb, '"model_type": "STSP_v1_diag",', '"model_type": "STSP_v1_relsup",');
  replaceOnce(nb, '"stsp_aux_weight": 0.5,',
    '"rel_weight": 0.5,            # [RELSUP] γ: trọng số loss giám sát quan hệ cùng phía/ngược phía\n    "stsp_aux_weight": 0.5,');
  // STSP: nhận nhãn mọi lượt, cộng dồn CE quan hệ trên các cặp (k, i) đều Favor/Against
  replaceOnce(nb,
    '    def forward(self, local, H, speakers, turn_labels=None):\n        local, H = local.float(), H.float()\n',
    '    def forward(self, local, H, speakers, turn_labels=None, rel_labels=None):\n        local, H = local.float(), H.float()\n' +
    '        self.rel_ce, self.rel_n = None, 0   # [RELSUP]\n');
  replaceOnce(nb,
    '            pi = (self.role(hk) + self.role_prior[spk]).softmax(-1)                                         # [S1] (i, 3)\n',
    '            rl = self.role(hk) + self.role_prior[spk]                                                       # [RELSUP] logit quan hệ (i, 3)\n' +
    '            pi = rl.softmax(-1)                                                                             # [S1] (i, 3)\n' +
    '            if rel_labels is not None and rel_labels[i] in (0, 1):   # [RELSUP] giám sát: cùng nhãn -> cùng phía (0), khác -> ngược phía (1)\n' +
    '                ks = [k for k in range(i) if rel_labels[k] in (0, 1)]\n' +
    '                if ks:\n' +
    '                    tgt = torch.tensor([0 if rel_labels[k] == rel_labels[i] else 1 for k in ks], device=H.device)\n' +
    "                    ce = F.cross_entropy(rl[ks], tgt, reduction='sum')\n" +
    '                    self.rel_ce = ce if self.rel_ce is None else self.rel_ce + ce\n' +
    '                    self.rel_n += len(ks)\n');
  // model: truyền nhãn mọi lượt khi train, cộng loss quan hệ
  replaceOnce(nb, '        logits_list, aux_z, aux_y = [], [], []\n',
    '        logits_list, aux_z, aux_y = [], [], []\n        rel_sum, rel_cnt = [], 0   # [RELSUP]\n');
  replaceOnce(nb,
    "            z = self.stsp(local, H, kwargs['speakers'][d_id], kwargs['turn_labels'][d_id])                   # [STSP v2] (n, C)\n",
    '            rel = None\n' +
    '            if self.training and label is not None:   # [RELSUP] nhãn mọi lượt (lượt cuối = nhãn của mẫu), chỉ khi train\n' +
    "                rel = [int(v) for v in kwargs['turn_labels'][d_id][:n - 1]] + [int(label[d_id])]\n" +
    "            z = self.stsp(local, H, kwargs['speakers'][d_id], kwargs['turn_labels'][d_id], rel_labels=rel)   # [STSP v2] (n, C)\n" +
    '            if rel is not None and self.stsp.rel_n:\n' +
    '                rel_sum.append(self.stsp.rel_ce); rel_cnt += self.stsp.rel_n\n');
  replaceOnce(nb,
    '                loss = loss + self.config.stsp_aux_weight * self.criterion(torch.cat(aux_z), torch.cat(aux_y))\n',
    '                loss = loss + self.config.stsp_aux_weight * self.criterion(torch.cat(aux_z), torch.cat(aux_y))\n' +
    '            if rel_cnt:   # [RELSUP]\n' +
    '                loss = loss + self.config.rel_weight * torch.stack(rel_sum).sum() / rel_cnt\n');
  addDecode(nb);
  setMd(nb,
    '# Giám sát quan hệ + neo — STSP nền v1 (ZS-CSD)\n\n' +
    '**Chỉ khác `stsp2-v1-anchor-zscsd` ở một điểm:** thêm loss **giám sát trực tiếp quan hệ π** (γ = `rel_weight` = 0.5). ' +
    'Với mỗi cặp lượt (k, i) mà cả hai có nhãn Favor/Against (ZS-CSD có nhãn mọi lượt; lượt cuối dùng nhãn của mẫu), ' +
    'π_ik được dạy: cùng nhãn → "cùng phía", khác nhãn → "ngược phía".\n\n' +
    '**Lý do:** chẩn đoán lần trước cho thấy π chỉ học được danh tính người nói (người ở lượt ngay trước: π đúng 72.6% ≈ tỉ lệ đa số 73.1%; ' +
    'người khác: 63.4% ≈ 62.8%), vì π chỉ học gián tiếp qua lan truyền. Khi biết đúng neo, π giới hạn kết quả ở 66.9% → quan hệ là trần thứ hai.\n\n' +
    '**Đọc:** bảng (a) — π có vượt tỉ lệ đa số / luật người nói không (nhất là nhóm "người ở lượt ngay trước" và "người khác"); ' +
    'cột "Neo thật×π" ở (c) có lên không; và kết quả giải mã so với notebook anchor.\n\n' + DEC_MD + OUT_MD);
  save('stsp2-v1-relsup-zscsd.ipynb', nb);
}
