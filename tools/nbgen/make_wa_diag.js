// Sinh 2 notebook (ZS-CSD):
//   lrkf-v1-wa-zscsd.ipynb     : LRKF v1 + đường cong dev/test mọi epoch + SWA + WiSE-FT (Hướng B)
//   stsp2-v1-diag-zscsd.ipynb  : STSP S3 trên nền v1 (= stsp2-v1-zscsd) + đường cong + cell kiểm tra cho Hướng A
// Chạy: node tools/nbgen/make_wa_diag.js   (từ thư mục gốc repo)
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

function prependMd(nb, md) {
  const c0 = nb.cells[0];
  if (c0.cell_type !== 'markdown') throw new Error('cell 0 không phải markdown');
  c0.source = toSrc(md + src(c0));
}

// ---------------- 1. LRKF v1 + WA (Hướng B) ----------------
{
  const nb = load('relational-knowledge-fusion-with-zscsd.ipynb');
  replaceOnce(nb, '"model_type": "Relational_Knowledge_Fusion",', '"model_type": "LRKFv1_WA",');
  replaceOnce(nb, 'class Trainer:\n', H('wa_helpers.py') + '\nclass Trainer:\n');
  // thay vòng train của run()
  const ci = nb.cells.findIndex(c => src(c).includes('    def run(self):'));
  const s = src(nb.cells[ci]);
  const a = s.indexOf('        for epoch in range(epochs):\n');
  const endMark = '        print("\\n Hoàn thành huấn luyện!")';
  const b = s.indexOf(endMark);
  if (a < 0 || b < 0 || b < a) throw new Error('không tìm thấy vòng train trong run()');
  nb.cells[ci].source = toSrc(s.slice(0, a) + H('wa_run_block.py').replace(/\n+$/, '') + s.slice(b + endMark.length));
  nb.cells.push(codeCell(H('wa_summary_cell.py')));
  prependMd(nb,
    '# Hướng B — LRKF v1 + trung bình trọng số (SWA / WiSE-FT), ZS-CSD\n\n' +
    '**Vấn đề:** trên ZS-CSD, test F1 cao nhất ở epoch 1 rồi giảm dần (STSP noaux: 44.75 ở epoch 1 → 41.42 ở epoch 10, trong khi dev tăng). ' +
    'Mô hình càng train càng khớp target của train, kém dần với target mới. LRKF v1 cả 2 lần đều được dev chọn epoch 1.\n\n' +
    '**Notebook này (mô hình, config, seed giữ nguyên LRKF v1):**\n' +
    '1. **Đường cong:** chạy cố định `MAX_RUN_EPOCHS = 10` epoch, in dev và test F1 mỗi epoch (test chỉ để phân tích). ' +
    'Các lần đánh giá thêm được bọc lưu/khôi phục trạng thái ngẫu nhiên nên quỹ đạo train giống hệt bản gốc; ' +
    'early stopping gốc (patience 5) được mô phỏng lại → dòng "Gốc" phải ra ~45.\n' +
    '2. **SWA:** trung bình đều trọng số cuối các epoch 1..e; e chọn trên dev.\n' +
    '3. **WiSE-FT** (Wortsman et al., CVPR 2022): backbone = (1−a)·θ_trước-fine-tune + a·θ_epoch-cuối; a chọn trên dev.\n\n' +
    '**Kết quả cần lấy:** cell cuối — BẢNG 1 (đường cong), BẢNG 2 (WiSE-FT), BẢNG 3 (kết quả chọn trên dev) và 2 bảng Table 2 phía dưới.\n\n' +
    '**Thời gian:** khoảng 10 epoch train + mỗi epoch thêm 1 lần test và 1 lần dev/test cho SWA. Nếu sợ quá giới hạn Kaggle, giảm `MAX_RUN_EPOCHS`.\n\n---\n\n');
  save('lrkf-v1-wa-zscsd.ipynb', nb);
}

// ---------------- 2. STSP S3 nền v1 + đường cong + kiểm tra hướng A ----------------
{
  const nb = load('stsp2-v1-zscsd.ipynb');
  replaceOnce(nb, '"model_type": "STSP_v2_S3_v1base",', '"model_type": "STSP_v1_diag",');
  replaceOnce(nb, 'class Trainer:\n', H('wa_helpers.py').replace(/MAX_RUN_EPOCHS.*\n/, '') + H('diag_helpers.py') + '\nclass Trainer:\n');
  // ghi lại dữ liệu cho cell kiểm tra
  replaceOnce(nb, '        zs, qs = [z0], [z0.exp()]\n',
    '        zs, qs = [z0], [z0.exp()]\n        last = None   # [DIAG]\n');
  replaceOnce(nb, '                self._log(alpha.detach(), dist.tolist(), spk.tolist(), pi.detach())\n',
    '                self._log(alpha.detach(), dist.tolist(), spk.tolist(), pi.detach())\n' +
    '                last = (alpha.detach().cpu().numpy(), pi.detach().cpu().numpy(), spk.tolist())   # [DIAG]\n');
  replaceOnce(nb, '        return torch.stack(zs)                                                     # (n, C)\n',
    '        if not self.training and getattr(self, \'capture\', None) is not None:   # [DIAG] chỉ để phân tích\n' +
    '            self.capture.append({\'p\': local.softmax(-1).detach().cpu().numpy(),\n' +
    '                                 \'tl\': list(turn_labels[:n]) if turn_labels is not None else [-100] * n,\n' +
    '                                 \'last\': last})\n' +
    '        return torch.stack(zs)                                                     # (n, C)\n');
  // đường cong: test ở mọi epoch
  replaceOnce(nb,
    "                self.model.stsp.report(list(trues), ['Favor', 'Against', 'Neutral'])\n",
    "                self.model.stsp.report(list(trues), ['Favor', 'Against', 'Neutral'])\n" +
    "                print(curve_line(self.model.stsp, epoch + 1, dev_macro_f1, test_macro_f1, trues))   # [DIAG]\n");
  replaceOnce(nb,
    '            else:\n                self.patience_counter += 1\n',
    '            else:\n' +
    '                with keep_rng():   # [DIAG] test THÊM chỉ để vẽ đường cong, không đổi quỹ đạo train\n' +
    "                    t_f1, _, t_trues, _, _ = self.evaluate_iter(mode='test')\n" +
    '                print(curve_line(self.model.stsp, epoch + 1, dev_macro_f1, t_f1, t_trues))\n' +
    '                self.patience_counter += 1\n');
  nb.cells.push(codeCell(H('diag_cell_zscsd.py')));
  const c0 = nb.cells[0];
  const s0 = src(c0);
  const cut = s0.indexOf('---\n\n');
  if (cut < 0) throw new Error('không thấy --- trong cell 0');
  c0.source = toSrc(
    '# Kiểm tra cho Hướng A — STSP S3 nền v1 + phân tích quan hệ / độ tự tin (ZS-CSD)\n\n' +
    '**Train y hệt `stsp2-v1-zscsd`** (mô hình, config, seed). Hai bổ sung, không đổi kết quả train:\n' +
    '1. **Đường cong:** mỗi epoch in thêm dòng `[Đường cong]` gồm dev F1, test F1, test ℓ_n (test chỉ để phân tích; bọc lưu/khôi phục RNG).\n' +
    '2. **Cell cuối — kiểm tra hướng A** ("học quan hệ thay vì học lập trường tuyệt đối") trên checkpoint tốt nhất:\n' +
    '   - **(a)** quan hệ π giữa lượt cuối và từng lượt trước đúng bao nhiêu (so với luật người nói);\n' +
    '   - **(b)** mô hình tự tin hơn thì đúng hơn không;\n' +
    '   - **(c)** mô phỏng hướng A không train lại: chiều lượt cuối = chiều của lượt neo tự tin nhất × quan hệ π.\n\n' +
    'Nhãn test chỉ dùng để **đo**, không dùng để dự đoán.\n\n' +
    '**Kết quả cần lấy:** các dòng `[Đường cong]`, bảng Table 2 + khối `[STSP v2] PHÂN TÍCH` cuối cùng, và toàn bộ output cell cuối (a), (b), (c).\n\n---\n\n' +
    s0.slice(cut + 5));
  save('stsp2-v1-diag-zscsd.ipynb', nb);
}
