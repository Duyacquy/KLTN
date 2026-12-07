# ==============================================================================
# [WA] TỔNG HỢP — đường cong dev/test, SWA, WiSE-FT.
# Mọi lựa chọn (epoch / số epoch lấy trung bình / hệ số a) đều làm trên DEV -> các dòng "chọn trên dev" báo cáo được.
# Cột test trong bảng đường cong chỉ để phân tích.
# ==============================================================================
WISE_GRID = [0.3, 0.5, 0.7, 0.8, 0.9, 1.0]
LN = ['Favor', 'Against', 'Neutral']
tr, rows, y = trainer, trainer.wa_rows, trainer.trues

# WiSE-FT (Wortsman et al. 2022): backbone = (1-a)·θ0 + a·θ_cuối ; các lớp phía trên lấy từ epoch cuối
wise = []
for a in WISE_GRID:
    sd = dict(tr.final_sd)
    for k, v in tr.bert_init.items():
        if v.is_floating_point():
            sd['bert.' + k] = ((1 - a) * v.float() + a * tr.final_sd['bert.' + k].float()).to(v.dtype)
    tr.model.load_state_dict(sd)
    d, _, _, _, _ = tr.evaluate_iter(mode='dev')
    t, _, _, p, _ = tr.evaluate_iter(mode='test')
    tr.wa_preds[('wise', a)] = np.asarray(p)
    wise.append(dict(a=a, dev=100 * d, test=100 * t))
tr.model.load_state_dict(tr.final_sd)

print('\n' + '=' * 104)
print('BẢNG 1 — ĐƯỜNG CONG THEO EPOCH (test chỉ để phân tích)')
print(f"{'Epoch':>5} | {'Dev F1':>7} | {'Test F1':>7} || {'SWA Dev':>7} | {'SWA Test':>8}")
for r in rows:
    print(f"{r['epoch']:>5} | {r['dev']:7.2f} | {r['test']:7.2f} || {r['swa_dev']:7.2f} | {r['swa_test']:8.2f}")
print('\nBẢNG 2 — WiSE-FT (a = 1.0 là trọng số epoch cuối)')
print(f"{'a':>5} | {'Dev F1':>7} | {'Test F1':>7}")
for w in wise:
    print(f"{w['a']:>5} | {w['dev']:7.2f} | {w['test']:7.2f}")

# Mô phỏng early stopping gốc (patience như config)
best, pat, e_orig, stopped = -1.0, 0, None, False
for r in rows:
    if r['dev'] > best:
        best, pat, e_orig = r['dev'], 0, r['epoch']
    else:
        pat += 1
        if pat >= config.early_stop_patience:
            stopped = True
            break
e_dev = max(rows, key=lambda r: r['dev'])['epoch']
e_swa = max(rows, key=lambda r: r['swa_dev'])['epoch']
a_wise = max(wise, key=lambda w: w['dev'])['a']

picks = [
    (f"Gốc (early stop, epoch {e_orig}{'' if stopped else ', CHƯA dừng trong ' + str(len(rows)) + ' epoch'})", ('epoch', e_orig)),
    (f'Dev-best trong {len(rows)} epoch (epoch {e_dev})', ('epoch', e_dev)),
    (f'SWA epoch 1..{e_swa} (chọn trên dev)', ('swa', e_swa)),
    (f'WiSE-FT a = {a_wise} (chọn trên dev)', ('wise', a_wise)),
]
print('\n' + '=' * 104)
print('BẢNG 3 — KẾT QUẢ CHỌN TRÊN DEV (báo cáo được)')
print(f"{'Cách chọn':<52} | " + ' | '.join(f'{c:>7}' for c in LN) + f" | {'Macro':>6} | {'Acc':>6}")
print('-' * 104)
for name, key in picks:
    p = tr.wa_preds[key]
    f = f1_score(y, p, labels=[0, 1, 2], average=None, zero_division=0) * 100
    print(f'{name:<52} | ' + ' | '.join(f'{v:7.2f}' for v in f) + f' | {f.mean():6.2f} | {100 * (p == y).mean():6.2f}')
print('-' * 104)
ceil = max(tr.wa_preds.items(), key=lambda kv: f1_score(y, kv[1], average='macro', zero_division=0))
print(f"(Chỉ tham khảo, KHÔNG báo cáo) test cao nhất trong mọi cấu hình: {ceil[0]} -> "
      f"{100 * f1_score(y, ceil[1], average='macro', zero_division=0):.2f}")
print('=' * 104)

tr.print_paper_comparison_table(y, tr.wa_preds[('swa', e_swa)], tr.types, epoch_info=f'SWA 1..{e_swa}')
tr.print_paper_comparison_table(y, tr.wa_preds[('wise', a_wise)], tr.types, epoch_info=f'WiSE-FT a={a_wise}')