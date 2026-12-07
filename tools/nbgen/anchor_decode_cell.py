# ==============================================================================
# [A-DEC] GIẢI MÃ "NEO + QUAN HỆ" LÚC DỰ ĐOÁN — HỢP LỆ, báo cáo được. Cùng checkpoint tốt nhất, không train lại.
#   1. Neutral hay có lập trường: theo ℓ_n (argmax ℓ_n = Neutral -> dự đoán Neutral).
#   2. Nếu ℓ_n có lập trường: neo = lượt TRƯỚC có |p_F − p_A| lớn nhất (p = softmax(ℓ) cục bộ).
#      Nếu |p_F − p_A|_neo ≥ τ: chiều lượt cuối = chiều của neo × quan hệ (neo, lượt cuối); ngược lại giữ chiều của ℓ_n.
#   3. Quan hệ: 'pi' = π học được; 'rule' = luật người nói (cùng người -> cùng phía, người ở lượt ngay trước -> ngược phía;
#      nhóm "người khác" dùng π).
#   τ và nguồn quan hệ chọn trên DEV (kể cả lựa chọn "không dùng neo"); test chỉ chạy 1 lần với cấu hình đã chọn.
# ==============================================================================
TAU_GRID = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
LN = ['Favor', 'Against', 'Neutral']


def collect(mode):
    stsp = trainer.model.stsp
    stsp.capture = []
    _, _, yy, out, types = trainer.evaluate_iter(mode=mode)
    cap, stsp.capture = stsp.capture, None
    assert len(cap) == len(yy), (len(cap), len(yy))
    return cap, np.asarray(yy), np.asarray(out), list(types)


def anchor_decode(cap, tau, rel):
    pred = []
    for c in cap:
        P = c['p']
        base = int(P[-1].argmax())
        if tau is None or base == 2 or c['last'] is None:
            pred.append(base)
            continue
        _, pi, spk = c['last']
        n = P.shape[0]
        marg = P[:n - 1, 0] - P[:n - 1, 1]
        k = int(np.argmax(np.abs(marg)))
        if abs(marg[k]) < tau:
            pred.append(base)
            continue
        r = 1 if pi[k, 0] > pi[k, 1] else -1
        if rel == 'rule' and spk[k] in (0, 1):
            r = 1 if spk[k] == 0 else -1
        pred.append(0 if (1 if marg[k] >= 0 else -1) * r > 0 else 1)
    return np.asarray(pred)


def mf(yy, p):
    return 100 * f1_score(yy, p, labels=[0, 1, 2], average='macro', zero_division=0)


trainer.model.load_state_dict(torch.load(os.path.join(trainer.save_dir, 'best_model.pth'), map_location=config.device))
dev_cap, dev_y, dev_s3, _ = collect('dev')
te_cap, te_y, te_s3, te_types = collect('test')
dev_loc = anchor_decode(dev_cap, None, None)
te_loc = anchor_decode(te_cap, None, None)

cands = [('ℓ_n (không lan truyền, không neo)', dev_loc, te_loc),
         ('S3 (đầu ra mô hình)', dev_s3, te_s3)]
for rel in ('pi', 'rule'):
    for tau in TAU_GRID:
        cands.append((f'Neo × {rel:<4}  τ = {tau}', anchor_decode(dev_cap, tau, rel), anchor_decode(te_cap, tau, rel)))

print('\n' + '=' * 104)
print('[A-DEC] CHỌN CẤU HÌNH TRÊN DEV (cột test chỉ để tham khảo)')
print(f"{'Cấu hình':<36} | {'Dev F1':>7} | {'Test F1':>7} | {'Test: đổi so với ℓ_n':>21}")
print('-' * 80)
best = None
for name, pd_, pt in cands:
    fd, ft = mf(dev_y, pd_), mf(te_y, pt)
    print(f'{name:<36} | {fd:7.2f} | {ft:7.2f} | {int((pt != te_loc).sum()):>21}')
    if best is None or fd > best[1]:
        best = (name, fd, pt)
print('-' * 80)

name, _, final = best
ch = final != te_loc
helped = int(((final == te_y) & ch).sum())
hurt = int(((te_loc == te_y) & ch).sum())
f1c = f1_score(te_y, final, labels=[0, 1, 2], average=None, zero_division=0) * 100
print(f'[A-DEC] Chọn trên dev: {name}')
print(f'[A-DEC] So với ℓ_n trên test: đổi {int(ch.sum())} mẫu -> sửa đúng {helped}, làm sai {hurt}, sai->sai {int(ch.sum()) - helped - hurt}')
print('\n' + '=' * 104)
print(f'KẾT QUẢ NEO + QUAN HỆ (HỢP LỆ, báo cáo được) — {name}')
print('  ' + ' | '.join(f'{LN[c]} {f1c[c]:.2f}' for c in range(3))
      + f' | Macro-F1 {f1c.mean():.2f} | Accuracy {100 * (final == te_y).mean():.2f}')
for nm, p in (('ℓ_n', te_loc), ('S3', te_s3)):
    g = f1_score(te_y, p, labels=[0, 1, 2], average=None, zero_division=0) * 100
    print(f'  (so sánh, cùng checkpoint) {nm:<4}: ' + ' | '.join(f'{LN[c]} {g[c]:.2f}' for c in range(3))
          + f' | Macro-F1 {g.mean():.2f} | Accuracy {100 * (p == te_y).mean():.2f}')
print('=' * 104)
trainer.print_paper_comparison_table(te_y, final, te_types, epoch_info='Neo + quan hệ')