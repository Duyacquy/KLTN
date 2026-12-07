# ==============================================================================
# [DIAG] KIỂM TRA CHO HƯỚNG A — "học quan hệ thay vì lập trường"
# Chỉ PHÂN TÍCH trên checkpoint tốt nhất (chọn trên dev). Nhãn test chỉ dùng để ĐO, không dùng để dự đoán.
#   (a) Quan hệ π (cùng phía / ngược phía) giữa lượt cuối và từng lượt trước đúng bao nhiêu?
#   (b) Mô hình tự tin hơn thì đúng hơn không? (độ chính xác theo mức tự tin)
#   (c) Mô phỏng hướng A KHÔNG train lại: chiều lập trường lượt cuối = chiều của lượt neo × quan hệ π
# p = softmax(ℓ) cục bộ (chưa lan truyền) của mọi lượt; chỉ xét chiều Favor/Against.
# ==============================================================================
import collections

GROUP = ['cùng người với lượt cuối', 'người ở lượt ngay trước', 'người khác']
trainer.model.load_state_dict(torch.load(os.path.join(trainer.save_dir, 'best_model.pth'), map_location=config.device))
stsp = trainer.model.stsp
stsp.capture = []
_, _, d_trues, _, _ = trainer.evaluate_iter(mode='test')
cap, stsp.capture = stsp.capture, None
d_trues = np.asarray(d_trues)
assert len(cap) == len(d_trues), (len(cap), len(d_trues))


def pct(a, b):
    return f'{100 * a / b:6.1f}%' if b else '     – '


def sgn(x):
    return 1 if x >= 0 else -1


# ---------------- (a) quan hệ π ----------------
R = collections.defaultdict(lambda: dict(n=0, same=0, pi=0, rule=0, n_rule=0, n_pick=0, pi_pick=0))
for c, yl in zip(cap, d_trues):
    if c['last'] is None or yl not in (0, 1):
        continue
    alpha, pi, spk = c['last']
    for k, g in enumerate(c['tl'][:-1]):
        if g not in (0, 1):
            continue
        same, pred_same = (g == yl), bool(pi[k, 0] > pi[k, 1])
        for key in (spk[k], 'all'):
            r = R[key]
            r['n'] += 1; r['same'] += same; r['pi'] += (pred_same == same)
            if spk[k] in (0, 1):
                r['n_rule'] += 1; r['rule'] += (same == (spk[k] == 0))
            if alpha[k + 1] > 0:
                r['n_pick'] += 1; r['pi_pick'] += (pred_same == same)

print('\n' + '=' * 104)
print('(a) ĐỘ ĐÚNG CỦA QUAN HỆ π — cặp (lượt trước k, lượt cuối) mà CẢ HAI có nhãn Favor/Against')
print(f"{'Nhóm người nói của lượt k':<28} | {'Số cặp':>6} | {'% cùng phía thật':>16} | {'π đúng':>7} | "
      f"{'Luật người nói':>14} | {'π đúng (α>0)':>13}")
print('-' * 104)
for key in (0, 1, 2, 'all'):
    r = R[key]
    name = GROUP[key] if key != 'all' else 'TẤT CẢ'
    print(f"{name:<28} | {r['n']:>6} | {pct(r['same'], r['n']):>16} | {pct(r['pi'], r['n']):>7} | "
          f"{pct(r['rule'], r['n_rule']):>14} | {pct(r['pi_pick'], r['n_pick']):>8} ({r['n_pick']})")
print('  Luật người nói: cùng người -> cùng phía, người ở lượt ngay trước -> ngược phía (nhóm "người khác" không có luật).')

# ---------------- (b) độ chính xác theo mức tự tin ----------------
B1 = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
B2 = [0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
acc3 = collections.defaultdict(lambda: [0, 0])
accd = collections.defaultdict(lambda: [0, 0])
for c, yl in zip(cap, d_trues):
    golds = list(c['tl'][:-1]) + [int(yl)]
    for j, g in enumerate(golds):
        if g < 0:
            continue
        p = c['p'][j]
        b = next(i for i in range(len(B1) - 1) if p.max() < B1[i + 1])
        acc3[b][0] += 1; acc3[b][1] += int(p.argmax() == g)
        if g in (0, 1):
            cf = max(p[0], p[1]) / (p[0] + p[1])
            b = next(i for i in range(len(B2) - 1) if cf < B2[i + 1])
            accd[b][0] += 1; accd[b][1] += int((0 if p[0] >= p[1] else 1) == g)

print('\n(b1) ĐỘ CHÍNH XÁC 3 NHÃN THEO ĐỘ TỰ TIN max p (mọi lượt có nhãn, cả trung gian lẫn lượt cuối)')
for b in range(len(B1) - 1):
    n, ok = acc3[b]
    print(f'    max p ∈ [{B1[b]:.1f}, {min(B1[b + 1], 1):.1f}) : {n:>6} lượt | đúng {pct(ok, n)}')
print('(b2) ĐỘ ĐÚNG CỦA CHIỀU Favor/Against THEO ĐỘ TỰ TIN VỀ CHIỀU  p_F/(p_F+p_A) hoặc p_A/(p_F+p_A)  (lượt có nhãn F/A)')
for b in range(len(B2) - 1):
    n, ok = accd[b]
    print(f'    tự tin chiều ∈ [{B2[b]:.1f}, {min(B2[b + 1], 1):.1f}) : {n:>6} lượt | chiều đúng {pct(ok, n)}')

# ---------------- (c) mô phỏng hướng A ----------------
# Neo = lượt TRƯỚC (k < n-1) có |p_F - p_A| lớn nhất. Chỉ xét lượt cuối có nhãn Favor/Against.
S = []
for c, yl in zip(cap, d_trues):
    if c['last'] is None or yl not in (0, 1):
        continue
    alpha, pi, spk = c['last']
    P = c['p']
    n = P.shape[0]
    gold_dir = 1 if yl == 0 else -1
    marg = P[:n - 1, 0] - P[:n - 1, 1]
    k = int(np.argmax(np.abs(marg)))
    rel_pi = 1 if pi[k, 0] > pi[k, 1] else -1
    rel_rule = {0: 1, 1: -1}.get(spk[k], rel_pi)
    vote = float(((P[:n - 1, 0] - P[:n - 1, 1]) * (pi[:, 0] - pi[:, 1])).sum())
    g_anchor = c['tl'][k]
    S.append(dict(
        conf=abs(marg[k]),
        ln=sgn(P[-1, 0] - P[-1, 1]) == gold_dir,
        a1=sgn(marg[k]) * rel_pi == gold_dir,
        a2=sgn(marg[k]) * rel_rule == gold_dir,
        vote=sgn(vote) == gold_dir,
        anchor_ok=(g_anchor in (0, 1)) and ((1 if g_anchor == 0 else -1) == sgn(marg[k])),
        oracle=((1 if g_anchor == 0 else -1) * rel_pi == gold_dir) if g_anchor in (0, 1) else None))

confs = np.array([s['conf'] for s in S])
print('\n(c) MÔ PHỎNG HƯỚNG A (không train lại) — % đúng CHIỀU lập trường lượt cuối, trên lượt cuối có nhãn F/A')
print(f"{'Tập con theo độ tự tin của neo':<34} | {'Số mẫu':>6} | {'ℓ_n':>7} | {'Neo×π':>7} | {'Neo×luật':>8} | "
      f"{'Bỏ phiếu':>8} | {'Neo đúng':>8} | {'Neo thật×π':>10}")
print('-' * 112)
for q in (0, 50, 75, 90):
    thr = np.percentile(confs, q) if len(confs) else 0
    sub = [s for s in S if s['conf'] >= thr]
    n = len(sub)
    orc = [s['oracle'] for s in sub if s['oracle'] is not None]
    name = 'tất cả' if q == 0 else f'{100 - q}% neo tự tin nhất'
    print(f"{name:<34} | {n:>6} | {pct(sum(s['ln'] for s in sub), n)} | {pct(sum(s['a1'] for s in sub), n)} | "
          f"{pct(sum(s['a2'] for s in sub), n):>8} | {pct(sum(s['vote'] for s in sub), n):>8} | "
          f"{pct(sum(s['anchor_ok'] for s in sub), n):>8} | {pct(sum(orc), len(orc)):>10}")
print('  ℓ_n: chiều theo chính lượt cuối (như hiện tại) | Neo×π: chiều neo × quan hệ π | Neo×luật: quan hệ theo luật người nói')
print('  Bỏ phiếu: Σ_k (p_F−p_A)_k·(π_cùng−π_ngược)_k qua mọi lượt trước | Neo đúng: chiều của neo đúng với nhãn thật của neo')
print('  Neo thật×π: thay chiều neo bằng NHÃN THẬT (oracle) -> chỉ còn lỗi của π')
print('=' * 104)
print('GỢI Ý ĐỌC: hướng A đáng làm nếu (a) π đúng >= ~80% VÀ (c) cột Neo×π / Neo×luật cao hơn ℓ_n rõ rệt,')
print('ít nhất ở nhóm neo tự tin (dòng 50% / 25% / 10%). Nếu Neo đúng ~50% ở mọi dòng -> không có lượt neo đáng tin, dừng hướng A.')