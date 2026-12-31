# -*- coding: utf-8 -*-
"""Độ tin cậy: mạng có biết khi nào nó sai không? Dev, TB 3 seed. Baseline có thêm bản chỉnh nhiệt độ (nhiệt độ chọn trên nửa số chủ đề kia, nên không bị lợi).
AURC = tỉ lệ sai trung bình khi chỉ trả lời các bài tự tin nhất, thấp là tốt; không sửa được bằng chỉnh nhiệt độ đơn giản. giữ x% = Macro-F1 khi chỉ trả lời x% bài tự tin nhất."""
from chung import *
def nll(p, y): return -np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1))
def ece(p, y): c = p.max(1); r = p.argmax(1) == y; b = np.minimum((c * 10).astype(int), 9); return 100 * sum(abs(c[b == i].mean() - r[b == i].mean()) * (b == i).mean() for i in range(10) if (b == i).any())
def chinh(p, y, nua):
    q = np.zeros_like(p); l = np.log(np.clip(p, 1e-9, 1))
    for h in (0, 1): T = min(np.geomspace(.3, 12, 60), key=lambda T: nll(sm(l[nua != h] / T), y[nua != h]).mean()); q[nua == h] = sm(l[nua == h] / T)
    return q
def aurc(p, y, w=None): o = np.argsort(-p.max(1), kind='stable'); return 100 * np.mean(np.cumsum((p.argmax(1) != y)[o]) / np.arange(1, len(y) + 1))
for ds in ('zscsd', 'stance'):
    V = L.Split(ds, 'dev'); R1 = vong1(ds, V); y = V.y; ts = sorted(set(V.t)); r = np.random.default_rng(0); nh = dict(zip(ts, r.permutation(len(ts)) % 2)); nua = np.array([nh[t] for t in V.t]); ix = {t: np.flatnonzero(V.t == t) for t in ts}; BT = [np.concatenate([ix[t] for t in r.choice(ts, len(ts))]) for _ in range(400)]
    S = {'học trò': [sm(E[b]) for b, E in R1['mem']], 'làm mượt đều': [sm(E[b]) for b, E in R1['deu']], 'N0 nhãn thật': [sm(E[b]) for b, E in R1['cung']], **baseline(ds, V)}; S.update({n + ' + nhiệt độ': [chinh(p, y, nua) for p in S[n]] for n in ('SITPCL', 'Stance-base', 'LRKF', 'học trò')})
    A = {n: np.array([np.mean([aurc(p[i], y[i]) for p in P]) for i in [np.arange(V.n)] + BT]) for n, P in S.items()}; print(f'\n### {ds} dev (đoán bừa theo lớp đông nhất: sai {100 - 100 * np.bincount(y).max() / V.n:.1f}%)\n  {"":<26}{"F1":>7}{"đúng %":>8}{"NLL":>7}{"ECE":>6}{"AURC":>7}{"giữ 75%":>9}{"giữ 50%":>9}{"giữ 25%":>9}   học trò trừ dòng này, AURC')
    for n, P in S.items():
        gi = [np.mean([macro(p[(i := np.argsort(-p.max(1))[:int(q * V.n)])].argmax(1), y[i]) for p in P]) for q in (.75, .5, .25)]; d = A['học trò'] - A[n]
        print(f'  {n:<26}{np.mean([macro(p.argmax(1), y) for p in P]):>7.2f}{np.mean([100 * np.mean(p.argmax(1) == y) for p in P]):>8.1f}{np.mean([nll(p, y).mean() for p in P]):>7.3f}{np.mean([ece(p, y) for p in P]):>6.1f}{A[n][0]:>7.1f}' + ''.join(f'{x:>9.1f}' for x in gi) + ('' if n == 'học trò' else f'   {d[0]:+.2f} [{np.percentile(d[1:], 2.5):+.2f}, {np.percentile(d[1:], 97.5):+.2f}]'))
