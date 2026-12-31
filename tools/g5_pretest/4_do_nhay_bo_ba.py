# -*- coding: utf-8 -*-
"""Nếu có một bộ test mới với n chủ đề thì khoảng tin cậy của hiệu "học trò - baseline" rộng cỡ nào? Bốc n chủ đề từ DEV Stance (34 chủ đề) có hoàn lại, học trò và baseline TB 3 seed. Chỉ dev."""
from chung import *
for ds in ('stance', 'zscsd'):
    V = L.Split(ds, 'dev'); H = [sm(E[b]).argmax(1) for b, E in vong1(ds, V)['mem']]; G = {n: [p.argmax(1) for p in P] for n, P in baseline(ds, V).items()}; ts = sorted(set(V.t)); ix = [np.flatnonzero(V.t == t) for t in ts]; r = np.random.default_rng(1); print(f'\n### {ds} dev, {len(ts)} chủ đề, trung bình {V.n / len(ts):.0f} bài mỗi chủ đề')
    cm = lambda p: np.array([np.bincount(3 * V.y[i] + p[i], minlength=9).reshape(3, 3) for i in ix])
    f1 = lambda C: 100 * np.mean([2 * C[c, c] / max(1, C[c].sum() + C[:, c].sum()) for c in range(3)]); CH = [cm(p) for p in H]
    for n, P in G.items():
        CP = [cm(p) for p in P]; o = []
        for m in (34, 45, 81):
            W = r.multinomial(m, np.full(len(ts), 1 / len(ts)), 1000); d = [np.mean([f1(np.tensordot(w, c, 1)) for c in CH]) - np.mean([f1(np.tensordot(w, c, 1)) for c in CP]) for w in W]; o.append(f'{m} chủ đề: SE {np.std(d):.2f}')
        print(f'  học trò − {n:<12}', ' | '.join(o))
