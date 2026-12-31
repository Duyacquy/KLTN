# -*- coding: utf-8 -*-
"""Nếu CẢ baseline lẫn học trò đều được gộp 3 seed thì khoảng cách thay đổi thế nào? Dev."""
from chung import *
for ds in ('zscsd', 'stance'):
    V = L.Split(ds, 'dev'); B = Boot(V.y, V.t); H = [sm(E[b]) for b, E in vong1(ds, V)['mem']]; S = {'học trò': H, **baseline(ds, V)}; tb = {n: np.mean([B.f1(p.argmax(1)) for p in P], 0) for n, P in S.items()}; g = {n: B.f1(sum(P).argmax(1)) for n, P in S.items()}
    print(f'\n### {ds} dev'); [print(f'  {n:<12} TB 3 seed {tb[n][0]:.2f} | gộp 3 seed {g[n][0]:.2f} ({g[n][0] - tb[n][0]:+.2f})' + ('' if n == 'học trò' else f' | học trò hơn: TB {fmt(tb["học trò"] - tb[n])[0]}, cả hai cùng gộp {fmt(g["học trò"] - g[n])[0]}')) for n in S]
