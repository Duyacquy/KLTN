# -*- coding: utf-8 -*-
"""Thêm nguồn nào vào N0 thì tăng? Trên TRAIN NGOÀI MẪU. python -X utf8 tools/g2_pretest/1_sources.py zscsd|stance   (khoảng 30 giây)"""
from common import *
ds = sys.argv[1]; X_ = L.Ladder(ds, L.load_dumps(f'{L.ROOT}/results/bt_dump_sua', ds, False), False); T = X_.T; V = View(T, X_.oof, T.fold); y = T.y; z = V.z; B = Boot(y, T.t)
p0, d0 = sig(z['e0']), z['d0']; nb2 = V.prop(p0, d0, V.r2); nbh = V.prop(p0, d0, np.full(T.n, .5)); C = lambda *k: np.stack([z[q] if isinstance(q, str) else q for q in k], 1); F = lambda d, *k: [d[q] for q in k]
SETS = {'N0 + τ': (C('e0'), C('d0')),
        'N0 + E riêng': (C('e0', 'e1'), C('d0')),
        'N0 + hướng N1D': (C('e0'), C('d0', 'o1')),
        'N0 + hướng N2D (có dạy quan hệ)': (C('e0'), C('d0', 'o2')),
        'N0 + trừ TB chủ đề': (C('e0'), C('d0', 'cd0')),
        'N0 + kiến thức sẵn': (C('e0'), C('d0', 'cz')),
        'N0 + bài khác của cùng người': (C('e0'), C('d0', nb2['fu'])),
        'N0 + cha, con qua quan hệ R': (C('e0'), C('d0', *F(nb2, 'fp', 'fc'))),
        'N0 + có LT của cha, con, cùng người': (C('e0', *F(nb2, 'pp', 'pc', 'pu')), C('d0')),
        'N0 + E + cùng người + R': (C('e0', 'e1'), C('d0', *F(nb2, 'fu', 'fp', 'fc'))),
        'N0 + E + mọi hàng xóm': (C('e0', 'e1', *F(nb2, 'pp', 'pc', 'pu')), C('d0', *F(nb2, 'fu', 'fp', 'fc'))),
        'N0 + E1 + E3 + O1 + O2 (chỉ ghép mô hình)': (C('e0', 'e1', 'e3'), C('d0', 'o1', 'o2')),
        'tất cả, trừ đọc chung': (C('e0', 'e1', *F(nb2, 'pp', 'pc', 'pu')), C('d0', 'o1', 'o2', 'cz', *F(nb2, 'fu', 'fp', 'fc'))),
        'tất cả': (C('e0', 'e1', 'e3', *F(nb2, 'pp', 'pc', 'pu')), C('d0', 'o1', 'o2', 'o3', 'cz', *F(nb2, 'fu', 'fp', 'fc')))}
P = {'N0': V.n0.argmax(1)}
for n, (X, Y) in SETS.items():
    P[n] = np.zeros(T.n, int)
    for k in range(5):
        m = fit(X, Y, y, T.fold != k); q = T.fold == k; P[n][q] = apply(m, X[q], Y[q])[0]
f = {n: B.f1(p) for n, p in P.items()}; print(f'\n### {L.NAME[ds]}: train ngoài mẫu, {T.n} bài, {len(set(T.t))} chủ đề\n  {"":<44}{"Macro-F1":>9}{"đúng hướng":>12}   {"so với N0":<24}{"so với N0 + τ"}')
for n in P: print(f'  {n:<44}{f[n][0]:>9.2f}{right(P[n], y):>11.1f}%   {fmt(f[n] - f["N0"])[0] if n != "N0" else "":<24}{fmt(f[n] - f["N0 + τ"])[0] if n not in ("N0", "N0 + τ") else ""}')
X, Y = SETS['tất cả']; a, b, t = fit(X, Y, y, np.ones(T.n, bool)); print('  trọng số có LT (e0 e1 e3 | cha con người):', np.round(a.coef_[0], 2), '\n  trọng số hướng (d0 o1 o2 o3 cz | người cha con):', np.round(b.coef_[0], 2), '| τ', round(t, 2))
