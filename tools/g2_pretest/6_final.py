# -*- coding: utf-8 -*-
"""Hệ đề xuất (6 mạng theo vai + phiếu cùng người, cha, con) so với N0 và N0 ghép; bỏ từng mạng. TRAIN NGOÀI MẪU + DEV, KHÔNG đọc test.
  python -X utf8 tools/g2_pretest/6_final.py zscsd|stance"""
from common import *
import itertools
ds = sys.argv[1]; X_ = L.Ladder(ds, L.load_dumps(f'{L.ROOT}/results/bt_dump_sua', ds, False), False); T, D = X_.T, X_.V; y, yd = T.y, D.y; BT, BD = Boot(y, T.t), Boot(yd, D.t); al = np.ones(T.n, bool)
VT = View(T, X_.oof, T.fold); VD = [View(D, {k: v[i] for k, v in X_.dev.items()}, np.zeros(D.n, int)) for i in range(5)]; C = lambda V, ks: np.stack([V.z[i] for i in ks], 1)
def run(tr, E, O, nb=True):
    f = fit(C(VT, E), C(VT, O), y, tr)
    def ft(V):
        p, d = apply(f, C(V, E), C(V, O))[1:]; q = V.prop(p, d, (V.r2 + V.r3) / 2); return np.log(p / (1 - p))[:, None], np.stack([d] + ([q['fu'], q['fp'], q['fc']] if nb else []), 1)
    g = fit(*ft(VT), y, tr); return (lambda V: apply(g, *ft(V))[0]), g
E6, O6 = ('e0', 'e1', 'e3'), ('d0', 'o1', 'o2', 'o3'); ROWS = {'HỆ ĐỀ XUẤT': (E6, O6)}
for n, a, b in (('bỏ N0', 'e0', 'd0'), ('bỏ E đọc riêng', 'e1', None), ('bỏ E đọc chung', 'e3', None), ('bỏ hướng N1D', None, 'o1'), ('bỏ hướng N2D', None, 'o2'), ('bỏ hướng N3D', None, 'o3')): ROWS[n] = (tuple(x for x in E6 if x != a), tuple(x for x in O6 if x != b))
FT, FD = {}, {}
for n, (E, O) in ROWS.items():
    P = np.zeros(T.n, int)
    for k in range(5): P[T.fold == k] = run(T.fold != k, E, O)[0](VT)[T.fold == k]
    h, g = run(al, E, O); FT[n] = BT.f1(P); FD[n] = np.mean([BD.f1(h(v)) for v in VD], 0)
    if n == 'HỆ ĐỀ XUẤT': PT, gg, PD = P, g, [h(v) for v in VD]
n0 = X_.oof['N0', '3L'][0].argmax(1); soft = lambda o: np.exp(o - np.logaddexp.reduce(o, 1, keepdims=True)); N0 = [soft(o) for o, _ in X_.dev['N0', '3L']]; s = 'HỆ ĐỀ XUẤT'; f0 = BT.f1(n0)
print(f'\n### {L.NAME[ds]}\n  NGOÀI MẪU: hệ {FT[s][0]:.2f}, N0 {f0[0]:.2f}, hiệu {fmt(FT[s] - f0)[0]} | đúng hướng {right(PT, y):.1f}% so với {right(n0, y):.1f}% | tự mâu thuẫn {L.contradiction(PT, T):.1f}% so với {L.contradiction(n0, T):.1f}%')
for m in (1, 3, 5): F = np.mean([BD.f1(np.mean([N0[i] for i in c], 0).argmax(1)) for c in itertools.combinations(range(5), m)], 0); print(f'  DEV: hệ {FD[s][0]:.2f}, N0 × {m} {F[0]:.2f}, hiệu {fmt(FD[s] - F)[0]}')
print('  trọng số hướng (chính bài, cùng người, cha, con):', np.round(gg[1].coef_[0], 2), '| τ', round(gg[2], 2), '\n  bỏ từng mạng (âm = mạng đó có ích):' + ''.join(f'\n    {n:<18} ngoài mẫu {fmt(FT[n] - FT[s])[0]:<24} dev {fmt(FD[n] - FD[s])[0]}' for n in ROWS if n != s))
