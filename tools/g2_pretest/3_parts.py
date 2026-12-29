# -*- coding: utf-8 -*-
"""Phần nào trong 'tất cả' là phần có ích? CÙNG 6 mạng ở mọi dòng nên không phải do ghép nhiều mô hình. Chọn theo TRAIN NGOÀI MẪU, DEV chỉ để xác nhận. KHÔNG đọc test.
Hai tầng: tầng 1 ghép 6 mạng -> (p, d) của từng bài; tầng 2 thêm phiếu của bài khác cùng người, bài cha, các bài con (dấu theo P(khác phe)), một bước, không lặp.
  python -X utf8 tools/g2_pretest/3_parts.py zscsd|stance   (khoảng 1 phút)"""
from common import *
ds = sys.argv[1]; X_ = L.Ladder(ds, L.load_dumps(f'{L.ROOT}/results/bt_dump_sua', ds, False), False); T, D = X_.T, X_.V; y, yd = T.y, D.y; BT, BD = Boot(y, T.t), Boot(yd, D.t)
VT = View(T, X_.oof, T.fold); VD = [View(D, {k: v[i] for k, v in X_.dev.items()}, np.zeros(D.n, int)) for i in range(5)]; ALL = np.ones(T.n, bool); rng = np.random.default_rng(0)
C = lambda V, *k: np.stack([V.z[i] if isinstance(i, str) else i for i in k], 1); E6, O6 = ('e0', 'e1', 'e3'), ('d0', 'o1', 'o2', 'o3')
def stage1(tr):
    f = fit(C(VT, *E6), C(VT, *O6), y, tr); g = lambda V: apply(f, C(V, *E6), C(V, *O6))[1:]; return g
def rel(V, how):
    r = {'N2': V.r2, 'N3': V.r3, 'TB': (V.r2 + V.r3) / 2}.get(how)
    if how == 'xáo': r = ((V.r2 + V.r3) / 2).copy(); m = V.par >= 0; r[m] = rng.permutation(r[m])
    if how == 'hằng': r = np.full(V.S.n, ((V.r2 + V.r3) / 2)[V.par >= 0].mean())
    return r
def feat(V, g, kind, how):
    p, d = g(V); q = V.prop(p, d, rel(V, how)); e, o = [np.log(p / (1 - p))], [d]
    if 'u' in kind: o.append(q['fu'])
    if 'r' in kind: o += [q['fp'], q['fc']]
    if 'p' in kind: e += [q['pp'], q['pc'], q['pu']]
    if 'z' in kind: o.append(V.z['cz'])
    if '2' in kind:
        w = q['fu'] + q['fp'] + q['fc']; q2 = V.prop(p, d + w, rel(V, how)); o += [q2['fp'], q2['fc']]
    return np.stack(e, 1), np.stack(o, 1)
ROWS = [('chỉ 6 mạng', '', 'TB'), ('+ kiến thức sẵn', 'z', 'TB'), ('+ cùng người', 'u', 'TB'), ('+ cha, con (R từ N2)', 'r', 'N2'), ('+ cha, con (R từ N3)', 'r', 'N3'), ('+ cha, con (R trung bình)', 'r', 'TB'), ('+ cùng người + cha, con', 'ur', 'TB'), ('+ có LT của hàng xóm', 'p', 'TB'), ('+ tất cả hàng xóm', 'urp', 'TB'), ('+ tất cả hàng xóm + 2 bước', 'urp2', 'TB'),
        ('ĐC: cha, con với R XÁO TRỘN', 'ur', 'xáo'), ('ĐC: cha, con với R HẰNG SỐ', 'ur', 'hằng')]
P, Q, Q5, Qx = {}, {}, {}, {}; g1 = {k: stage1(T.fold != k) for k in range(5)}; gA = stage1(ALL)
for n, kind, how in ROWS:
    P[n] = np.zeros(T.n, int)
    for k in range(5):
        A, B_ = feat(VT, g1[k], kind, how); f = fit(A, B_, y, T.fold != k); m = T.fold == k; P[n][m] = apply(f, A[m], B_[m])[0]
    f = fit(*feat(VT, gA, kind, how), y, ALL); O = [apply(f, *feat(v, gA, kind, how)) for v in VD]; Q[n] = [o[0] for o in O]
    Q5[n] = [np.where(np.mean([o[1] for o in O], 0) < f[2], 2, np.where(np.mean([o[2] for o in O], 0) >= 0, 0, 1))]; Qx[n] = L.cross_dev({(t,): [np.where(o[1] < t, 2, np.where(o[2] >= 0, 0, 1)) for o in O] for t in GRID[::3]}, yd, D.t)
FT = {n: BT.f1(p) for n, p in P.items()}; mk = lambda R: {n: np.mean([BD.f1(p) for p in v], 0) for n, v in R.items()}; FD, F5, FX = mk(Q), mk(Q5), mk(Qx); b = 'chỉ 6 mạng'
print(f'\n### {L.NAME[ds]} — cùng 6 mạng, chỉ đổi cách dùng hàng xóm; hiệu so với dòng đầu\n  {"":<32}{"NGOÀI MẪU":>10} {"hiệu":<24}{"DEV":>7} {"hiệu":<24}{"DEV, τ chọn chéo trên dev":<34}{"DEV, ghép 5 bộ":<30}{"đúng hướng ngoài mẫu / dev"}')
for n, *_ in ROWS:
    h = lambda F: '' if n == b else fmt(F[n] - F[b])[0]; print(f'  {n:<32}{FT[n][0]:>10.2f} {h(FT):<24}{FD[n][0]:>7.2f} {h(FD):<24}{FX[n][0]:>7.2f} {h(FX):<26}{F5[n][0]:>6.2f} {h(F5):<23}{right(P[n], y):>6.1f}% /{np.mean([right(p, yd) for p in Q[n]]):>5.1f}%')
m = VT.par >= 0; print(f'  bài có cha là một mẫu: {m.mean():.0%}, trong đó cha do chính người đó viết {VT.same[m].mean():.0%}; người có ≥ 2 bài: {(np.bincount(T.U)[T.U] > 1).mean():.0%} số bài')
