# -*- coding: utf-8 -*-
"""CẢI THIỆN THẦY, phép thử trước số 4 (TRAIN NGOÀI MẪU, không chấm dev, không đọc test).   python -X utf8 tools/g3_pretest/4_slope.py zscsd|stance     (khoảng 15 giây mỗi bộ, chạy song song được)
(a) Thầy từ yếu tới mạnh: NLL và Macro-F1 của chính thầy -> cận trên cho "mỗi 0.01 NLL được bao nhiêu F1" (số ở 3_student.py là ước tính qua học trò).
(b) Gộp 3 bản của cùng một loại học trò (TB xác suất) hơn một bản bao nhiêu? Làm y hệt cho nhãn cứng và làm mượt đều để so công bằng.
(c) Giờ GPU thật của N0 ở vòng 2, đọc từ giờ ghi file trong zip."""
import os, sys, zipfile
import numpy as np
ds = sys.argv[1]; sys.argv = sys.argv[:1]; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R, os.path.join(R, 'g2_pretest')]
import v2_soft as S2, v2_local as V2L                              # noqa: E402
from common import *                                               # noqa: E402,F403
FD = [f'{L.ROOT}/results/g2_v2_dump', L.ROOT]; M = np.mean; quiet = lambda *_: None
X = L.Ladder(ds, L.load_dumps(f'{L.ROOT}/results/bt_dump_sua', ds, False), False); T = X.T; y, fold = T.y, T.fold; B = Boot(y, T.t); V = View(T, X.oof, fold)
nl = lambda Q: -np.log(np.clip(Q[np.arange(T.n), y], 1e-12, 1)); tb = lambda x: (B.W @ np.bincount(B.t, x)) / (B.W @ np.bincount(B.t)); lsm = lambda o: o - np.logaddexp.reduce(o, 1, keepdims=True)
print(f'\n### {L.NAME[ds]}')
f = np.stack([np.bincount(y[fold != k], minlength=3) / (fold != k).sum() for k in range(5)])[fold]; row = [('chỉ biết tần suất nhãn', f.argmax(1), f)]
def ghep(e, d, votes=False):                                        # bộ ghép học trên 4 phần kia, chấm phần còn lại; không có phiếu
    P, Q = np.zeros(T.n, int), np.zeros((T.n, 3)); A, C = np.stack([V.z[c] for c in e], 1), np.stack([V.z[c] for c in d], 1)
    for k in range(5):
        u = fold == k; r = apply(fit(A, C, y, ~u), A[u], C[u]); P[u] = r[0]; p, h = r[1], r[2]; Q[u] = np.stack([p * sig(h), p * (1 - sig(h)), 1 - p], 1)      # apply() đã trả xác suất p
    return P, Q
row += [('N0, chỉnh thang', *ghep(('e0',), ('d0',))), ('6 mạng, không phiếu', *ghep(*NET6)), ('6 mạng + phiếu (hiện tại)', *council_oof(V, y, fold))]
v = [(n, tb(nl(Q)), B.f1(P)) for n, P, Q in row]; print(f'  (a) {"":<28}{"NLL":>7}{"Macro-F1":>10}'); [print(f'      {n:<28}{q[0]:>7.3f}{g[0]:>10.2f}') for n, q, g in v]
a, b = v[1], v[3]; print(f'      từ N0 lên thầy hiện tại: NLL {b[1][0] - a[1][0]:+.3f}, F1 của thầy {fmt(b[2] - a[2])[0]} -> {(b[2][0] - a[2][0]) / (a[1][0] - b[1][0]) / 100:.2f} F1 của THẦY cho mỗi 0.01 NLL')
D = S2.read(FD, f'v2_{ds}_S_', False); O = {'nhãn cứng': [lsm(np.asarray(o, float)) for o in V2L.control(ds, X)]}
for kd, ten in (('deu', 'làm mượt đều'), ('mem', 'nhãn mềm')):
    O[ten] = []
    for j in V2L.BAN:
        o = np.full((T.n, 3), np.nan)
        for k in range(5): h = S2.pick(D, f'{kd}_{k}_v{j}', quiet)['q']['3L']['held']; o[[T.pos[i] for i in h['idx']]] = np.array(h['out'], float)
        O[ten].append(lsm(o))
print('  (b) một bản (TB 3) -> gộp 3 bản'); one, grp = {}, {}
for n, o in O.items(): one[n] = M([B.f1(x.argmax(1)) for x in o], 0); grp[n] = B.f1(M([np.exp(x) for x in o], 0).argmax(1)); print(f'      {n:<14}{one[n][0]:>7.2f} -> {grp[n][0]:.2f}   {fmt(grp[n] - one[n])[0]}')
print(f'      nhãn mềm gộp trừ nhãn cứng gộp {fmt(grp["nhãn mềm"] - grp["nhãn cứng"])[0]}; trừ làm mượt đều gộp {fmt(grp["nhãn mềm"] - grp["làm mượt đều"])[0]}')
import datetime as dt
z = sorted((dt.datetime(*i.date_time), i.filename) for i in zipfile.ZipFile(f'{L.ROOT}/v2_{ds}_thay.zip').infolist()); g = {}
for (t0, _), (t1, n) in zip(z, z[1:]): r = n.split('_T_')[1].split('_')[0]; g.setdefault(r, []).append((t1 - t0).total_seconds() / 60)
print('  (c) phút mỗi lần huấn luyện 3 phần (trung vị): ' + ', '.join(f'{r} {np.median(x):.1f}' for r, x in g.items()))
