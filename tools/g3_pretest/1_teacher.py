# -*- coding: utf-8 -*-
"""CẢI THIỆN THẦY (docs/G2_CAI_TIEN_THAY_THIET_KE.txt), phép thử trước số 1: với các mạng ĐÃ CÓ, thầy tốt lên được tới đâu? TRAIN NGOÀI MẪU, không chấm dev, không đọc test.
  python -X utf8 tools/g3_pretest/1_teacher.py     (dưới 1 phút)
Mỗi dòng: cùng bộ ghép + phiếu (common.council_oof), chỉ đổi điểm đầu vào. NLL của nhãn mềm (thấp = tốt) là thước đo chính vì học trò học đúng thứ đó.
  × 5 bản   mỗi loại mạng lấy TB 5 bản cho cùng một bài: 1 bản bậc thang (học 4 phần) + 4 bản vòng 2 (học 3 phần). Không bản nào thấy chủ đề của bài.
  học trò   điểm e0, d0 lấy từ 3 học trò vòng 2 (nhãn mềm không rò rỉ), thay hoặc cộng cho N0
Cộng thêm trần: biết trước đáp án của một câu hỏi con thì được bao nhiêu -> câu hỏi nào đáng đầu tư."""
import os, sys
import numpy as np
sys.argv = sys.argv[:1]; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R, os.path.join(R, 'g2_pretest')]
import v2_soft as S2, v2_local as V                                # noqa: E402
from common import *                                               # noqa: E402,F403
from sklearn.metrics import roc_auc_score as AUC                   # noqa: E402
F = [f'{L.ROOT}/results/g2_v2_dump', L.ROOT]; M = np.mean
norm = lambda o, part: o / np.array([o[part == q].std() for q in range(part.max() + 1)])[part].reshape(-1, *[1] * (o.ndim - 1))


def hoc_tro(ds, T):
    D = S2.read(F, f'v2_{ds}_S_', False); out = []
    for j in V.BAN:
        o = np.full((T.n, 3), np.nan)
        for k in range(5): h = S2.pick(D, f'mem_{k}_v{j}', lambda *_: None)['q']['3L']['held']; o[[T.pos[i] for i in h['idx']]] = np.array(h['out'], float)
        assert np.isfinite(o).all(); out.append(o)
    return out


for ds in ('zscsd', 'stance'):
    X = L.Ladder(ds, L.load_dumps(f'{L.ROOT}/results/bt_dump_sua', ds, False), False); T = X.T; y, fold = T.y, T.fold; B = Boot(y, T.t); N = S2.teachers(ds, T, S2.read(F, f'v2_{ds}_T_', False), False); base = {k: v for k, v in X.oof.items()}
    def bag(run, q):                                                # chuẩn hoá từng bản theo phần rồi TB; đầu ra 3 lớp: TB log xác suất
        o, r = [base[run, q][0]], [base[run, q][1]]
        for s in range(1, 5):                                       # bản thứ s: phần k dùng mạng bỏ cặp {k, (k + s) % 5}
            a, b = np.zeros_like(base[run, q][0], float), np.zeros(T.n)
            for k in range(5): m = fold == k; w = N[run, q, tuple(sorted((k, (k + s) % 5)))]; a[m], b[m] = w[0][m], w[1][m]
            assert np.isfinite(a).all(); o.append(a); r.append(b)
        o = [v - np.logaddexp.reduce(v, 1, keepdims=True) for v in o] if q == '3L' else [norm(v, fold) for v in o]
        return M(o, 0), M(r, 0)
    B5 = {k: bag(*k) for k in base}; H = [v - np.logaddexp.reduce(v, 1, keepdims=True) for v in hoc_tro(ds, T)]; h1 = (H[0], base['N0', '3L'][1]); h3 = (M(H, 0), base['N0', '3L'][1])
    put = lambda src, v: {**src, ('N0', '3L'): v}; tron = lambda a, b: (M([a[0] - np.logaddexp.reduce(a[0], 1, keepdims=True), b[0]], 0), a[1])
    ROW = {'thầy hiện tại': base, '6 mạng × 5 bản': B5, 'thay N0 bằng 1 học trò': put(base, h1), 'thay N0 bằng TB 3 học trò': put(base, h3), '6 mạng × 5 bản, N0 + 3 học trò': put(B5, tron(B5['N0', '3L'], h3))}
    nll = lambda Q: -np.log(np.clip(Q[np.arange(T.n), y], 1e-12, 1)); tb = lambda x: (B.W @ np.bincount(B.t, x)) / (B.W @ np.bincount(B.t)); res = {}
    for n, s in ROW.items(): P, Q = council_oof(View(T, s, fold), y, fold); res[n] = B.f1(P), tb(nll(Q)), Q, P
    for n, o in (('1 học trò, không ghép', H[0]), ('TB 3 học trò, không ghép', M(H, 0))): Q = np.exp(o - np.logaddexp.reduce(o, 1, keepdims=True)); res[n] = B.f1(Q.argmax(1)), tb(nll(Q)), Q, Q.argmax(1)
    c = res['thầy hiện tại']; fa = y < 2; g = lambda x: f'{x[0]:+.4f} [{np.percentile(x[1:], 2.5):+.4f}, {np.percentile(x[1:], 97.5):+.4f}]'
    print(f'\n### {L.NAME[ds]}: train ngoài mẫu, {T.n} bài\n  {"":<34}{"NLL":>7}{"Macro-F1":>10}{"AUC có LT":>11}{"AUC phe":>9}   {"NLL trừ thầy hiện tại":<32}{"F1 trừ thầy hiện tại"}')
    for n, (f, q, Q, P) in res.items(): print(f'  {n:<34}{q[0]:>7.3f}{f[0]:>10.2f}{100 * AUC(fa, 1 - Q[:, 2]):>11.1f}{100 * AUC(y[fa] == 0, (Q[:, 0] / (Q[:, 0] + Q[:, 1]))[fa]):>9.1f}   {g(q - c[1]):<32}{fmt(f - c[0])[0]}')
    Q, P = c[2], c[3]; s = np.where(Q[:, 0] >= Q[:, 1], 0, 1); e = P < 2
    print('  TRẦN: thầy hiện tại %.2f | biết trước "có lập trường?" %.2f | biết trước "phe nào?" %.2f' % (c[0][0], B.f1(np.where(fa, s, 2))[0], B.f1(np.where(e, np.where(fa, y, s), 2))[0]))
