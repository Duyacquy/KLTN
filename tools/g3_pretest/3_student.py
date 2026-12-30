# -*- coding: utf-8 -*-
"""CẢI THIỆN THẦY, phép thử trước số 3 (TRAIN NGOÀI MẪU, không chấm dev, không đọc test).   python -X utf8 tools/g3_pretest/3_student.py     (dưới 1 phút)
(a) ĐỔI NLL CỦA THẦY RA ĐIỂM HỌC TRÒ: nhãn mềm hơn làm mượt đều bao nhiêu F1 cho mỗi 0.01 NLL thông tin? -> thầy phải tốt lên cỡ nào thì học trò mới tăng +1.0.
(b) HỌC TRÒ + PHIẾU lúc dùng: mọi bài liên quan (cần cả cây) hoặc chỉ các lượt TRƯỚC trong chuỗi đầu vào (thông tin mà baseline cũng có).
(c) Ngưỡng / độ nhạy: sai số chuẩn của hiệu NLL và hiệu F1 -> mức tăng nhỏ nhất thấy được (80% lực = 2.8 lần sai số chuẩn)."""
import os, sys
import numpy as np
sys.argv = sys.argv[:1]; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R, os.path.join(R, 'g2_pretest')]
import v2_soft as S2, v2_local as V2L                              # noqa: E402
from common import *                                               # noqa: E402,F403
FD = [f'{L.ROOT}/results/g2_v2_dump', L.ROOT]; M = np.mean
for ds in ('zscsd', 'stance'):
    X = L.Ladder(ds, L.load_dumps(f'{L.ROOT}/results/bt_dump_sua', ds, False), False); T = X.T; y, fold = T.y, T.fold; B = Boot(y, T.t); D = S2.read(FD, f'v2_{ds}_S_', False); N = S2.teachers(ds, T, S2.read(FD, f'v2_{ds}_T_', False), False); O = {}
    for kd in ('mem', 'deu'):
        O[kd] = []
        for j in V2L.BAN:
            o = np.full((T.n, 3), np.nan)
            for k in range(5): h = S2.pick(D, f'{kd}_{k}_v{j}', lambda *_: None)['q']['3L']['held']; o[[T.pos[i] for i in h['idx']]] = np.array(h['out'], float)
            O[kd].append(o)
    nl = lambda Q, l: -np.log(np.clip(Q[np.arange(len(l)), l], 1e-12, 1)); info, base = [], []
    for k in range(5):                                              # nhãn mềm đúng như học trò chấm phần k đã học
        S = S2.sub(ds, T, k); Q = S2.nested(S, y[S.full], N, k); f = np.bincount(S.y, minlength=3) / S.n; info.append(nl(Q, S.y).mean()); base.append(-np.log(f[S.y]).mean())
    F = {kd: M([B.f1(o.argmax(1)) for o in v], 0) for kd, v in O.items()}; g = F['mem'] - F['deu']; ti = M(base) - M(info)
    print(f'\n### {L.NAME[ds]}\n  (a) NLL: tần suất nhãn {M(base):.3f}, nhãn mềm học trò đã học {M(info):.3f} -> thông tin {ti:.3f}. Học trò hơn làm mượt đều {fmt(g)[0]} -> khoảng {g[0] / ti / 100:.2f} F1 cho mỗi 0.01 NLL; muốn +1.0 F1 thì NLL phải giảm thêm khoảng {ti / g[0]:.3f}')
    # (b)
    r = (sig(X.oof['N2D', 'R'][1]) + sig(X.oof['N3D', 'R'][1])) / 2; par, same = links(T); node = {}
    ex = T.ex; idx = {(e['target'], e['sents'], e['names']): i for i, e in reversed(list(enumerate(ex)))}
    truoc = [[idx[(e['target'], e['sents'][:j + 1], e['names'][:j + 1])] for j in range(len(e['sents']) - 1) if e['names'][j] == e['names'][-1] and (e['target'], e['sents'][:j + 1], e['names'][:j + 1]) in idx] for e in ex]
    V = View(T, X.oof, fold); res = {'không phiếu': [], '+ mọi bài liên quan': [], '+ chỉ lượt trước trong chuỗi': []}
    for o in O['mem']:
        p0 = np.logaddexp(o[:, 0], o[:, 1]) - o[:, 2]; d0 = o[:, 0] - o[:, 1]; res['không phiếu'].append(B.f1(o.argmax(1))); q = V.prop(sig(p0), d0, r); m = sig(p0) * np.tanh(d0); ft = np.array([m[i].mean() if i else 0. for i in truoc])
        for n, H in (('+ mọi bài liên quan', [q['fu'], q['fp'], q['fc']]), ('+ chỉ lượt trước trong chuỗi', [ft, q['fp']])):
            P = np.zeros(T.n, int); A, C = p0[:, None], np.stack([d0] + H, 1)
            for k in range(5): u = fold == k; P[u] = apply(fit(A, C, y, ~u), A[u], C[u])[0]
            res[n].append(B.f1(P))
    b = M(res['không phiếu'], 0); print('  (b) ' + ' | '.join(f'{n} {M(v, 0)[0]:.2f}' + ('' if n == 'không phiếu' else f' {fmt(M(v, 0) - b)[0]}') for n, v in res.items()))
    # (c)
    tb = lambda x: (B.W @ np.bincount(B.t, x)) / (B.W @ np.bincount(B.t)); Q0 = council_oof(V, y, fold)[1]; s3 = {**X.oof, ('N0', '3L'): (O['mem'][0], X.oof['N0', '3L'][1])}; Q1 = council_oof(View(T, s3, fold), y, fold)[1]; se = lambda v: np.std(v[1:], ddof=1); h = tb(nl(Q1, y)) - tb(nl(Q0, y))
    print(f'  (c) sai số chuẩn: hiệu NLL hai thầy {se(h):.4f} (thấy được từ {2.8 * se(h):.3f}); hiệu F1 hai học trò 3 bản {se(g):.2f} (thấy được từ {2.8 * se(g):.1f})')
