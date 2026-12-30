# -*- coding: utf-8 -*-
"""CẢI TIẾN CÔNG BẰNG (cùng PLM, cùng dữ liệu với baseline), phép thử 6: học trò mất điểm ở đâu? TRAIN NGOÀI MẪU, không chấm dev, không đọc test.
  python -X utf8 tools/g3_pretest/6_where.py zscsd|stance      (khoảng 15 giây mỗi bộ, chạy song song được)
(a) lượt KHÔNG CÓ NHÃN trong hội thoại train: học trò đang bỏ phí bao nhiêu?   (b) thay từng nửa của học trò bằng nửa của thầy / của đáp án
(c) ngưỡng "có lập trường" chọn trên phần khác   (d) đúng / sai theo độ sâu và theo số lượt cùng người   (e) điểm theo từng chủ đề: mất đều hay mất ở vài chủ đề?"""
import collections, os, sys
import numpy as np
ds = sys.argv[1]; sys.argv = sys.argv[:1]; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R, os.path.join(R, 'g2_pretest')]
import v2_soft as S2, v2_local as V2L                              # noqa: E402
from common import *                                               # noqa: E402,F403
from sklearn.metrics import roc_auc_score as AUC                   # noqa: E402
FD = [f'{L.ROOT}/results/g2_v2_dump', L.ROOT]; M = np.mean; np.seterr(invalid='ignore')
X = L.Ladder(ds, L.load_dumps(f'{L.ROOT}/results/bt_dump_sua', ds, False), False); T = X.T; y, fold = T.y, T.fold; B = Boot(y, T.t); D = S2.read(FD, f'v2_{ds}_S_', False); fa = y < 2
O = {}
for kd in ('mem', 'deu'):
    O[kd] = []
    for j in V2L.BAN:
        o = np.full((T.n, 3), np.nan)
        for k in range(5): h = S2.pick(D, f'{kd}_{k}_v{j}', lambda *_: None)['q']['3L']['held']; o[[T.pos[i] for i in h['idx']]] = np.array(h['out'], float)
        O[kd].append(o)
print(f'\n### {L.NAME[ds]}')
lab = {(e['target'], e['sents'], e['names']) for e in T.ex}; allp = {(e['target'], e['sents'][:j + 1], e['names'][:j + 1]) for e in T.ex for j in range(len(e['sents']))}; no = allp - lab
full = L.M.load_split(ds, 'train'); print(f'  (a) lượt (chủ đề, bài) phân biệt trong hội thoại train: {len(allp)}, có nhãn {len(lab)}, KHÔNG nhãn {len(no)} ({len(no) / len(lab):.0%} so với có nhãn); là bài gốc {sum(len(k[1]) == 1 for k in no)}. Bài của cách phát biểu bị bỏ: {len(full) - T.n}')
P, Q = council_oof(View(T, X.oof, fold), y, fold); tp, td = Q[:, 2] < .5, Q[:, 0] >= Q[:, 1]; tE = P < 2; mk = lambda e, d: np.where(e, np.where(d, 0, 1), 2)
row = collections.OrderedDict((n, []) for n in ('học trò', 'học trò, "có LT" của thầy', 'học trò, "phe" của thầy', 'học trò, "có LT" đúng', 'học trò, "phe" đúng', 'học trò + ngưỡng'))
for o in O['mem']:
    p0 = np.logaddexp(o[:, 0], o[:, 1]) - o[:, 2]; d = o[:, 0] >= o[:, 1]; a = o.argmax(1); e = a < 2; row['học trò'].append(B.f1(a)); row['học trò, "có LT" của thầy'].append(B.f1(mk(tE, d))); row['học trò, "phe" của thầy'].append(B.f1(mk(e, td))); row['học trò, "có LT" đúng'].append(B.f1(mk(fa, d))); row['học trò, "phe" đúng'].append(B.f1(mk(e, np.where(fa, y == 0, d))))
    q = np.zeros(T.n, bool); s = sig(p0)
    for k in range(5): u = fold == k; g = np.arange(.2, .8, .01); t = max(g, key=lambda t: macro(mk(s[~u] >= t, d[~u]), y[~u])); q[u] = s[u] >= t
    row['học trò + ngưỡng'].append(B.f1(mk(q, d)))
b = M(row['học trò'], 0); print(f'  (b, c) thầy {B.f1(P)[0]:.2f}'); [print(f'      {n:<30}{M(v, 0)[0]:>7.2f}' + ('' if n == 'học trò' else f'   {fmt(M(v, 0) - b)[0]}')) for n, v in row.items()]
dep = np.array([len(e['sents']) for e in T.ex]); rep = np.array([e['names'][-1] in e['names'][:-1] for e in T.ex]); mem = [o.argmax(1) for o in O['mem']]; ens = M([np.exp(o - np.logaddexp.reduce(o, 1, keepdims=True)) for o in O['mem']], 0)
print('  (d) ' + ' | '.join(f'{n}: {m.sum()} bài, F1 {M([macro(p[m], y[m]) for p in mem]):.1f}, AUC có LT {100 * AUC(fa[m], 1 - ens[m, 2]):.1f}, đúng phe {M([right(p[m], y[m]) for p in mem]):.1f}%' for n, m in (('bài gốc', dep == 1), ('trả lời thẳng', dep == 2), ('sâu hơn', dep > 2), ('người đã nói trước đó', rep))))
r = []
for t in np.unique(T.t):
    m = T.t == t
    if (m & fa).sum() >= 10 and 0 < fa[m].mean() < 1: r.append((M([right(p[m], y[m]) for p in mem]), 100 * AUC(fa[m], 1 - ens[m, 2])))
r = np.array(r); print(f'  (e) {len(r)} chủ đề có ≥ 10 bài có lập trường: đúng phe theo chủ đề, phân vị 10/25/50/75/90 = ' + ' '.join(f'{v:.0f}' for v in np.nanpercentile(r[:, 0], [10, 25, 50, 75, 90])) + ' | AUC có LT trong chủ đề = ' + ' '.join(f'{v:.0f}' for v in np.nanpercentile(r[:, 1], [10, 25, 50, 75, 90])))
