# -*- coding: utf-8 -*-
"""CẢI THIỆN THẦY, phép thử trước số 2 (TRAIN NGOÀI MẪU, không chấm dev, không đọc test).   python -X utf8 tools/g3_pretest/2_sources.py     (dưới 1 phút)
(a) NHIỀU CHỦ ĐỀ HƠN có giúp không? Cùng mạng, học 3 phần (vòng 2) so với 4 phần (bậc thang), chấm cùng các bài.
(b) Nguồn hướng đã có mà thầy chưa dùng: điền khuyết và PLM đông cứng (không huấn luyện hướng), M4 'bai'. Cộng vào bộ ghép thì nhãn mềm có tốt lên không?
(c) Chủ đề dạng phủ định ("反对X", "X不好") có phải chỗ hỏng không? (chỉ ZS)"""
import json, os, re, sys
import numpy as np
sys.argv = sys.argv[:1]; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R, os.path.join(R, 'g2_pretest')]
import v2_soft as S2                                               # noqa: E402
from common import *                                               # noqa: E402,F403
from sklearn.metrics import roc_auc_score as AUC                   # noqa: E402
F = [f'{L.ROOT}/results/g2_v2_dump', L.ROOT]; J = lambda f: json.load(open(f'{L.ROOT}/results/m4_dump/{f}', encoding='utf-8')); M = np.mean
PHU = re.compile(r'反对|反感|讨厌|厌恶|排斥|不好|不应|不喜欢|不愿|质疑|没什么|抵制|不该|不支持|拒绝|不要|不是')
for ds in ('zscsd', 'stance'):
    X = L.Ladder(ds, L.load_dumps(f'{L.ROOT}/results/bt_dump_sua', ds, False), False); T = X.T; y, fold, t = T.y, T.fold, T.t; B = Boot(y, t); fa = y < 2; N = S2.teachers(ds, T, S2.read(F, f'v2_{ds}_T_', False), False); nt = [len(set(t[fold != k])) for k in range(5)]
    print(f'\n### {L.NAME[ds]}: {T.n} bài, {len(set(t))} chủ đề\n  (a) AUC ngoài mẫu khi học 3 phần (khoảng {3 * len(set(t)) // 5} chủ đề, TB 4 bản) -> 4 phần (khoảng {4 * len(set(t)) // 5} chủ đề, 1 bản)')
    e_ = lambda o, q: np.logaddexp(o[:, 0], o[:, 1]) - o[:, 2] if q == '3L' else o[:, 0]; d_ = lambda o, q: o[:, 0] - o[:, 1] if q == '3L' else o[:, 0]
    def au(v, m, lab):                                              # AUC trong từng phần rồi TB có trọng số (mỗi phần một mạng, thang khác nhau); bootstrap theo chủ đề
        return np.average([B_[k](v[m & (fold == k)]) for k in range(5)], axis=0, weights=[(m & (fold == k)).sum() for k in range(5)])
    for run, q, ten in (('N0', '3L', 'có LT'), ('N1E', 'E', 'có LT'), ('N3E', 'E', 'có LT'), ('N0', '3L', 'phe'), ('N1D', 'O', 'phe'), ('N2D', 'O', 'phe'), ('N3D', 'O', 'phe'), ('N2D', 'R', 'quan hệ'), ('N3D', 'R', 'quan hệ')):
        if ten == 'quan hệ': m, lab = T.rel >= 0, T.rel == 1; f = lambda z: z[1]
        elif ten == 'phe': m, lab = fa, y == 0; f = lambda z: d_(z[0], q)
        else: m, lab = np.ones(T.n, bool), fa; f = lambda z: e_(z[0], q)
        a4 = f(X.oof[run, q]); a3 = []
        for s in range(1, 5):
            v = np.zeros(T.n)
            for k in range(5): z = f(N[run, q, tuple(sorted((k, (k + s) % 5)))]); v[fold == k] = z[fold == k]
            a3.append(v)
        A = L.FoldAUC(lab[m], t[m], fold[m]); x3, x4 = M([A(v[m]) for v in a3], 0), A(a4[m]); print(f'      {run:<4}{ten:<9}{x3[0]:>6.1f} -> {x4[0]:>5.1f}   {fmt(x4 - x3)[0]}')
    # (b)
    b4, m4 = J(f'm4_base_{ds}.json')['train'], J(f'm4_dump_{ds}_bai.json')['train']; ix = {i: p for p, i in enumerate(b4['idx'])}; im = {}
    for i, g in zip(m4['idx'], m4['g']): im[i] = g
    co = np.array([e['idx'] in ix for e in T.ex]); cm = np.array([e['idx'] in im for e in T.ex]); SRC = dict(dk=np.array([b4['dien_khuyet'][ix[e['idx']]] if e['idx'] in ix else 0. for e in T.ex], float), dc=np.array([b4['dong_cung'][ix[e['idx']]] if e['idx'] in ix else 0. for e in T.ex], float), m4=np.array([im.get(e['idx'], 0.) for e in T.ex], float), cz=np.array(T.cz, float))
    print(f'  (b) có điểm: điền khuyết / đông cứng (M4) {co.mean():.0%} số bài, M4 {cm.mean():.0%}; điền khuyết của bậc thang (cz) 100%')
    V = View(T, X.oof, fold); nll = lambda Q: -np.log(np.clip(Q[np.arange(T.n), y], 1e-12, 1)); tb = lambda x: (B.W @ np.bincount(B.t, x)) / (B.W @ np.bincount(B.t)); c0 = None; hits = {}
    for k, v in SRC.items():
        m = fa & (v != 0); w = v.copy(); u = np.unique(t, return_inverse=True)[1]; w = w - (np.bincount(u, np.where(v != 0, v, 0)) / np.maximum(np.bincount(u, v != 0), 1))[u]; w[v == 0] = 0; V.z[k] = v / v.std(); V.z['c' + k] = w / w.std(); print(f'      {k}: AUC phe thô {100 * AUC(y[m] == 0, v[m]):.1f}, trừ TB chủ đề {100 * AUC(y[m] == 0, w[m]):.1f}')
    ROW = {'thầy hiện tại': NET6, '+ điền khuyết (dk)': (NET6[0], NET6[1] + ('cdk',)), '+ đông cứng (dc)': (NET6[0], NET6[1] + ('cdc',)), '+ M4': (NET6[0], NET6[1] + ('cm4',)), '+ cả ba': (NET6[0], NET6[1] + ('cdk', 'cdc', 'cm4')), '+ cz': (NET6[0], NET6[1] + ('ccz',))}
    for n, nets in ROW.items():
        P, Q = council_oof(V, y, fold, nets=nets); r = B.f1(P), tb(nll(Q)); c0 = c0 or r; h = r[1] - c0[1]; print(f'      {n:<22} NLL {r[1][0]:.3f} {h[0]:+.4f} [{np.percentile(h[1:], 2.5):+.4f}, {np.percentile(h[1:], 97.5):+.4f}]   F1 {r[0][0]:.2f} {fmt(r[0] - c0[0])[0]}   AUC phe {100 * AUC(y[fa] == 0, (Q[:, 0] / (Q[:, 0] + Q[:, 1]))[fa]):.1f}')
    # (c)
    if ds == 'zscsd':
        neg = np.array([bool(PHU.search(v)) for v in t]); P, Q = council_oof(V, y, fold); dQ = Q[:, 0] / (Q[:, 0] + Q[:, 1]); print(f'  (c) chủ đề dạng phủ định: {len(set(t[neg]))}/{len(set(t))} chủ đề')
        for n, m in (('dạng thuận', ~neg), ('dạng phủ định', neg)): b = Boot(y[m], t[m]); print(f'      {n:<15}{m.sum():>5} bài: thầy F1 {b.f1(P[m])[0]:.2f}, AUC phe {100 * AUC(y[m & fa] == 0, dQ[m & fa]):.1f}, đúng phe {right(P[m], y[m]):.1f}% | thật ủng hộ {100 * (y[m & fa] == 0).mean():.0f}%, thầy đoán ủng hộ {100 * (P[m & (P < 2)] == 0).mean():.0f}%')
