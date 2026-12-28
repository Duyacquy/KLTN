# -*- coding: utf-8 -*-
"""MỔ XẺ MODULE (2b): hai đối chứng cho 2_behave.py — chỉ DEV.
  (i) SITPCL nhất quán hơn vì HIỂU người nói, hay chỉ vì đoán cả chủ đề về một phía?  -> so với hai người BẤT KỲ cùng chủ đề.
  (ii) Tách câu hỏi "có lập trường?" khỏi softmax 3 lớp có ích không?  -> Stance-base (3 lớp) và M1 v2 'tgt+par' (2 lớp) đọc CÙNG đầu vào: chủ đề + bài + cha."""
import collections, os, sys, numpy as np
from sklearn.metrics import roc_auc_score
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace('\\', '/') + '/'; sys.path[:0] = [R + 'tools']; ds = sys.argv[1]
import gp_dev as G
y, t, fa = G.y, G.tg, G.y < 2; k = np.unique(t, return_inverse=True)[1]; cen = lambda v: v - (np.bincount(k, v) / np.bincount(k))[k]; sh = lambda v: 100 * (1 - cen(v).var() / v.var())
I = [np.flatnonzero((t == q) & fa) for q in np.unique(t)]; pr = lambda same: [(a, b) for J in I for i, a in enumerate(J) for b in J[i + 1:] if (G.U[a] == G.U[b]) == same]
A, C = np.array(pr(True)), np.array(pr(False)); print(f"\n### {ds} dev  (i) % đoán NGƯỢC hướng nhau: cùng người / hai người bất kỳ cùng chủ đề; thật {100*np.mean(y[A[:,0]]!=y[A[:,1]]):.1f} / {100*np.mean(y[C[:,0]]!=y[C[:,1]]):.1f}")
for n, fs in G.base.items():
    r = []
    for f in fs: P = np.array([v['P'] for v in G.J(f)['dev']]); s = P[:, 0] > P[:, 1]; r.append([100 * np.mean(s[Z[:, 0]] != s[Z[:, 1]]) for Z in (A, C)])
    r = np.mean(r, 0); print(f'  {n:14} {r[0]:5.1f} / {r[1]:5.1f}   -> giảm {100 * (1 - r[0] / r[1]):.0f}% so với may rủi trong chủ đề')
S = {n: [1 - np.array([v['P'][2] for v in G.J(f)['dev']]) for f in fs] for n, fs in G.base.items()}; S.update({f'M1v2 {v}': G.presence(v) for v in G.m1['prob'] and sorted({q.split('|')[0] for q in G.m1['prob']})})
rng = np.random.default_rng(0); BT = [np.concatenate([J[i] for i in rng.integers(0, len(J), len(J))]) for J in [[np.flatnonzero(t == q) for q in np.unique(t)]] for _ in range(1000)]; au = lambda n, b=slice(None): np.mean([100 * roc_auc_score(fa[b], p[b]) for p in S[n]])
print(f'  (ii) AUC "có lập trường" | % phương sai nằm giữa các chủ đề (thật {sh((y == 2) * 1.):.1f})')
for n in S: print(f'  {n:14} {au(n):5.1f} | {np.mean([sh(p) for p in S[n]]):5.1f}')
v = [au('M1v2 tgt+par', b) - au('Stance-base', b) for b in BT]; print(f"  2 lớp − 3 lớp, cùng đầu vào: {au('M1v2 tgt+par') - au('Stance-base'):+.1f} [{np.percentile(v, 2.5):+.1f}, {np.percentile(v, 97.5):+.1f}]")
