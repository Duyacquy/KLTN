# -*- coding: utf-8 -*-
"""CẢI TIẾN CÔNG BẰNG, phép thử 8: thêm LƯỢT trong cùng chủ đề có giúp chủ đề MỚI không? TRAIN NGOÀI MẪU, không dev, không test.
  python -X utf8 tools/g3_pretest/8_curve.py zscsd|stance      (dưới 1 phút mỗi bộ, chạy song song được)
Mô hình thay thế rẻ: túi từ (bài + bài cha) + hồi quy logistic, KHÔNG phải PLM -> chỉ gợi ý chiều hướng. Học 4 phần, chấm phần còn lại, TB 5 lần bốc.
  nửa số lượt     mọi chủ đề, mỗi chủ đề bốc một nửa số lượt        nửa số chủ đề   một nửa chủ đề, đủ lượt        đủ   tất cả
  gương (chỉ ZS)  đủ + mọi cách phát biểu khác của cùng hội thoại (nhãn thật), thêm đặc trưng "chủ đề dạng phủ định"; so với đủ + cùng đặc trưng đó"""
import os, re, sys
import numpy as np
ds = sys.argv[1]; sys.argv = sys.argv[:1]; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R, os.path.join(R, 'g2_pretest')]
from common import *                                               # noqa: E402,F403
from sklearn.feature_extraction.text import TfidfVectorizer        # noqa: E402
from sklearn.linear_model import LogisticRegression as LR          # noqa: E402
from sklearn.metrics import roc_auc_score as AUC                   # noqa: E402
import scipy.sparse as sp                                          # noqa: E402
T = L.Split(ds, 'train'); y, fold, t = T.y, T.fold, T.t; M = np.mean; zh = ds == 'zscsd'; fa = y < 2
vec = lambda **k: TfidfVectorizer(min_df=3, sublinear_tf=True, max_features=40000, **(dict(analyzer='char', ngram_range=(1, 2)) if zh else dict(ngram_range=(1, 2))), **k)
sx = lambda ex: ([e['sents'][-1] for e in ex], [e['sents'][-2] if len(e['sents']) > 1 else '' for e in ex]); a, b = sx(T.ex); v1, v2 = vec().fit(a), vec().fit(b); Z = sp.hstack([v1.transform(a), v2.transform(b)]).tocsr()
def cham(pick, Z=Z, y=y, extra=None):                               # pick(k, rng) -> chỉ số được học; AUC trong từng phần rồi TB theo số bài
    r = []
    for s in range(5):
        rng = np.random.default_rng(s); A = [[], []]; w = [[], []]
        for k in range(5):
            tr = pick(k, rng); te = np.flatnonzero(fold == k); X_, y_ = Z[tr], y[tr]
            if extra is not None: q = extra[2] != k; X_, y_ = sp.vstack([X_, extra[0][q]]), np.r_[y_, extra[1][q]]
            for i, (lab, m, u) in enumerate(((y_ < 2, np.ones(len(y_), bool), te), (y_ == 0, y_ < 2, te[fa[te]]))): A[i].append(AUC(fa[u] if i == 0 else y[u] == 0, LR(C=1., max_iter=300).fit(X_[m], lab[m]).decision_function(Z[u]))); w[i].append(len(u))
        r.append([100 * np.average(A[i], weights=w[i]) for i in (0, 1)])
        if pick is du: break
    return M(r, 0), np.std(r, 0)
du = lambda k, rng: np.flatnonzero(fold != k)
def nua_luot(k, rng): return np.concatenate([rng.permutation(np.flatnonzero(t == c))[:max(1, (t == c).sum() // 2)] for c in np.unique(t[fold != k])])
def nua_chu_de(k, rng): c = np.unique(t[fold != k]); return np.flatnonzero(np.isin(t, rng.permutation(c)[:len(c) // 2]))
print(f'\n### {L.NAME[ds]}   (AUC ngoài mẫu: "có lập trường?" / "phe nào?")')
for n, f in (('nửa số chủ đề', nua_chu_de), ('nửa số lượt', nua_luot), ('đủ', du)): m, s = cham(f); print(f'  {n:<16}{m[0]:.1f} ± {s[0]:.1f}   {m[1]:.1f} ± {s[1]:.1f}')
if zh:
    P = re.compile(r'反对|反感|讨厌|厌恶|排斥|不好|不应|不喜欢|不愿|质疑|没什么|抵制|不该|不支持|拒绝|不要|不是|不用|不想|不可'); sg = lambda ts: np.array([-1. if P.search(c) else 1. for c in ts])
    F = L.M.load_split(ds, 'train'); g = L.M.topic_groups(F); gf = {g[c]: k for c, k in zip(t, fold)}; giu = set(t); them = [e for e in F if e['target'] not in giu]; aa, bb = sx(them)
    kep = lambda Q, s: sp.hstack([Q, sp.diags(s) @ Q]).tocsr(); Z2 = kep(Z, sg(t)); E = (kep(sp.hstack([v1.transform(aa), v2.transform(bb)]).tocsr(), sg([e['target'] for e in them])), np.array([e['y'] for e in them]), np.array([gf[g[e['target']]] for e in them]))
    for n, x in (('đủ + dấu chủ đề', None), (f'  + gương ({len(them)})', E)): m, s = cham(du, Z2, y, x); print(f'  {n:<16}{m[0]:.1f}         {m[1]:.1f}')
