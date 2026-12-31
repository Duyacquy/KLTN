# -*- coding: utf-8 -*-
"""Bản TỰ ĐỘNG của nối chủ đề: học phe từ mọi chủ đề train khác phần, chủ đề càng gần càng nặng; đưa nhãn về cùng chiều bằng đếm chữ phủ định trong tên chủ đề.
Chấm trên train (bỏ cả phần chứa chủ đề) và dev. Không đọc test. Dùng: py 8_tu_dong.py  -> bảng AUC phe và % chủ đề đúng hướng."""
import re, sys, collections, numpy as np
sys.path.insert(0, 'tools/g5_pretest'); from chung import *
from sklearn.feature_extraction.text import TfidfVectorizer; from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score
PHU = re.compile(r'反对|反感|讨厌|厌恶|排斥|不好|不应|不喜欢|不愿|质疑|没什么|抵制|不该|不支持|拒绝|不要|不用|不需要|不得|不允许|禁止|取消|消除|关停|打掉|不进|无用')
T, D = L.Split('zscsd', 'train'), L.Split('zscsd', 'dev')
def goi(S): t = np.array([e['target'] for e in S.ex]); y = np.array(S.y); dep = np.array([len(e['sents']) - 1 for e in S.ex]); return dict(S=S, t=t, y=y, C=y < 2, dep=dep, x=[e['sents'][-1] for e in S.ex], full=[e['sents'] for e in S.ex], sg=np.array([(-1) ** len(PHU.findall(u)) for u in t]))
A, B = goi(T), goi(D); A['f'] = np.array(T.fold)
V = TfidfVectorizer(analyzer='char', ngram_range=(1, 3), sublinear_tf=True, min_df=2).fit(A['x']); XA, XB = V.transform(A['x']), V.transform(B['x'])
def gom(S): c = collections.OrderedDict(); [c.setdefault(u, set()).update(s) for u, s in zip(S['t'], S['full'])]; return c
W = TfidfVectorizer(analyzer='char', ngram_range=(2, 3), sublinear_tf=True, min_df=2); ga, gb = gom(A), gom(B); ua, ub = list(ga), list(gb); W.fit(['\n'.join(v) for v in ga.values()])
doc = lambda G: W.transform([(u + '\n') * 1 + '\n'.join(v) for u, v in G.items()]); SA = (doc(ga) @ doc(ga).T).toarray(); SB = (doc(gb) @ doc(ga).T).toarray()
ia = {u: i for i, u in enumerate(ua)}; col = np.array([ia[u] for u in A['t']]); fo = np.array([A['f'][A['t'] == u][0] for u in ua])
def diem(sim, ok, X, tau, dau=True):
    """Một chủ đề: sim tới từng chủ đề train, ok = chủ đề train được dùng"""
    s = np.where(ok, sim, -9); w = np.exp((s - s.max()) / tau)[col] * ok[col] * A['C']; i = np.flatnonzero(w > 1e-4); z = (A['y'][i] == 0) ^ ((A['sg'][i] < 0) & dau)
    if len(set(z)) < 2: return np.zeros(X.shape[0])
    p = np.sum(w[i] * z) / w[i].sum(); ww = w[i] * np.where(z, .5 / max(p, .05), .5 / max(1 - p, .05)); return LogisticRegression(C=10, max_iter=300).fit(XA[i], z, sample_weight=ww).decision_function(X)
def chay(tau, dau=True):
    oa, ob = np.zeros(T.n), np.zeros(D.n)
    for i, u in enumerate(ua): h = A['t'] == u; oa[h] = diem(SA[i], fo != fo[i], XA[h], tau, dau) * (A['sg'][h] if dau else 1)
    for i, u in enumerate(ub): h = B['t'] == u; ob[h] = diem(SB[i], np.ones(len(ua), bool), XB[h], tau, dau) * (B['sg'][h] if dau else 1)
    return oa, ob
near = {'train': {u: SA[i][fo != fo[i]].max() for i, u in enumerate(ua)}, 'dev': {u: SB[i].max() for i, u in enumerate(ub)}}
def bang(o, S, nr):
    r = []
    for u in dict.fromkeys(S['t']):
        h = np.flatnonzero((S['t'] == u) & S['C']); z = np.where(S['y'][h] == 0, 1, -1)
        if len(set(z)) == 2: q = o[h] - o[S['t'] == u].mean(); r.append((nr[u], roc_auc_score(z > 0, o[h]), np.sum(z * q) > 0))
    return np.array(r, float)
if __name__ == '__main__':
    from concurrent.futures import ThreadPoolExecutor
    cau = [(t, d) for t in (.005, .02, .05, 9) for d in (True, False)]
    with ThreadPoolExecutor(4) as ex: KQ = list(ex.map(lambda c: chay(*c), cau))
    print('chủ đề gần nhất: phân vị 25/50/75 độ giống: train', np.percentile(list(near['train'].values()), [25, 50, 75]).round(3), 'dev', np.percentile(list(near['dev'].values()), [25, 50, 75]).round(3))
    print('AUC phe TB (và % chủ đề đúng hướng) theo nhóm: chủ đề CÓ họ hàng gần (1/3 gần nhất) | còn lại')
    for (tau, d), (oa, ob) in zip(cau, KQ):
        out = []
        for o, S, k in ((oa, A, 'train'), (ob, B, 'dev')): r = bang(o, S, near[k]); c = np.percentile(list(near[k].values()), 67); g1, g2 = r[r[:, 0] >= c], r[r[:, 0] < c]; out.append(f'{k}: {100 * g1[:, 1].mean():.1f} ({100 * g1[:, 2].mean():.0f}%, n={len(g1)}) | {100 * g2[:, 1].mean():.1f} ({100 * g2[:, 2].mean():.0f}%, n={len(g2)})')
        print(f'  tau {tau:<5} {"đưa về cùng chiều" if d else "không xét chiều  "}  ' + '   '.join(out))
