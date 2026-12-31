# -*- coding: utf-8 -*-
"""Ghép bước ĐỊNH HƯỚNG CHỦ ĐỀ lúc dự đoán vào học trò: phe trong cây (mạng quan hệ có sẵn của bậc thang) x hướng (bộ đếm ký tự tuyến tính, nhãn đưa về cùng chiều, học ở phần khác).
Học trò vẫn quyết định bài nào trung lập; bước này chỉ đổi phía. Trọng số học trên 4 phần train, chấm phần còn lại; dev dùng trọng số học trên cả train ngoài mẫu. KHÔNG đọc test.   py 10_ghep.py zscsd|stance"""
import re, sys, numpy as np
sys.path.insert(0, 'tools/g5_pretest'); from chung import *; from common import links, sig
from sklearn.feature_extraction.text import TfidfVectorizer; from sklearn.linear_model import LogisticRegression
ds = sys.argv[1]; X = L.Ladder(ds, L.load_dumps('results/bt_dump_sua', ds, False), False); T, D = X.T, X.V
MO = {'zscsd': r'反对|反感|讨厌|厌恶|排斥|不好|不应|不喜欢|不愿|质疑|没什么|抵制|不该|不支持|拒绝|不要|不用|不需要|不得|不允许|禁止|取消|消除|关停|打掉|不进|无用', 'stance': r"\b(?:not|no|never|none|without|stop|stops|ban|bans|banned|refuses?|fake|false|cannot|suspended|cancel\w*)\b|n't\b"}[ds]
CU = {'zscsd': r'反对|反感|讨厌|厌恶|排斥|不好|不应|不喜欢|不愿|质疑|没什么|抵制|不该|不支持|拒绝|不要|不用', 'stance': 'ㅎ'}[ds]
sgn = lambda S, rx: np.array([(-1) ** len(re.findall(rx, u, re.I)) for u in S.t]); cuoi = lambda S: [e['sents'][-1] for e in S.ex]
v = TfidfVectorizer(analyzer='char' if ds == 'zscsd' else 'word', ngram_range=(1, 3) if ds == 'zscsd' else (1, 2), sublinear_tf=True, min_df=2).fit(cuoi(T)); XT, XD = v.transform(cuoi(T)), v.transform(cuoi(D))
def huong(rx):
    s, sd = sgn(T, rx), sgn(D, rx); z = (T.y == 0) ^ (s < 0); C = T.y < 2; f = lambda i: LogisticRegression(C=1, class_weight='balanced', solver='liblinear').fit(XT[i], z[i]); o = np.zeros(T.n)
    for k in range(5): h = T.fold == k; o[h] = f(np.flatnonzero(~h & C)).decision_function(XT[h])
    a, b = L.center(o, T.t) * s, L.center(f(np.flatnonzero(C)).decision_function(XD), D.t) * sd; return a / a.std(), b / b.std()
def phe(S, r):
    """Phe mềm trong mỗi cây: đi từ gốc, cùng người giữ dấu, khác người nhân (1 - 2 P(khác phe)); rồi trung bình theo người, lặp 3 lần"""
    par, same = links(S); s = np.where(same, 1., 1 - 2 * r); c = np.ones(S.n); goc = np.arange(S.n); do = np.array([len(e['sents']) for e in S.ex])
    for i in np.argsort(do, kind='stable'):
        if par[i] >= 0: c[i] = s[i] * c[par[i]]; goc[i] = goc[par[i]]
    for _ in range(3):
        u = np.bincount(S.U, np.sign(c) * np.sqrt(np.abs(c)), minlength=S.nu) / np.maximum(np.bincount(S.U, minlength=S.nu), 1); c = .5 * c + .5 * u[S.U]
    return c, np.unique(goc, return_inverse=True)[1]
def gop(S, c, g, w, s): z = np.bincount(g, w * c * s) / np.sqrt(np.bincount(g, (w * c) ** 2) + 1e-6); return c * z[g]
rT = sig((X.oof['N2D', 'R'][1] + X.oof['N3D', 'R'][1]) / 2); rD = sig(np.mean([a[1] for a in X.dev['N2D', 'R']] + [a[1] for a in X.dev['N3D', 'R']], 0)); cT, gT = phe(T, rT); cD, gD = phe(D, rD)
st, sdv = ngoai_mau(ds, T), [E[b] for b, E in vong1(ds, D)['mem']]; BT, BD = Boot(T.y, T.t), Boot(D.y, D.t); W = lambda o: 1 - sm(o)[:, 2]; m_ = lambda o: (o[:, 0] - o[:, 1]) / (o[:, 0] - o[:, 1]).std(); czT, czD = [(lambda a: a / a.std())(L.center(S.cz, S.t)) for S in (T, D)]
print(f'### {L.NAME[ds]}: phe trong cây đúng (sau khi biết 1 bit/cây) train {100 * np.mean([max(np.mean((c > 0) == q), np.mean((c > 0) != q)) for u in set(gT) for h in [(gT == u) & (T.y < 2)] if h.sum() > 4 for c, q in [(cT[h], T.y[h] == 0)]]):.0f}%')
hm, hc = huong(MO), huong(CU); KH = {'chỉ học trò': [], '+ phe + học trò': ['s'], '+ phe + đếm chữ (danh sách cũ)': ['s', 'c'], '+ phe + đếm chữ (mở rộng)': ['s', 'm'], '+ phe + đếm chữ + điền khuyết': ['s', 'm', 'z'], 'TRẦN: biết hướng từng cây': ['o']}
def F(S, c, g, o, i, ks, z):
    w = W(o); tr = np.where(S.y == 0, 1., -1.) * (S.y < 2); src = dict(s=m_(o), c=hc[i], m=hm[i], z=z, o=tr); return np.stack([m_(o)] + [gop(S, c, g, w, src[k]) for k in ks], 1)
def do(o, d): p = o.argmax(1); return np.where(p == 2, 2, np.where(d >= 0, 0, 1))
R = {}
for n, ks in KH.items():
    fT = [F(T, cT, gT, o, 0, ks, czT) for o in st]; fD = [F(D, cD, gD, o, 1, ks, czD) for o in sdv]; C = T.y < 2; a, b, tt, td = [], [], [], []
    hoc = lambda m: LogisticRegression(C=1., fit_intercept=False).fit(np.concatenate([x[m & C] for x in fT]), np.concatenate([T.y[m & C] == 0] * len(fT)))
    M = [hoc(T.fold != k) for k in range(5)]; M_ = hoc(np.ones(T.n, bool))
    for o, x in zip(st, fT):
        d = np.zeros(T.n)
        for k in range(5): h = T.fold == k; d[h] = M[k].decision_function(x[h])
        a.append(BT.f1(do(o, d if ks else o[:, 0] - o[:, 1]))); tt.append(100 * np.mean((d > 0)[C] == (T.y[C] == 0)))
    for o, x in zip(sdv, fD): d = M_.decision_function(x); b.append(BD.f1(do(o, d if ks else o[:, 0] - o[:, 1]))); td.append(100 * np.mean((d > 0)[D.y < 2] == (D.y[D.y < 2] == 0)))
    R[n] = np.mean(a, 0), np.mean(b, 0); r0 = R['chỉ học trò']; print(f'   {n:32s} train ngoài mẫu F1 {R[n][0][0]:.2f} {fmt(R[n][0] - r0[0])[0]:24s} đúng phía {np.mean(tt):.1f} | dev F1 {R[n][1][0]:.2f} {fmt(R[n][1] - r0[1])[0]:24s} đúng phía {np.mean(td):.1f}   trọng số {np.round(M_.coef_[0], 2).tolist()}')
