# -*- coding: utf-8 -*-
"""MỔ XẺ MODULE (5): quan hệ cùng / khác phe có nằm trong vector mã hoá RIÊNG từng lượt (kiểu LRKF, SITPCL) không, nếu được DẠY trực tiếp?
Hồi quy logistic trên đặc trưng PLM đóng băng (4_feat.py), học trên train, đo AUC trên dev. So với M2 (đọc CHUNG hai câu, có tinh chỉnh). Không đọc test.
  python -X utf8 tools/modules/7_probe.py zscsd|stance <thư mục đặc trưng>"""
import glob, json, os, sys, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace('\\', '/') + '/'; ds, S = sys.argv[1:3]
fs = sorted(glob.glob(f'{S}/feat_{ds}_*.npy')); V = np.concatenate([np.load(f) for f in fs]); K = [tuple(k) for f in fs for k in json.load(open(f.replace('feat_', 'key_').replace('.npy', '.json'), encoding='utf-8'))]; ix = {k: i for i, k in enumerate(K)}; tt = {k[0] for k in K}
V = (V - V.mean(0)) / (V.std(0) + 1e-6); w, Q = np.linalg.eigh(V.T @ V / len(V)); V = V @ Q[:, -128:]; V /= V.std(); NM = lambda x: tuple(map(str, x.get('raw_usernames') or x['speakers']))
def pairs(sp):
    X = [x for x in json.load(open(R + {'zscsd': 'data/ZS-CSD/{}_data.json', 'stance': 'data/Stanceosaurus_reconstructed_dialogues/{}_conversations.json'}[ds].format(sp), encoding='utf-8')) if x['target'] in tt]; lab = {(x['target'], tuple(x['sentences']), NM(x)): int(x['label']) for x in X}; O = []
    for x in X:
        u = NM(x); b = lab.get((x['target'], tuple(x['sentences'][:-1]), u[:-1])) if len(u) > 1 and u[-1] != u[-2] else None
        if b is not None and b < 2 and int(x['label']) < 2: O.append((ix[(x['target'], x['sentences'][-2], str(x['speakers'][-2]))], ix[(x['target'], x['sentences'][-1], str(x['speakers'][-1]))], int(b != int(x['label'])), x['target'], (x['sentences'][-2], x['sentences'][-1])))
    return O
tr, dv = pairs('train'), pairs('dev'); seen = {}; tr = [seen.setdefault((o[4], o[2]), o) for o in tr if (o[4], o[2]) not in seen]; A = lambda O, j: np.array([o[j] for o in O]); y, yd, t = A(tr, 2), A(dv, 2), A(dv, 3)
def feats(O, k):
    p, c = V[A(O, 0)], V[A(O, 1)]; return {'chỉ câu trả lời': c, 'cả hai, ghép + tích + hiệu': np.concatenate([p, c, p * c, np.abs(p - c)], 1)}[k]
rng = np.random.default_rng(0); G = [np.flatnonzero(t == q) for q in np.unique(t)]; print(f'\n### {ds}: {len(tr)} cặp train (bỏ trùng), {len(dv)} cặp dev, {100 * yd.mean():.0f}% khác phe | AUC khác phe trên dev [95% theo chủ đề]')
for k in ('chỉ câu trả lời', 'cả hai, ghép + tích + hiệu'):
    m = LogisticRegression(C=.003, max_iter=2000, class_weight='balanced').fit(feats(tr, k), y); s = m.decision_function(feats(dv, k)); b = [roc_auc_score(yd[i], s[i]) for i in (np.concatenate([G[j] for j in rng.integers(0, len(G), len(G))]) for _ in range(1000)) if 0 < yd[i].mean() < 1]
    print(f'  vector riêng, được dạy trực tiếp ({k:28}) {100 * roc_auc_score(yd, s):.1f} [{100 * np.percentile(b, 2.5):.1f}, {100 * np.percentile(b, 97.5):.1f}]')
