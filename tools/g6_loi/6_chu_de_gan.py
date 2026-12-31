# -*- coding: utf-8 -*-
"""Chủ đề dev có chủ đề train nào cùng nội dung không? Đo bằng TF-IDF ký tự trên tên chủ đề và trên lời bình luận. Không đọc test."""
import sys, collections, numpy as np
sys.path.insert(0, 'tools'); import bt_local as L
from sklearn.feature_extraction.text import TfidfVectorizer
T, D = L.Split('zscsd', 'train'), L.Split('zscsd', 'dev')
def gom(S):
    c = collections.OrderedDict()
    for e in S.ex: c.setdefault(e['target'], set()).update(e['sents'])
    return c
A, B = gom(T), gom(D); sa = set().union(*A.values()); sb = set().union(*B.values()); print('câu dev trùng nguyên văn câu train:', len(sa & sb), '/', len(sb))
ta, tb = list(A), list(B)
def sim(x, y, **k): v = TfidfVectorizer(analyzer='char', ngram_range=(2, 3), sublinear_tf=True, **k).fit(x + y); return (v.transform(y) @ v.transform(x).T).toarray()
s1 = sim(ta, tb); s2 = sim(['\n'.join(A[t]) for t in ta], ['\n'.join(B[t]) for t in tb], min_df=2)
for i, t in enumerate(tb):
    a, b = np.argsort(-s1[i])[:2], np.argsort(-s2[i])[:3]; print(f'{t[:26]:28s} | tên: ' + ', '.join(f'{ta[j][:16]} {s1[i, j]:.2f}' for j in a) + ' | lời: ' + ', '.join(f'{ta[j][:16]} {s2[i, j]:.2f}' for j in b))
