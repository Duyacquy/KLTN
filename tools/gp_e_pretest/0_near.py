# -*- coding: utf-8 -*-
"""Chủ đề gần nhất trong train: có đủ chủ đề CÙNG LĨNH VỰC để "đổi chủ đề, giữ bình luận" không? — chỉ TRAIN + DEV. Diễn giải: docs/KET_QUA_E.txt."""
import os; ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace('\\','/')
import sys,collections; sys.path[:0]=[ROOT+'/tools/nbgen']; import m4_data as M,numpy as np; from sklearn.feature_extraction.text import TfidfVectorizer
for ds in('zscsd','stance'):
    ex=M.pick_phrasing(M.load_split(ds,'train')); by=collections.defaultdict(list); [by[e['target']].append(e['child']) for e in ex]; ts=list(by); v=TfidfVectorizer(analyzer='char',ngram_range=(1,3),sublinear_tf=True,min_df=2) if ds=='zscsd' else TfidfVectorizer(stop_words='english',sublinear_tf=True,min_df=2)
    X=v.fit_transform([t+' '+' '.join(by[t]) for t in ts]); C=(X@X.T).toarray(); np.fill_diagonal(C,-1); o=C.argsort(1)[:,::-1]; print('##',ds,len(ts),'chủ đề; độ giống với chủ đề gần nhất: trung vị %.2f'%np.median(C.max(1)))
    for i in range(0,len(ts),max(1,len(ts)//9)): print('  ',ts[i][:60],' -> ',' | '.join(ts[j][:50] for j in o[i][:3]))
