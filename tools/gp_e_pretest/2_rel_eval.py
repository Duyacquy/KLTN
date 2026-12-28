# -*- coding: utf-8 -*-
"""Độ liên quan / độ mạnh điền khuyết / độ dài có thêm gì cho E? Tham số: <dataset> — chỉ TRAIN + DEV. Diễn giải: docs/KET_QUA_E.txt."""
import os; ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace('\\','/')
import sys; ds=sys.argv[1]; sys.argv=['x',ds]; sys.path[:0]=[ROOT+'/tools']; import glob,numpy as np,gp_dev as G; from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score as A
y,tg,N=G.y,G.tg,G.N; e=(y<2).astype(int); r=np.array(G.J(f'results/gp_dump/rel_dev_{ds}.json')['r'])
R=G.center(r,tg)[0]; Zs=np.abs(G.CZ); lg=lambda p:np.log(p.clip(1e-4,1-1e-4)/(1-p).clip(1e-4,1)); L=np.log([1+len(str(x['sentences'][-1])) for x in G.raw]); L=(L-L.mean())/L.std()
print(f'### {ds} | riêng r: AUC {100*A(e,R):.1f} ; |điền khuyết| {100*A(e,Zs):.1f} ; độ dài {100*A(e,L):.1f}')
B=G.Boot(y,tg); F0=np.mean([B.f1(p) for p in G.run(G.EO,G.S1,G.one)],0); P0=G.P1; print(f'  E hiện tại: AUC {np.mean([100*A(e,p) for p in P0]):.2f}, hệ {F0[0]:.2f}')
for n,X in(('E hiệu chỉnh lại (đối chứng)',[]),('E + r',[R]),('E + |điền khuyết|',[Zs]),('E + độ dài',[L]),('E + cả ba',[R,Zs,L])):
    Q=[]
    for p in P0:
        F=np.stack([lg(p)]+X,1); q=np.zeros(N)
        for k in range(5): a=G.fo!=k; q[~a]=LogisticRegression(C=1.,class_weight='balanced').fit(F[a],e[a]).predict_proba(F[~a])[:,1]
        Q.append(q)
    G.P1=Q; F=np.mean([B.f1(p) for p in G.run(G.EO,G.S1,G.one)],0); print(f'  {n:<30} AUC {np.mean([100*A(e,p) for p in Q]):.2f} | hệ {F[0]:.2f}, Δ {G.fmt(F-F0)[0]}')
