# -*- coding: utf-8 -*-
"""Đường học theo số chủ đề; ghép túi từ; gộp 3 bản. Tham số: <dataset> — chỉ TRAIN + DEV. Diễn giải: docs/KET_QUA_E.txt."""
import os; ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace('\\','/')
import sys,json,collections; ds=sys.argv[1]; sys.argv=['x',ds]; sys.path[:0]=[ROOT+'/tools']; import numpy as np,scipy.sparse as sp,gp_dev as G,m4_data as M
from sklearn.feature_extraction.text import TfidfVectorizer; from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score as A
TR=json.load(open(M.find(M.CFG_ALL[ds]['files'][0]),encoding='utf-8')); DV=G.raw; N=G.N; e=(G.y<2).astype(int); tg=G.tg; ts=np.unique(tg); K=np.searchsorted(ts,tg); lg=lambda p:np.log(p.clip(1e-4,1-1e-4)/(1-p).clip(1e-4,1)); sg=lambda v:1/(1+np.exp(-v)); z=lambda v:(v-v.mean())/v.std()
def parent(D):
    nd={}; [nd.setdefault((x['target'],tuple(x['sentences'])),i) for i,x in enumerate(D)]; return np.array([nd.get((x['target'],tuple(x['sentences'][:-1])),-1) if len(x['sentences'])>1 else -1 for x in D])
pdv,pt=parent(DV),parent(TR); hard=(pdv>=0)&(e[pdv]==1); yt=np.array([int(x['label'])<2 for x in TR]).astype(int); seen=set(); keep=[]
for i,x in enumerate(TR):
    k=(tuple(x['sentences']),yt[i])
    if k not in seen: seen.add(k); keep.append(i)
keep=np.array(keep); part=lambda x,f:{'c':str(x['sentences'][-1]),'p':str(x['sentences'][-2]) if len(x['sentences'])>1 else '','o':' '.join(map(str,x['sentences'][:-2]))}[f]
Vs=[TfidfVectorizer(analyzer='char',ngram_range=(1,3),min_df=3,sublinear_tf=True) if ds=='zscsd' else TfidfVectorizer(ngram_range=(1,2),min_df=3,sublinear_tf=True) for _ in 'cpo']; X=sp.hstack([v.fit_transform([part(TR[i],f) for i in keep]) for v,f in zip(Vs,'cpo')]).tocsr(); D=sp.hstack([v.transform([part(x,f) for x in DV]) for v,f in zip(Vs,'cpo')]).tocsr(); yk=yt[keep]
ex=[dict(target=TR[i]['target'],sents=tuple(TR[i]['sentences'])) for i in range(len(TR))]; grp=M.topic_groups(ex); gk=np.array([grp[TR[i]['target']] for i in keep]); ug=np.unique(gk); rng=np.random.default_rng(0)
fit=lambda m:LogisticRegression(C=1.,max_iter=400,class_weight='balanced').fit(X[m],yk[m]).decision_function(D)
print(f'### {ds}: {len(ug)} nhóm chủ đề train')
print('  đường học (túi từ, AUC dev, TB 4 lần bốc): '+' | '.join(f"{int(100*q)}% chủ đề: {np.mean([100*A(e,fit(np.isin(gk,rng.permutation(ug)[:int(q*len(ug))]))) for _ in range(1 if q==1 else 4)]):.1f}" for q in(.125,.25,.5,1.)))
bow=fit(np.ones(len(yk),bool)); hk=(pt[keep]>=0)&(yt[pt[keep]]==1); hb=fit(hk); print(f"  bài có cha CÓ lập trường: học trên mọi bài AUC {100*A(e[hard],bow[hard]):.1f}, học RIÊNG nhóm này ({hk.sum()} bài) {100*A(e[hard],hb[hard]):.1f}")
B=G.Boot(G.y,tg); P0=G.P1; Pm=[np.mean(P0,0)]*3; sysf=lambda ps:np.mean([B.f1(p) for p in (setattr(G,'P1',ps),G.run(G.EO,G.S1,G.one))[1]],0); F0=sysf(P0); zp=lambda v:sg(.8*v)
bs=[np.concatenate([np.where(K==k)[0] for k in rng.integers(0,len(ts),len(ts))]) for _ in range(400)]; au=lambda ps,i=slice(None):np.mean([100*A(e[i],p[i]) for p in ps]); a0=np.array([au(P0,i) for i in bs])
C={'E, 1 bản (hiện tại)':P0,'E, gộp 3 bản':Pm,'chỉ túi từ':[zp(z(bow))]*3}
for w in(.25,.5,1.): C[f'E 1 bản + {w}·túi từ']=[zp(z(lg(p))+w*z(bow)) for p in P0]
C['E gộp 3 bản + 0.5·túi từ']=[zp(z(lg(Pm[0]))+.5*z(bow))]*3
for n,ps in C.items(): F=sysf(ps); d=np.array([au(ps,i) for i in bs])-a0; print(f"  {n:<30} AUC {au(ps):.2f} (Δ [{np.percentile(d,2.5):+.2f}, {np.percentile(d,97.5):+.2f}]) | cha có LT {au([p[hard] for p in ps]) if False else np.mean([100*A(e[hard],p[hard]) for p in ps]):.1f} | hệ {F[0]:.2f}, Δ {G.fmt(F-F0)[0]}")
