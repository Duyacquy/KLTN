# -*- coding: utf-8 -*-
"""Co mức chung của chủ đề; học xếp hạng giữa các bài cùng hoàn cảnh. Tham số: <dataset> — chỉ TRAIN + DEV. Diễn giải: docs/KET_QUA_E.txt."""
import os; ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace('\\','/')
# (a) co mức chung của từng chủ đề trong điểm E ; (b) học XẾP HẠNG giữa các bài cùng hoàn cảnh (thay cho / cộng với loss từng bài), mô hình thay thế = túi từ
import sys,json,collections; ds=sys.argv[1]; sys.argv=['x',ds]; sys.path[:0]=[ROOT+'/tools']; import numpy as np,scipy.sparse as sp,gp_dev as G,m4_data as M
from sklearn.feature_extraction.text import TfidfVectorizer; from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score as A
TR=json.load(open(M.find(M.CFG_ALL[ds]['files'][0]),encoding='utf-8')); DV=G.raw; NM=G.NAMES; N=G.N; e=(G.y<2).astype(int); tg=G.tg; lg=lambda p:np.log(p.clip(1e-4,1-1e-4)/(1-p).clip(1e-4,1)); sg=lambda v:1/(1+np.exp(-v)); ts=np.unique(tg); K=np.searchsorted(ts,tg)
def parent(D):
    nd={}; [nd.setdefault((x['target'],tuple(x['sentences'])),i) for i,x in enumerate(D)]; return np.array([nd.get((x['target'],tuple(x['sentences'][:-1])),-1) if len(x['sentences'])>1 else -1 for x in D])
pd_=parent(DV); hard=(pd_>=0)&(e[pd_]==1)
def within(p): 
    r=[(A(e[K==k],p[K==k]),min(e[K==k].sum(),(1-e[K==k]).sum())) for k in range(len(ts)) if min(e[K==k].sum(),(1-e[K==k]).sum())>=5]; return np.average([a for a,_ in r],weights=[w for _,w in r])
show=lambda ps:f"AUC {np.mean([100*A(e,p) for p in ps]):.2f} | trong chủ đề {100*np.mean([within(p) for p in ps]):.2f} | cha có lập trường {np.mean([100*A(e[hard],p[hard]) for p in ps]):.2f}"
B=G.Boot(G.y,tg); P0=G.P1; F0=np.mean([B.f1(p) for p in G.run(G.EO,G.S1,G.one)],0)
def system(ps): G.P1=ps; F=np.mean([B.f1(p) for p in G.run(G.EO,G.S1,G.one)],0); G.P1=P0; return f"hệ {F[0]:.2f}, Δ {G.fmt(F-F0)[0]}"
print(f'### {ds}\n  E hiện tại: {show(P0)} | hệ {F0[0]:.2f}')
def shrink(p,al): v=lg(p); m=(np.bincount(K,v)/np.bincount(K)); return sg(v-al*(m-m.mean())[K])
for al in(.5,1.): q=[shrink(p,al) for p in P0]; print(f'  (a) co {al:.1f} mức chung chủ đề: {show(q)} | {system(q)}')
q=[]                                             # α chọn chéo
for p in P0:
    c={al:shrink(p,al) for al in(0,.25,.5,.75,1.)}; o=np.zeros(N)
    for k in range(5): a=G.fo!=k; b=max(c,key=lambda al:A(e[a],c[al][a])); o[~a]=c[b][~a]
    q.append(o)
print(f'  (a) α chọn chéo trên dev:     {show(q)} | {system(q)}')
# ---- (b)
yt=np.array([int(x['label'])<2 for x in TR]).astype(int); pt=parent(TR); seen=set(); keep=[]
for i,x in enumerate(TR):
    k=(tuple(x['sentences']),yt[i])
    if k not in seen: seen.add(k); keep.append(i)
keep=np.array(keep); fld=lambda D,f:[{'c':str(x['sentences'][-1]),'p':str(x['sentences'][-2]) if len(x['sentences'])>1 else '','o':' '.join(map(str,x['sentences'][:-2]))}[f] for x in D]; X,Dv=[],[]
for f in 'cpo':
    v=TfidfVectorizer(analyzer='char',ngram_range=(1,3),min_df=3,sublinear_tf=True) if ds=='zscsd' else TfidfVectorizer(ngram_range=(1,2),min_df=3,sublinear_tf=True); X.append(v.fit_transform([fld(TR,f)[i] for i in keep] if False else np.array(fld(TR,f),dtype=object)[keep])); Dv.append(v.transform(fld(DV,f)))
X,Dv=sp.hstack(X).tocsr(),sp.hstack(Dv).tocsr(); yk=yt[keep]; st=np.where(pt[keep]<0,2,yt[pt[keep]]); tk=np.array([TR[i]['target'] for i in keep]); rng=np.random.default_rng(0)
def pairs(gr,per=3):
    d=collections.defaultdict(lambda:([],[])); [d[g][y].append(i) for i,(g,y) in enumerate(zip(gr,yk))]; a,b=[],[]
    for n0,n1 in d.values():
        if n0 and n1:
            for i in n0: j=rng.choice(n1,min(per,len(n1)),replace=False); a+=list(j); b+=[i]*len(j)
    return np.array(a),np.array(b)
W=np.where(yk==1,len(yk)/(2*yk.sum()),len(yk)/(2*(1-yk).sum()))
def fit(Xs,ys,ws,C): return LogisticRegression(C=C,max_iter=400,fit_intercept=True).fit(Xs,ys,sample_weight=ws).decision_function(Dv)
base=fit(X,yk,W,1.); R={'loss từng bài (mốc)':base}
for n,g in (('cặp bất kỳ',np.zeros(len(yk))),('cặp cùng chủ đề',tk),('cặp cùng chủ đề + cùng tình trạng cha',[f'{a}|{b}' for a,b in zip(tk,st)])):
    a,b=pairs(g); D=X[a]-X[b]; s=rng.choice([1,-1],len(a)); D=sp.diags(s.astype(float))@D; w=np.full(len(a),len(yk)/len(a)); R[f'chỉ xếp hạng: {n} ({len(a)} cặp)']=fit(D.tocsr(),(s>0).astype(int),w,1.); R[f'từng bài + xếp hạng: {n}']=fit(sp.vstack([X,D]).tocsr(),np.r_[yk,(s>0).astype(int)],np.r_[W,w],1.)
bs=[np.concatenate([np.where(K==k)[0] for k in rng.integers(0,len(ts),len(ts))]) for _ in range(500)]
for n,p in R.items():
    d=[100*(A(e[i],p[i])-A(e[i],base[i])) for i in bs]; dh=[100*(A(e[i][hard[i]],p[i][hard[i]])-A(e[i][hard[i]],base[i][hard[i]])) for i in bs]; print(f"  (b) {n:<64} {show([p])} | Δ AUC [{np.percentile(d,2.5):+.2f}, {np.percentile(d,97.5):+.2f}], Δ khi cha có lập trường [{np.percentile(dh,2.5):+.2f}, {np.percentile(dh,97.5):+.2f}]")
