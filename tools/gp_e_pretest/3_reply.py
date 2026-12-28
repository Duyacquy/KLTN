# -*- coding: utf-8 -*-
"""Câu trả lời dành cho bình luận có thêm thông tin không? Tham số: <dataset> — chỉ TRAIN + DEV. Diễn giải: docs/KET_QUA_E.txt."""
import os; ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace('\\','/')
# Các câu TRẢ LỜI cho bình luận có mang thông tin "có lập trường" không? (học trên train, chấm dev; + LR trên dev với E)
import sys,json,collections; ds=sys.argv[1]; sys.argv=['x',ds]; sys.path[:0]=[ROOT+'/tools']; import numpy as np,scipy.sparse as sp,gp_dev as G,m4_data as M
from sklearn.feature_extraction.text import TfidfVectorizer; from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score as A
TR=json.load(open(M.find(M.CFG_ALL[ds]['files'][0]),encoding='utf-8')); DV=G.raw; NM=G.NAMES
def prep(D):
    k=lambda x,j=None:(x['target'],tuple(x['sentences'][:j])); R=collections.defaultdict(dict)
    for i,x in enumerate(D):
        s=x['sentences']
        for j in range(1,len(s)): R[(x['target'],tuple(s[:j]))].setdefault((str(s[j]),NM(x)[j]),i if j==len(s)-1 else -1)     # câu trả lời trực tiếp = lượt kế tiếp trong mọi đường đi qua bài này
    out=[]
    for x in D:
        s=[str(v) for v in x['sentences']]; r=R.get((x['target'],tuple(x['sentences'])),{}); out.append(dict(c=s[-1],p=s[-2] if len(s)>1 else '',o=' '.join(s[:-2]),r=' ¦ '.join(t for t,_ in r),nr=len(r),kids=[v for v in r.values() if v>=0],back=any(u==(NM(x)[-2] if len(s)>1 else None) for _,u in r)))
    return out
tr,dv=prep(TR),prep(DV); yt=np.array([int(x['label'])<2 for x in TR]).astype(int); e=(G.y<2).astype(int); seen=set(); keep=[]
for i,x in enumerate(TR):                       # bỏ bản soi gương
    q=(tuple(x['sentences']),yt[i]); 
    if q not in seen: seen.add(q); keep.append(i)
keep=np.array(keep); V={}
for f in 'cpor':
    v=TfidfVectorizer(analyzer='char',ngram_range=(1,3),min_df=3,sublinear_tf=True) if ds=='zscsd' else TfidfVectorizer(ngram_range=(1,2),min_df=3,sublinear_tf=True); V[f]=(v.fit_transform([tr[i][f] for i in keep]),v.transform([d[f] for d in dv]))
num=lambda L:np.array([[np.log1p(d['nr']),d['nr']>0,d['back']] for d in L],float); V['n']=(sp.csr_matrix(num([tr[i] for i in keep])),sp.csr_matrix(num(dv)))
nr=np.array([d['nr'] for d in dv]); print(f"### {ds}: dev {100*(nr>0).mean():.0f}% bài có người trả lời (train {100*np.mean([d['nr']>0 for d in tr]):.0f}%) | % có lập trường: không ai trả lời {100*e[nr==0].mean():.1f}, 1 trả lời {100*e[nr==1].mean():.1f}, ≥2 trả lời {100*e[nr>1].mean():.1f}")
P={}
for n,fs in (('bình luận','c'),('+ cha','cp'),('+ cha + cũ hơn','cpo'),('+ cha + cũ hơn + SỐ trả lời','cpon'),('+ cha + cũ hơn + CHỮ + số trả lời','cporn')):
    X=sp.hstack([V[f][0] for f in fs]).tocsr(); D=sp.hstack([V[f][1] for f in fs]).tocsr(); P[n]=LogisticRegression(C=1.,max_iter=500,class_weight='balanced').fit(X,yt[keep]).predict_proba(D)[:,1]; print(f"  túi từ {n:<38} AUC dev {100*A(e,P[n]):.1f} | bài có trả lời {100*A(e[nr>0],P[n][nr>0]):.1f}, không {100*A(e[nr==0],P[n][nr==0]):.1f}")
lg=lambda p:np.log(p.clip(1e-4,1-1e-4)/(1-p).clip(1e-4,1)); z=lambda v:(v-v.mean())/(v.std()+1e-9); rng=np.random.default_rng(0); ts=np.unique(G.tg); ixs=[np.where(G.tg==t)[0] for t in ts]
def cv(F,p): 
    q=np.zeros(G.N); F=np.stack([lg(p)]+F,1)
    for k in range(5): a=G.fo!=k; q[~a]=lg(LogisticRegression(C=1.,class_weight='balanced').fit(F[a],e[a]).predict_proba(F[~a])[:,1])
    return q
kid=lambda p:np.array([np.mean([lg(p)[k] for k in d['kids']]) if d['kids'] else 0. for d in dv]); N_=[z(np.log1p(nr)),(nr>0)*1.,np.array([d['back'] for d in dv])*1.]
S={'E hiệu chỉnh lại':[cv([],p) for p in G.P1],'E + số trả lời':[cv(N_,p) for p in G.P1],'E + số + điểm E của câu trả lời':[cv(N_+[kid(p)],p) for p in G.P1],'E + túi từ KHÔNG trả lời (đối chứng)':[cv([lg(P['+ cha + cũ hơn'])],p) for p in G.P1],'E + túi từ CÓ trả lời':[cv([lg(P['+ cha + cũ hơn + CHỮ + số trả lời'])],p) for p in G.P1]}
bs=[np.concatenate([ixs[i] for i in rng.integers(0,len(ts),len(ts))]) for _ in range(500)]; sc=lambda v,i:np.mean([100*A(e[i],q[i]) for q in v]); r0=np.array([sc(S['E hiệu chỉnh lại'],i) for i in bs]); al=np.arange(G.N)
for n,v in S.items(): d=np.array([sc(v,i) for i in bs])-r0; print(f"  {n:<40} AUC {sc(v,al):.2f}  Δ {sc(v,al)-sc(S['E hiệu chỉnh lại'],al):+.2f} [{np.percentile(d,2.5):+.2f}, {np.percentile(d,97.5):+.2f}]")
