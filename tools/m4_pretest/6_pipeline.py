# Thử trước B5 (CHỈ DEV): thay / cộng bằng chứng hướng của probe (học trên train) vào giải mã, so với LRKF. Tham số probe chọn bằng CV trên TRAIN.
import sys,glob,json,collections; from lib import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
ds,Pth=sys.argv[1:3]; C={'zscsd':1e-3,'stance':1e-4}[ds]
def ld(pat):
    z=[np.load(f) for f in sorted(glob.glob(f'{Pth}/{ds}_{pat}_*.npz'))]; return {k:np.concatenate([q[k] for q in z]) for k in('i','tr','t','y','F')}
A,B=ld('mlm'),ld('devall'); tr=A['tr'].astype(bool); o=np.argsort(B['i']); F=B['F'][o]
sc=StandardScaler().fit(A['F'][tr]); lr=LogisticRegression(C=C,max_iter=300,fit_intercept=False).fit(sc.transform(A['F'][tr]),np.where(A['y'][tr]==0,1,-1)); pr=lr.decision_function(sc.transform(F))
J=lambda f:json.load(open(ROOT+f,encoding='utf-8'))
SC={'zscsd':['zh_LRKFv1_seed1234_p3','zh_LRKFv1_seed2025_p3'],'stance':[f'en_LRKFunified_seed{s}_p3' for s in(42,1234,2025)]}[ds]
D=[J(f'results/scd_dump/scd_dump_{s}.json')['dev'] for s in SC]; N=D[0]; y=np.array([v['label'] for v in N]); tg=np.array([v['target'] for v in N]); raw=load(ds,'dev')
assert len(N)==len(raw)==len(pr) and all(a['label']==b['y'] and a['target']==b['t'] for a,b in zip(N,raw)),'lệch thứ tự'
uid={}; U=np.array([uid.setdefault((v['target'],v['user']),len(uid)) for v in N]); M=J(f'results/m2_dump/m2_dump_{ds}.json'); pm=np.mean([M['prob'][f"{M['best_variant']}|{s}"]['dev'] for s in M['seeds']],0)
E=collections.Counter()
for r,p in zip(M['meta']['dev'],pm):
    v=N[r['idx']]; a=U[r['idx']]; b=uid.setdefault((v['target'],v['parent_user']),len(uid)); q=min(max(p,.02),.98)
    if a!=b: E[(min(a,b),max(a,b))]+=.5*np.log((1-q)/q)
nu=len(uid); e=np.array(list(E)); w=np.array(list(E.values())); m0=len(e); src=np.r_[e[:,0],e[:,1]]; dst=np.r_[e[:,1],e[:,0]]; rev=np.r_[np.arange(m0)+m0,np.arange(m0)]
def bp(h,c,it=40):
    t=np.tanh(np.clip(c*np.r_[w,w],-3,3)); m=np.zeros(2*m0)
    for _ in range(it):
        H=h+np.bincount(dst,m,minlength=nu); m=.5*m+.5*np.arctanh(np.clip(t*np.tanh(H[src]-m[rev]),-.9999,.9999))
    return h+np.bincount(dst,m,minlength=nu)
def cm(p): return np.array([[((p==a)&(y==b)&(tg==t)) .sum() for a in range(3) for b in range(3)] for t in ts]).reshape(-1,3,3)
def f1(K): tp=np.diagonal(K,axis1=-2,axis2=-1); return 100*(2*tp/np.maximum(K.sum(-1)+K.sum(-2),1)).mean(-1)
def mf(p,ix): return f1(np.array([[((p[ix]==a)&(y[ix]==b)).sum() for b in range(3)] for a in range(3)]))
ts=np.unique(tg); fo={t:i%5 for i,t in enumerate(np.random.default_rng(0).permutation(ts))}; fold=np.array([fo[t] for t in tg]); rng=np.random.default_rng(0); W=rng.multinomial(len(ts),[1/len(ts)]*len(ts),2000)
G=[(a,c,k) for a in(.1,.25,.5,1.) for c in(0,.5,1.) for k in(.5,1,100)]; dg=np.where(y==0,1,-1); fa=y<2
print(f'### {ds} dev: probe đúng hướng từng bài {100*((pr>=0)==(dg>0))[fa].mean():.1f}% | từng chủ đề (TB phe THẬT): {100*np.mean([pr[(tg==t)&(y==0)].mean()>pr[(tg==t)&(y==1)].mean() for t in ts if ((tg==t)&(y==0)).sum()>1 and ((tg==t)&(y==1)).sum()>1]):.1f}%')
z=pr/np.std(pr[fa]); res=collections.defaultdict(list)
for d in D:
    P=np.array([v['P'] for v in d]); base=P.argmax(1); l=np.clip(np.log(np.clip(P[:,0],1e-4,1)/np.clip(P[:,1],1e-4,1)),-4,4); wN=1-P[:,2]; res['LRKF'].append(base)
    for nm,ev in (('mềm, bằng chứng LRKF',l),('mềm, bằng chứng probe',z),('mềm, LRKF + probe',l/l.std()+z)):
        pred={g:np.where(base==2,2,np.where((g[0]*ev+g[2]*bp(np.bincount(U,g[0]*wN*ev,minlength=nu),g[1])[U])>=0,0,1)) for g in G}; o=base.copy()
        for f in range(5): b=max(G,key=lambda g:mf(pred[g],fold!=f)); o[fold==f]=pred[b][fold==f]
        res[nm].append(o)
K={k:np.array([cm(p) for p in v]) for k,v in res.items()}
bt={k:np.mean([f1(np.einsum('bt,tij->bij',W,q)) for q in v],0) for k,v in K.items()}
for k,v in K.items():
    a=np.mean([f1(q.sum(0)) for q in v]); dl=bt[k]-bt['LRKF']; dr=np.mean([((p==0)==(y==0))[fa&(p<2)].mean() for p in res[k]])
    print(f'  {k:<24} Macro-F1 {a:.2f} | đúng hướng {100*dr:.1f}%'+('' if k=='LRKF' else f' | Δ {a-np.mean([f1(q.sum(0)) for q in K["LRKF"]]):+.2f} [{np.percentile(dl,2.5):+.2f}, {np.percentile(dl,97.5):+.2f}]'))
