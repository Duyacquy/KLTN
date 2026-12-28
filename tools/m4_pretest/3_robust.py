# Độ vững của tín hiệu cấp phe (TF-IDF, chia chéo theo nhóm chủ đề, 5 cách chia fold); số bài mỗi phe; phe luật thay phe thật
import sys; from lib import *
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
ds=sys.argv[1]; A=dedup(load(ds,'train'),ds); zh=ds=='zscsd'
key={(r['t'],r['key']):r for r in A}
for r in A:
    r['pol']=polarity(r['t'],ds); r['d']={0:1,1:-1,2:0}[r['y']]*r['pol']; r['p']=key.get((r['t'],r['key'][:-1]))
FA=[r for r in A if r['d']]; ts=sorted({r['t'] for r in FA})
v=TfidfVectorizer(analyzer='char' if zh else 'word',ngram_range=(1,3) if zh else (1,2),min_df=3,sublinear_tf=True).fit([r['txt'] for r in A]); X=v.transform([r['txt'] for r in FA]); XA=v.transform([r['txt'] for r in A])
c=collections.Counter((r['t'],r['d']) for r in FA); w=np.array([1/c[(r['t'],r['d'])] for r in FA]); w*=len(w)/w.sum(); d=np.array([r['d'] for r in FA]); T=np.array([r['t'] for r in FA]); TA=np.array([r['t'] for r in A])
def cv(seed,shuffle=False):
    rng=np.random.default_rng(seed); f={t:i%10 for i,t in enumerate(rng.permutation(ts))}; F=np.array([f[t] for t in T]); FAll=np.array([f.get(t,0) for t in TA]); s=np.zeros(len(A)); dd=d
    if shuffle: fl={t:rng.choice([-1,1]) for t in ts}; dd=d*np.array([fl[t] for t in T])      # đối chứng: đảo nhãn ngẫu nhiên theo chủ đề
    for k in range(10):
        m=LogisticRegression(C=1,max_iter=400,fit_intercept=False).fit(X[F!=k],dd[F!=k],sample_weight=w[F!=k]); q=FAll==k; s[q]=m.decision_function(XA[q])
    return s
def camp(s,side,cap=None,rng=None):
    ok=[]
    for t in ts:
        m=np.where(TA==t)[0]; a=[i for i in m if side[i]>0]; b=[i for i in m if side[i]<0]
        if len(a)<2 or len(b)<2: continue
        if cap: a,b=rng.permutation(a)[:cap],rng.permutation(b)[:cap]
        ok.append(np.sign(s[a].mean()-s[b].mean()))
    return 50+50*np.mean(ok),len(ok)
gold=np.array([r['d'] for r in A])
S=[cv(k) for k in range(5)]; r=[camp(s,gold)[0] for s in S]; print(f'### {ds} | phe THẬT, 5 cách chia fold: {np.round(r,1)} TB {np.mean(r):.1f}% (n={camp(S[0],gold)[1]} chủ đề)')
r=[camp(cv(100+k,True),gold)[0] for k in range(10)]; print(f'  đối chứng đảo nhãn ngẫu nhiên theo chủ đề (10 lần): TB {np.mean(r):.1f}% ± {np.std(r):.1f}')
rng=np.random.default_rng(1)
print('  theo số bài lấy mỗi phe:',' | '.join(f'{k}: {np.mean([camp(s,gold,k,rng)[0] for s in S for _ in range(10)]):.1f}%' for k in (1,3,5,10,20)),'| tất cả:',round(np.mean([camp(s,gold)[0] for s in S]),1))
# phe LUẬT (mọi trả lời giữa 2 người = khác phe), lan từ gốc theo người dùng; rồi so hướng với phe thật
side=np.zeros(len(A)); pur=[]; ok=[]; dirok=[]
for t in ts:
    m=np.where(TA==t)[0]; us={A[i]['u'] for i in m}; W=collections.Counter()
    for i in m:
        p=A[i]['p']
        if p and p['u']!=A[i]['u']: W[tuple(sorted((A[i]['u'],p['u'])))]-=1
    L=sorted(us); ix={u:k for k,u in enumerate(L)}; M=np.zeros((len(L),)*2)
    for (a,b),x in W.items(): M[ix[a],ix[b]]=M[ix[b],ix[a]]=x
    adj=collections.defaultdict(list); [ (adj[a].append(b),adj[b].append(a)) for a,b in W ]
    seen=set()
    for u0 in L:
        if u0 in seen or not adj[u0]: continue
        C,st=[],[u0]; seen.add(u0)
        while st:
            u=st.pop(); C.append(u); [ (seen.add(x),st.append(x)) for x in adj[u] if x not in seen ]
        q=[ix[u] for u in C]; e=np.where(np.linalg.eigh(M[np.ix_(q,q)])[1][:,-1]>=0,1,-1); sg=dict(zip(C,e)); n=[i for i in m if A[i]['u'] in sg]; g=np.array([gold[i] for i in n]); z=np.array([sg[A[i]['u']] for i in n]); o=np.sign((g*z).sum())
        if (g!=0).sum()<3 or o==0 or (z>0).sum()<2 or (z<0).sum()<2: continue
        pur.append(((g*z*o)>0).sum()/(g!=0).sum()); ok.append([np.sign(s[[i for i,x in zip(n,z) if x>0]].mean()-s[[i for i,x in zip(n,z) if x<0]].mean())==o for s in S])
print(f'  phe LUẬT (gồm cả bài trung lập, không dùng nhãn): {len(ok)} cụm, độ thuần TB {100*np.mean(pur):.1f}% | định hướng đúng {100*np.mean(ok):.1f}%')
