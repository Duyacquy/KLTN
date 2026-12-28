# Thử trước B1: hướng có học được sang chủ đề mới không? (chia chéo theo NHÓM chủ đề trên train + chấm dev). Phe = phe THẬT.
import sys; from lib import *
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.stats import binomtest
ds=sys.argv[1]; A=dedup(load(ds,'train'),ds); G=groups(load(ds,'train')); B=load(ds,'dev'); tr={r['t'] for r in A}
def pack(R):
    by=collections.defaultdict(list)
    for r in R: by[r['t']].append(r)
    return by
for r in A+B: r['pol']=polarity(r['t'],ds); r['d']={0:1,1:-1,2:0}[r['y']]*r['pol']       # hướng về phía lõi dạng thuận
def camp(score,R):   # score theo từng bài -> % chủ đề mà TB(phe ủng hộ) > TB(phe phản đối)
    s=collections.defaultdict(lambda:([],[]))
    for v,r in zip(score,R):
        if r['d']: s[r['t']][r['d']<0].append(v)
    z=[np.mean(a)-np.mean(b) for a,b in s.values() if len(a)>1 and len(b)>1]; k=sum(v>0 for v in z)+.5*sum(v==0 for v in z); n=len(z)
    lo,hi=binomtest(int(k),n).proportion_ci(.95,'wilson'); return f'{100*k/n:5.1f}% ({k:g}/{n}) [{100*lo:.0f}, {100*hi:.0f}]'
FA=[r for r in A if r['d']]; FB=[r for r in B if r['d']]
print(f'### {ds}: train {len(tr)} nhóm chủ đề, {len(FA)} bài F/A ; dev {len(set(r["t"] for r in FB))} chủ đề, {len(FB)} bài')
def acc(s,R): return 100*np.mean([(v>=0)==(r['d']>0) for v,r in zip(s,R)])
def cv(make,name):
    ts=sorted(tr); rng=np.random.default_rng(0); fold={t:i%10 for i,t in enumerate(rng.permutation(ts))}; s=np.zeros(len(FA))
    for k in range(10):
        a=[i for i,r in enumerate(FA) if fold[r['t']]!=k]; b=[i for i,r in enumerate(FA) if fold[r['t']]==k]
        s[b]=make([FA[i] for i in a],[FA[i] for i in b])
    sd=make(FA,FB); print(f'  {name:<34} từng bài: CV {acc(s,FA):.1f} dev {acc(sd,FB):.1f} | cấp phe: CV {camp(s,FA)} | dev {camp(sd,FB)}')
def lr(C,text):
    def f(tr_,te):
        v=TfidfVectorizer(analyzer='char' if ds=='zscsd' else 'word',ngram_range=(1,3) if ds=='zscsd' else (1,2),min_df=3,sublinear_tf=True); X=v.fit_transform([text(r) for r in tr_])
        c=collections.Counter((r['t'],r['d']) for r in tr_); w=np.array([1/c[(r['t'],r['d'])] for r in tr_]); w*=len(w)/w.sum()      # mỗi phe của mỗi chủ đề nặng như nhau
        m=LogisticRegression(C=C,max_iter=500,fit_intercept=False).fit(X,[r['d'] for r in tr_],sample_weight=w); return m.decision_function(v.transform([text(r) for r in te]))
    return f
for C in (.3,3): cv(lr(C,lambda r:r['txt']),f'TF-IDF câu cuối (C={C})')
cv(lr(1,lambda r:r['txt']+' ‖ '+r['par']),'TF-IDF câu cuối + câu cha')
# cấu trúc: phe nào đông hơn / phe tác giả bài gốc / nhắc chủ đề nhiều hơn
for nm,R in (('train',FA),('dev',FB)):
    by=pack(R); big=root=nr=nb=0
    for t,v in by.items():
        a=len({r['u'] for r in v if r['d']>0}); b=len({r['u'] for r in v if r['d']<0})
        if a!=b: nb+=1; big+=a>b
        q=[r['d'] for r in v if r['dep']==0]
        if len(q)==1: nr+=1; root+=q[0]>0
    ln=camp([len(r['txt']) for r in R],R); qs=camp([-float('?' in r['txt'] or '？' in r['txt']) for r in R],R); ml=camp([float(any(r['t'][i:i+2] in r['txt'] for i in range(len(r['t'])-1))) if ds=='zscsd' else len(set(r['t'].lower().split())&set(r['txt'].lower().split())) for r in R],R)
    print(f'  cấu trúc {nm}: phe ủng hộ ĐÔNG hơn {big}/{nb} | tác giả bài gốc ủng hộ {root}/{nr} | phe ủng hộ viết dài hơn {ln} | ít hỏi hơn {qs} | nhắc chủ đề nhiều hơn {ml}')
