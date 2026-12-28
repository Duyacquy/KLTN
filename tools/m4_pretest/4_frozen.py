# Đặc trưng PLM đông cứng: điểm điền khuyết zero-shot, cảm xúc, probe tuyến tính (chia chéo theo nhóm chủ đề). Phe THẬT, ≤10 bài/phe.
import sys,glob; from lib import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.stats import binomtest
ds,P=sys.argv[1:3]
def ld(job):
    z=[np.load(f) for f in sorted(glob.glob(f'{P}/{ds}_{job}_*.npz'))]; return {k:np.concatenate([q[k] for q in z]) for k in('i','tr','t','y','Z','F')}
D=ld('mlm'); pol=np.array([polarity(t,ds) for t in D['t']]); d0=np.where(D['y']==0,1,-1); d=d0*pol; tr=D['tr'].astype(bool)
def camp(s,m,dd):
    k=n=0
    for t in np.unique(D['t'][m]):
        a=s[m&(D['t']==t)&(dd>0)]; b=s[m&(D['t']==t)&(dd<0)]
        if len(a)>1 and len(b)>1: n+=1; k+=a.mean()>b.mean()
    c=binomtest(int(k),n).proportion_ci(.95,'wilson'); return f'{100*k/n:5.1f}% ({k}/{n}) [{100*c.low:.0f}, {100*c.high:.0f}]'
def show(n,s,dd): print(f'  {n:<44} từng bài train {100*((s[tr]>=0)==(dd[tr]>0)).mean():.1f} dev {100*((s[~tr]>=0)==(dd[~tr]>0)).mean():.1f} | cấp phe: train {camp(s,tr,dd)} | dev {camp(s,~tr,dd)}')
print(f'### {ds}: train {tr.sum()} bài, dev {(~tr).sum()} bài (≤10 bài mỗi phe mỗi chủ đề)')
nm=('支持−反对','喜欢−讨厌') if ds=='zscsd' else ('true−false','good−bad')
for k in (0,1): show(f'zero-shot điền khuyết {nm[k]} (hỏi thẳng chủ đề)',D['Z'][:,k]-np.median(D['Z'][:,k]),d0)
if ds=='zscsd':
    E=ld('sent'); m={(t,i):z for t,i,z in zip(E['t'],E['i'],E['Z'][:,0])}; show('cảm xúc Erlangshen × cực chủ đề',np.array([m[(t,i)] for t,i in zip(D['t'],D['i'])]),d)
ts=np.unique(D['t'][tr])
for nmf,F in (('TB token',D['F'][:,:768]),('vector [MASK]',D['F'][:,768:]),('cả hai',D['F'])):
    for lab,dd in (('chuẩn hoá cực',d),('nhãn gốc',d0)) if ds=='zscsd' else (('nhãn gốc',d0),):
        out=[]
        for C in (1e-4,1e-3):
            S=np.zeros((3,len(d)))
            for r in range(3):
                f={t:i%10 for i,t in enumerate(np.random.default_rng(r).permutation(ts))}; fo=np.array([f.get(t,-1) for t in D['t']])
                for k in range(-1,10):
                    a=tr&(fo!=k); b=(fo==k); sc=StandardScaler().fit(F[a]); S[r,b]=LogisticRegression(C=C,max_iter=300,fit_intercept=False).fit(sc.transform(F[a]),dd[a]).decision_function(sc.transform(F[b]))
            show(f'probe {nmf}, {lab}, C={C}',S.mean(0),dd)
