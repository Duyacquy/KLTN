# Thử trước F: gộp TRAIN + DEV (chia chéo 10 phần theo nhóm chủ đề) để có mẫu lớn hơn; tách theo cực của chủ đề; so LRKF trên dev. Phe THẬT, ≤10 bài/phe.
import sys,glob,json; from lib import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.stats import binomtest
ds,P=sys.argv[1:3]; z=[np.load(f) for f in sorted(glob.glob(f'{P}/{ds}_mlm_*.npz'))]; D={k:np.concatenate([q[k] for q in z]) for k in('i','tr','t','y','Z','F')}
tr=D['tr'].astype(bool); d0=np.where(D['y']==0,1,-1); pol=np.array([polarity(t,ds) for t in D['t']]); T=D['t']; ts=np.unique(T)
def camp(s,dd,m):
    r=[s[(T==t)&(dd>0)].mean()>s[(T==t)&(dd<0)].mean() for t in np.unique(T[m]) if ((T==t)&(dd>0)).sum()>1 and ((T==t)&(dd<0)).sum()>1]
    if not r: return '-'
    c=binomtest(int(sum(r)),len(r)).proportion_ci(.95,'wilson'); return f'{100*np.mean(r):.0f}% ({sum(r)}/{len(r)}) [{100*c.low:.0f}, {100*c.high:.0f}]'
al=np.ones(len(T),bool); print(f'### {ds}: gộp train+dev {len(ts)} chủ đề')
def show(n,s,dd): print(f'  {n:<34} gộp {camp(s,dd,al)} | train {camp(s,dd,tr)} | dev {camp(s,dd,~tr)}'+(f' | dev dạng THUẬN {camp(s,dd,~tr&(pol>0))} | dev dạng PHỦ ĐỊNH {camp(s,dd,~tr&(pol<0))}' if ds=='zscsd' else ''))
show('điền khuyết (câu hỏi 1)',D['Z'][:,0],d0)
if ds=='zscsd': show('  đảo dấu theo cực chủ đề',D['Z'][:,0]*pol,d0)
for lab,dd in (('nhãn gốc',d0),('chuẩn hoá cực',d0*pol)) if ds=='zscsd' else (('nhãn gốc',d0),):
    S=np.zeros(len(T))
    for r in range(3):
        f={t:i%10 for i,t in enumerate(np.random.default_rng(r).permutation(ts))}; fo=np.array([f[t] for t in T])
        for k in range(10):
            a=fo!=k; sc=StandardScaler().fit(D['F'][a]); S[~a]+=LogisticRegression(C=1e-3 if ds=='zscsd' else 1e-4,max_iter=300,fit_intercept=False).fit(sc.transform(D['F'][a]),dd[a]).decision_function(sc.transform(D['F'][~a]))
    show('probe CV, '+lab,S,dd)
SC={'zscsd':['zh_LRKFv1_seed1234_p3','zh_LRKFv1_seed2025_p3'],'stance':[f'en_LRKFunified_seed{s}_p3' for s in(42,1234,2025)]}[ds]
for n in SC+['TB']:
    L=[json.load(open(ROOT+f'results/scd_dump/scd_dump_{q}.json',encoding='utf-8'))['dev'] for q in (SC if n=='TB' else [n])]; e=np.mean([[v['P'][0]-v['P'][1] for v in q] for q in L],0); s=np.zeros(len(T)); s[~tr]=e[D['i'][~tr]]; print(f'  LRKF {n:<29} dev {camp(s,d0,~tr)}'+(f' | THUẬN {camp(s,d0,~tr&(pol>0))} | PHỦ ĐỊNH {camp(s,d0,~tr&(pol<0))}' if ds=='zscsd' else ''))
