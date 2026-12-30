# ZS: có "lối tắt" nào đoán được phe trên TRAIN mà không cần hiểu chữ, và nó vô dụng ở chủ đề lạ? Chỉ dùng train + dev.
import sys,json,zipfile,collections,numpy as np
sys.argv=sys.argv[:1]; sys.path.insert(0,'tools'); import bt_local as L
from sklearn.metrics import roc_auc_score
def rd(z,p): f=zipfile.ZipFile(z); return {n[len(p):-5]:json.loads(f.read(n)) for n in f.namelist() if n.startswith(p)}
for ds in ('zscsd','stance'):
    print('\n###',ds)
    for sp in ('train','dev'):
        T=L.Split(ds,sp); ex=T.ex; y=np.array([e['y'] for e in ex]); t=np.array([e['target'] for e in ex]); d=np.array([len(e['sents'])-1 for e in ex]); s=y<2
        node={(e['target'],e['sents'],e['names']) if isinstance(e['sents'],tuple) else (e['target'],tuple(e['sents']),tuple(e['names'])):i for i,e in enumerate(ex)}
        par=np.array([node.get((e['target'],tuple(e['sents'][:-1]),tuple(e['names'][:-1])),-1) if len(e['sents'])>1 else -1 for e in ex]); u=np.array([str(e['names'][-1]) for e in ex])
        def orc(g):          # biết đa số phe của mỗi nhóm g trong chủ đề (lối tắt học thuộc)
            c=collections.defaultdict(lambda:[0,0]); [c[(a,b)].__setitem__(k,c[(a,b)][k]+1) for a,b,k in zip(t[s],np.array(g)[s],y[s])]; return 100*sum(max(v) for v in c.values())/s.sum()
        print(f'  {sp}: {s.sum()} bài có phe, {len(set(t))} chủ đề | thuộc lòng phe theo: chủ đề {orc(np.zeros(len(y))):.0f}%, chủ đề + chẵn/lẻ độ sâu {orc(d%2):.0f}%, chủ đề + người {orc(u):.0f}%')
        m=s&(par>=0); m[m]&=(y[par[m]]<2)&(u[m]!=u[par[m]]); print(f'     trả lời người khác: khác phe {100*np.mean(y[m]!=y[par[m]]):.0f}% ({m.sum()} cặp)')
        r=s&(d==0); print(f'     bài gốc: {r.sum()} bài, ủng hộ {100*np.mean(y[r]==0):.0f}%')
    # học trò: trong từng chủ đề có tách được hai phe không (đúng hay ngược đều tính)?
    T=L.Split(ds,'train'); y=np.array([e['y'] for e in T.ex]); t=np.array([e['target'] for e in T.ex]); pos={e['idx']:i for i,e in enumerate(T.ex)}; s=y<2
    M=rd(f'v2_{ds}_tro.zip',f'v2_{ds}_S_mem_'); BT={}; import glob
    for z in glob.glob(f'results/bt_dump_sua/bt_{ds}_*.zip'): BT.update(rd(z,f'bt_{ds}_'))
    G={}
    for n in ('học trò','N2D'):
        o=np.full(len(y),np.nan)
        for k in range(5):
            h=(M[f'{k}_v0']['q']['3L'] if n=='học trò' else BT[f'N2D_{k}']['q']['O'])['held']; a=np.array(h['out'],float); a=a[:,0]-a[:,1] if n=='học trò' else a.reshape(len(a),-1)[:,0]; o[[pos[i] for i in h['idx']]]=a
        A=[];N=[];rng=np.random.default_rng(0); W=[]
        for x in sorted(set(t)):
            m=s&(t==x)
            if min((y[m]==0).sum(),(y[m]==1).sum())<5: continue
            A.append(roc_auc_score(y[m]==0,o[m])); W.append(m.sum()); N.append([roc_auc_score(rng.permutation(y[m])==0,o[m]) for _ in range(100)])
        A=np.array(A); N=np.array(N); print(f'  {n}: AUC phe trong từng chủ đề ({len(A)} chủ đề) TB {100*A.mean():.1f}; độ lệch khỏi 50: TB |AUC−50| {100*np.abs(A-.5).mean():.1f} (xáo nhãn: {100*np.abs(N-.5).mean():.1f}) ; phân vị 10/50/90 {np.percentile(100*A,[10,50,90]).round(0)}; > 70: {(A>.7).sum()}, < 30: {(A<.3).sum()}')
