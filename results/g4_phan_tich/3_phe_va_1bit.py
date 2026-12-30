# Hai câu hỏi cho học trò ở ZS (train ngoài mẫu, không test):
# (a) nó biết ai cùng phe với ai không (không cần biết phe nào ủng hộ)?  (b) nếu biết thêm 1 bit hướng mỗi chủ đề thì F1 bao nhiêu?
import sys,json,zipfile,numpy as np
sys.argv=sys.argv[:1]; sys.path.insert(0,'tools'); import bt_local as L
from sklearn.metrics import f1_score,roc_auc_score
rd=lambda z,p:(lambda f:{n[len(p):-5]:json.loads(f.read(n)) for n in f.namelist() if n.startswith(p)})(zipfile.ZipFile(z)); mf=lambda p,y:100*f1_score(y,p,average='macro',labels=[0,1,2],zero_division=0)
for ds in ('zscsd','stance'):
    T=L.Split(ds,'train'); ex=T.ex; y=np.array([e['y'] for e in ex]); t=np.array([e['target'] for e in ex]); pos={e['idx']:i for i,e in enumerate(ex)}; M=rd(f'v2_{ds}_tro.zip',f'v2_{ds}_S_mem_'); s=y<2
    node={(e['target'],tuple(e['sents']),tuple(e['names'])):i for i,e in enumerate(ex)}; par=np.array([node.get((e['target'],tuple(e['sents'][:-1]),tuple(e['names'][:-1])),-1) if len(e['sents'])>1 else -1 for e in ex]); d=np.array([len(e['sents'])-1 for e in ex]); us=np.array([str(e['names'][-1]) for e in ex])
    R=[]
    for j in range(3):
        o=np.zeros((len(y),3))
        for k in range(5): h=M[f'{k}_v{j}']['q']['3L']['held']; o[[pos[i] for i in h['idx']]]=h['out']
        g=o[:,0]-o[:,1]; q=o.argmax(1); m=s&(par>=0); m[m]&=(y[par[m]]<2)&(us[m]!=us[par[m]]); same=(y[m]==y[par[m]]); a=roc_auc_score(same,g[m]*g[par[m]])
        flip=q.copy(); st=np.where(d%2==0,1,-1); alt=q.copy()
        for x in set(t):
            c=t==x; w=np.where(c&s)[0]
            if len(w)==0: continue
            if np.mean((g[w]<0)==y[w])<.5: z=c&(q<2); flip[z]=1-q[z]
            b=(st[w]>0)==(y[w]==0); r=b.mean()>=.5; z=c&(q<2); alt[z]=np.where((st[z]>0)==r,0,1)
        R.append([100*a,mf(q,y),mf(flip,y),mf(alt,y)])
    print(ds,'AUC cha-con cùng phe suy từ học trò %.1f | F1 thật %.1f | +1 bit hướng/chủ đề (phe của học trò) %.1f | +1 bit hướng/chủ đề (phe = xen kẽ độ sâu) %.1f'%tuple(np.mean(R,0)))
