# Ngân sách lỗi của học trò (train ngoài mẫu, TB 3 bản) và so với 3 baseline trên dev. Không test.
import sys,json,zipfile,numpy as np
sys.argv=sys.argv[:1]; sys.path.insert(0,'tools'); import bt_local as L
from sklearn.metrics import f1_score,roc_auc_score
rd=lambda z,p:(lambda f:{n[len(p):-5]:json.loads(f.read(n)) for n in f.namelist() if n.startswith(p)})(zipfile.ZipFile(z)); mf=lambda p,y:100*f1_score(y,p,average='macro',labels=[0,1,2],zero_division=0)
def budget(P,y):
    s=y<2; r=[]
    for o in P:
        q=o.argmax(1); h=(o[:,0]<o[:,1]).astype(int); a=q.copy(); a[s&(q<2)]=y[s&(q<2)]; b=np.where(s,h,2)
        r.append([mf(q,y),100*np.mean(s&(q<2)&(q!=y)),100*np.mean(s&(q==2)),100*np.mean(~s&(q<2)),mf(a,y),mf(b,y)])
    return np.mean(r,0)
for ds,l,v in (('zscsd','zh','zh_LRKFv1'),('stance','en','en_LRKFunified')):
    T=L.Split(ds,'train'); y=np.array([e['y'] for e in T.ex]); t=np.array([e['target'] for e in T.ex]); pos={e['idx']:i for i,e in enumerate(T.ex)}; M=rd(f'v2_{ds}_tro.zip',f'v2_{ds}_S_mem_'); P=[]
    for j in range(3):
        o=np.zeros((len(y),3))
        for k in range(5): h=M[f'{k}_v{j}']['q']['3L']['held']; o[[pos[i] for i in h['idx']]]=h['out']
        P.append(o)
    print(f'\n### {ds}: % số bài sai kiểu gì                      F1    nhầm phe  bỏ sót LT  thấy LT ảo | F1 nếu phe đúng | F1 nếu "có LT" đúng'); print('  học trò, train ngoài mẫu                ',budget(P,y).round(1))
    V=L.Split(ds,'dev'); yd=np.array([e['y'] for e in V.ex]); G=rd(f'g2_{ds}_V1V2.zip',f'g2_{ds}_S_mem_'); Q=[]
    for s in (42,1234,2025): d=G[f's{s}']; e=d['dev'][d['epoch']-1]; o=np.zeros((len(yd),3)); o[e['idx']]=e['out']; Q.append(o)
    print('  học trò, dev                            ',budget(Q,yd).round(1))
    for n,f in (('SITPCL','sitpcl_dump/sitpcl_dump_'+l+'_seed{}.json'),('Stance-base','stbase_dump/stbase_dump_'+l+'_seed{}.json'),('LRKF','scd_dump/scd_dump_'+v+'_seed{}_p3.json')): print(f'  {n:12} dev                        ',budget([np.array([x['P'] for x in json.load(open('results/'+f.format(s),encoding='utf-8'))['dev']]) for s in (42,1234,2025)],yd).round(1))
    # "có LT": bao nhiêu là do lệch mức trung lập giữa các chủ đề
    e=[np.logaddexp(o[:,0],o[:,1])-o[:,2] for o in P]; u=sorted(set(t)); rate=np.array([np.mean(y[t==x]==2) for x in u]); print(f'  tỉ lệ trung lập theo chủ đề, phân vị 10/50/90: {np.percentile(100*rate,[10,50,90]).round(0)}')
    R=[]
    for o,z in zip(P,e):
        q=o.argmax(1).copy(); h=(o[:,0]<o[:,1]).astype(int)
        for x in u: m=np.where(t==x)[0]; n=int((y[m]==2).sum()); r=np.argsort(z[m]); q[m]=h[m]; q[m[r[:n]]]=2
        R.append(mf(q,y))
    print(f'  nếu biết trước TỈ LỆ trung lập của từng chủ đề: F1 {np.mean(R):.2f}')
    d=np.array([len(x["sents"])-1 for x in T.ex]); n=np.array([len(x["sents"][-1]) for x in T.ex])
    for nm,m in (('bài gốc',d==0),('sâu 1',d==1),('sâu 2-3',(d>1)&(d<4)),('sâu ≥ 4',d>3),('câu ngắn (1/4 ngắn nhất)',n<=np.percentile(n,25)),('câu dài (1/4 dài nhất)',n>=np.percentile(n,75))): print(f'    {nm:26} {m.sum():5} bài: F1 {np.mean([mf(o[m].argmax(1),y[m]) for o in P]):.1f}, đúng phe thô {100*np.mean([np.mean((o[m&(y<2),0]<o[m&(y<2),1])==y[m&(y<2)]) for o in P]):.1f}%, AUC có LT {100*np.mean([roc_auc_score(y[m]<2,z[m]) for z in e]):.1f}')
