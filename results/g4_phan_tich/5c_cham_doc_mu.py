import sys,json,zipfile,re,collections,numpy as np
from sklearn.metrics import f1_score,confusion_matrix
D=__import__('os').path.dirname(__import__('os').path.abspath(__file__))+'/'
sys.argv=sys.argv[:1]; sys.path.insert(0,'tools'); import bt_local as L
M=dict(F=0,A=1,N=2)
for ds in ('zscsd','stance'):
    key=json.load(open(D+ds+'_dapan.json',encoding='utf-8')); by=collections.defaultdict(list); [by[k[0].split('.')[0]].append(k) for k in key]
    me={}
    for l in open(D+ds+'_toi.txt',encoding='utf-8'):
        a=l.split(); ks=by[a[0]]; assert len(ks)==len(a)-1,(ds,a[0],len(ks),len(a)-1); [me.__setitem__(k[0],M[x]) for k,x in zip(ks,a[1:])]
    y=np.array([k[2] for k in key]); p=np.array([me[k[0]] for k in key]); ix=[k[3] for k in key]; tp=np.array([k[0].split('.')[0] for k in key])
    f=zipfile.ZipFile(f'v2_{ds}_tro.zip'); P=[]
    for j in range(3):
        o={}
        for k in range(5): h=json.loads(f.read(f'v2_{ds}_S_mem_{k}_v{j}.json'))['q']['3L']['held']; o.update(zip(h['idx'],h['out']))
        P.append(np.array([o[i] for i in ix],float))
    mf=lambda q:100*f1_score(y,q,average='macro',labels=[0,1,2]); s=y<2
    dr=lambda q:100*np.mean(q[s&(q<2)]==y[s&(q<2)])
    print(f'\n### {ds}: {len(y)} bài, {len(set(tp))} chủ đề | nhãn thật {np.bincount(y,minlength=3)}')
    print(f'  đọc hiểu: Macro-F1 {mf(p):.1f}, đúng {100*np.mean(p==y):.1f}%, đúng phe {dr(p):.1f}% trên {np.sum(s&(p<2))} bài'); print('  ma trận (hàng = thật F/A/N, cột = đọc hiểu)',confusion_matrix(y,p,labels=[0,1,2]).tolist())
    for j,o in enumerate(P): q=o.argmax(1); print(f'  học trò bản {j}: Macro-F1 {mf(q):.1f}, đúng {100*np.mean(q==y):.1f}%, đúng phe {dr(q):.1f}% trên {np.sum(s&(q<2))} bài | hướng thô {100*np.mean((o[s,0]<o[s,1])==y[s]):.1f}%')
    print('  đúng phe theo chủ đề (đọc hiểu):',' '.join(f"{t}:{sum((p==y)[(tp==t)&s&(p<2)])}/{sum((tp==t)&s&(p<2))}" for t in sorted(set(tp),key=int)))
    print('  chỗ lệch:',' '.join(f'{k[0]}({"FAN"[b]}→{"FAN"[a]})' for k,a,b in zip(key,p,y) if a!=b),'(thật→mình)')
