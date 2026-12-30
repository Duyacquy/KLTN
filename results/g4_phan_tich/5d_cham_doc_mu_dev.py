import sys,json,zipfile,collections,numpy as np
from sklearn.metrics import f1_score,confusion_matrix
D=__import__('os').path.dirname(__import__('os').path.abspath(__file__))+'/'; M=dict(F=0,A=1,N=2)
key=json.load(open(D+'zscsddev_dapan.json',encoding='utf-8')); by=collections.defaultdict(list); [by[k[0].split('.')[0]].append(k) for k in key]; me={}
for l in open(D+'zscsddev_toi.txt',encoding='utf-8'):
    a=l.split(); ks=by[a[0]]; assert len(ks)==len(a)-1,(a[0],len(ks)); [me.__setitem__(k[0],M[x]) for k,x in zip(ks,a[1:])]
y=np.array([k[2] for k in key]); p=np.array([me[k[0]] for k in key]); ix=[k[3] for k in key]; tp=np.array([k[0].split('.')[0] for k in key]); s=y<2
mf=lambda q:100*f1_score(y,q,average='macro',labels=[0,1,2]); dr=lambda q:100*np.mean(q[s&(q<2)]==y[s&(q<2)])
print(f'ZS DEV: {len(y)} bài, nhãn thật {np.bincount(y,minlength=3)}'); print(f'  đọc hiểu: F1 {mf(p):.1f}, đúng {100*np.mean(p==y):.1f}%, đúng phe {dr(p):.1f}% / {np.sum(s&(p<2))}',confusion_matrix(y,p,labels=[0,1,2]).tolist())
R={}
for n,f in (('SITPCL','results/sitpcl_dump/sitpcl_dump_zh_seed{}.json'),('St-base','results/stbase_dump/stbase_dump_zh_seed{}.json'),('LRKF','results/scd_dump/scd_dump_zh_LRKFv1_seed{}_p3.json')): R[n]=[np.array([x['P'] for x in json.load(open(f.format(q),encoding='utf-8'))['dev']])[ix] for q in (42,1234,2025)]
z=zipfile.ZipFile('g2_zscsd_V1V2.zip'); R['học trò']=[]
for q in (42,1234,2025): d=json.loads(z.read(f'g2_zscsd_S_mem_s{q}.json')); e=d['dev'][d['epoch']-1]; o=dict(zip(e['idx'],e['out'])); R['học trò'].append(np.array([o[i] for i in ix]))
for n,v in R.items(): print(f'  {n:8} F1 {np.mean([mf(o.argmax(1)) for o in v]):.1f} | đúng phe {np.mean([dr(o.argmax(1)) for o in v]):.1f}%')
print('  theo chủ đề:',' '.join(f"{t}:{sum((p==y)[(tp==t)&s&(p<2)])}/{sum((tp==t)&s&(p<2))}" for t in sorted(set(tp),key=int))); print('  lệch:',' '.join(f'{k[0]}({"FAN"[b]}→{"FAN"[a]})' for k,a,b in zip(key,p,y) if a!=b))
