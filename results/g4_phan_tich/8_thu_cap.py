# ĐÃ DỪNG GIỮA CHỪNG, KHÔNG CÓ KẾT QUẢ: chuyển sang chạy Kaggle bằng notebooks/16_cau_lam_chu_de/ (2026-12-31).
# THỬ NHỎ (CPU): học "B có đồng ý với A không?" với A chỉ là CHỦ ĐỀ (đối chứng) hay A là chủ đề + MỌI CÂU trong cùng hội thoại.
# Cùng PLM, cùng file train, cùng số bước. Chấm hướng trên chủ đề LẠ: 20 chủ đề train giữ lại + 45 chủ đề dev. Không test.
import sys,json,re,random,time,collections,numpy as np
arm,mins=sys.argv[1],float(sys.argv[2]); sys.argv=sys.argv[:1]; sys.path.insert(0,'tools'); import bt_local as L, torch, torch.nn as nn
torch.set_num_threads(5); torch.manual_seed(1); rng=random.Random(1)
from transformers import AutoTokenizer,AutoModel
from sklearn.metrics import roc_auc_score
N='hfl/chinese-roberta-wwm-ext'; tok=AutoTokenizer.from_pretrained(N)
FULL=L.M.load_split('zscsd','train'); g=L.M.topic_groups(FULL); keep=L.Split('zscsd','train').ex; dev=L.Split('zscsd','dev').ex
ts=sorted({e['target'] for e in keep}); rng.shuffle(ts); HO=set(ts[:20]); HG={g[t] for t in HO}; assert not {e['target'] for e in dev}&{e['target'] for e in FULL}
tr=[e for e in FULL if g[e['target']] not in HG and e['y']<2]
stmt=lambda t:t if re.search(r'^(反对|反感|讨厌|厌恶|排斥|抵制|质疑|不|支持|赞成|喜欢|建议)|不好$|不应|应|不该|认为|说|称',t) else '支持'+t
# (1) chủ đề - bài: cả hai cách phát biểu, như baseline
P1=[(stmt(e['target']),e['sents'][-1],1-e['y']) for e in tr]
# (2) câu - câu trong cùng cây: cha - con + cặp bất kỳ; nhãn = cùng phe; một nửa có toán tử "反对：" phía trước thì đảo nhãn
seen={}; [seen.setdefault((g[e['target']],e['sents']),e) for e in tr]; by=collections.defaultdict(list); par=[]
for (q,s),e in seen.items():
    by[(e['target'])].append(e)
    p=seen.get((q,s[:-1])) if len(s)>1 else None
    if p is not None and p['target']==e['target']: par.append((p['sents'][-1],s[-1],int(p['y']==e['y'])))
def cap():
    if rng.random()<.5: a,b,y=rng.choice(par)
    else:
        p,q=rng.sample(by[rng.choice(keys)],2); a,b,y=p['sents'][-1],q['sents'][-1],int(p['y']==q['y'])
    return ('反对：'+a,b,1-y) if rng.random()<.5 else ('支持：'+a,b,y)
by={k:v for k,v in by.items() if len(v)>=4}; keys=list(by)
class Net(nn.Module):
    def __init__(s): super().__init__(); s.e=AutoModel.from_pretrained(N); s.h=nn.Linear(768,1); s.d=nn.Dropout(.1); [p.requires_grad_(False) for m in [s.e.embeddings]+list(s.e.encoder.layer[:6]) for p in m.parameters()]
    def forward(s,x): return s.h(s.d(s.e(**x).last_hidden_state[:,0])).squeeze(-1)
enc=lambda B:tok([b[0][:50] for b in B],[b[1][:70] for b in B],truncation=True,max_length=96,padding=True,return_tensors='pt')
ev=[]; 
for nm,ex in (('giữ lại',[e for e in keep if e['target'] in HO]),('dev',dev)):
    c=collections.defaultdict(list); [c[e['target']].append(e) for e in ex if e['y']<2]
    for t,v in c.items(): r=random.Random(3); r.shuffle(v); ev+=[(nm,t,stmt(t),e['sents'][-1],1-e['y'],len(e['sents'])==1) for e in sorted(v,key=lambda e:len(e['sents'])>1)[:12]]
# cặp câu trong cây LẠ (không chủ đề nào của train): cha-con và cặp bất kỳ, để biết có học được "đồng ý hay không" thật không
pv=[]; hold=[e for e in keep if e['target'] in HO and e['y']<2]+[e for e in dev if e['y']<2]; key={(e['target'],e['sents']):e for e in hold}; r2=random.Random(5); hb=collections.defaultdict(list); [hb[e['target']].append(e) for e in hold]
pc=[(key[(e['target'],e['sents'][:-1])],e) for e in hold if len(e['sents'])>1 and (e['target'],e['sents'][:-1]) in key]; r2.shuffle(pc); pv+=[('cha-con',a,b) for a,b in pc[:200]]
hk=[k for k,v in hb.items() if len(v)>=4]; pv+=[('cặp bất kỳ',*r2.sample(hb[r2.choice(hk)],2)) for _ in range(200)]
import os; OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),f'kq_{arm}.npy')
json.dump([[e[0],e[1],e[4],e[5]] for e in ev],open(OUT[:-4]+'_y.json','w',encoding='utf-8'))
def score(net):
    net.eval(); o=np.zeros(len(ev)); ix=sorted(range(len(ev)),key=lambda i:len(ev[i][3]))
    with torch.inference_mode():
        for i in range(0,len(ix),32): j=ix[i:i+32]; o[j]=net(enc([(ev[k][2],ev[k][3]) for k in j])).numpy()
    np.save(OUT,o); po=[]
    with torch.inference_mode():
        for i in range(0,len(pv),32): po+=net(enc([('支持：'+a['sents'][-1],b['sents'][-1]) for _,a,b in pv[i:i+32]])).tolist()
    pr=' | '.join(f"{k} cùng phe AUC {100*roc_auc_score([a['y']==b['y'] for n,a,b in pv if n==k],[x for x,(n,_,_) in zip(po,pv) if n==k]):.1f}" for k in ('cha-con','cặp bất kỳ'))
    net.train(); y=np.array([e[4] for e in ev]); t=np.array([e[1] for e in ev]); w=np.array([e[0] for e in ev]); r=np.array([e[5] for e in ev]); out=[]
    for n,m in (('giữ lại',w=='giữ lại'),('dev',w=='dev'),('cả hai',w!=''),('bài gốc',r)):
        bit=[o[m&(t==x)&(y==1)].mean()>o[m&(t==x)&(y==0)].mean() for x in set(t[m]) if len(set(y[m&(t==x)]))==2]; out.append(f'{n} AUC {100*roc_auc_score(y[m],o[m]):.1f}'+(f' chủ đề đúng hướng {sum(bit)}/{len(bit)}' if n!='bài gốc' else ''))
    return ' | '.join(out+[pr])
net=Net().train(); opt=torch.optim.AdamW([{'params':[p for p in net.e.parameters() if p.requires_grad],'lr':2e-5},{'params':net.h.parameters(),'lr':1e-3}],weight_decay=.01); t0=time.time(); step=0; ls=[]
print(arm,'| chủ đề-bài',len(P1),'| cha-con',len(par),'| chấm',len(ev),'bài',len({e[1] for e in ev}),'chủ đề',flush=True); nx=mins*60/3
while time.time()-t0<mins*60:
    B=[rng.choice(P1) if arm=='chude' or rng.random()<.4 else cap() for _ in range(16)]; l=nn.functional.binary_cross_entropy_with_logits(net(enc(B)),torch.tensor([float(b[2]) for b in B])); l.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); opt.zero_grad(); step+=1; ls.append(l.item())
    if time.time()-t0>nx and nx<mins*59: print(f'{arm} bước {step} ({(time.time()-t0)/60:.0f} phút) loss {np.mean(ls[-60:]):.3f} | {score(net)}',flush=True); nx+=mins*60/3
print(f'{arm} XONG bước {step} ({(time.time()-t0)/60:.0f} phút) loss {np.mean(ls[-60:]):.3f} | {score(net)}',flush=True)
