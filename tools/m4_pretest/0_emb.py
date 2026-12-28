# Bản nhẹ: chỉ tính đầu MLM tại vị trí [MASK]; tối đa 10 bài/phe/chủ đề; python 0_emb.py zscsd|stance mlm|sent <phần> <số phần> <thư mục lưu> [devall]
import sys,time,numpy as np,torch; from lib import *
from transformers import AutoTokenizer,AutoModelForMaskedLM,AutoModelForSequenceClassification
ds,job,sh,ns,P=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]; torch.set_num_threads(3)
FULL=len(sys.argv)>6 and sys.argv[6]=='devall'
if FULL: T=set(); S=sorted(load(ds,'dev'),key=lambda r:len(r['txt']))[sh::ns]      # toàn bộ dev, gồm cả trung lập
else:
    A=dedup(load(ds,'train'),ds); T={r['t'] for r in A}; R=[r for r in A+load(ds,'dev') if r['y']<2]
    rng=np.random.default_rng(0); by=collections.defaultdict(list)
    for k,r in enumerate(R): by[(r['t'],r['y'])].append(k)
    S=[R[k] for k in sorted(k for v in by.values() for k in rng.permutation(v)[:10])][sh::ns]
n={'sent':'IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment'}.get(job,{'zscsd':'hfl/chinese-roberta-wwm-ext','stance':'vinai/bertweet-base'}[ds])
tk=AutoTokenizer.from_pretrained(n,local_files_only=True); m=(AutoModelForSequenceClassification if job=='sent' else AutoModelForMaskedLM).from_pretrained(n,local_files_only=True).eval(); MK=tk.mask_token
def prompt(r):
    if job=='sent': return r['txt'][:80]
    if ds=='zscsd': return f"{r['txt'][:70]}。总之，我{MK}{MK}{r['t'][:24]}。"
    return ' '.join(r['txt'].split()[:40])+f" . So I think it is {MK} that {' '.join(r['t'].split()[:20])}"
def tid(w): i=tk.convert_tokens_to_ids(w); assert i!=tk.unk_token_id,w; return i
base=None if job=='sent' else m.base_model; head=None if job=='sent' else (m.cls if hasattr(m,'cls') else m.lm_head)
o=sorted(range(len(S)),key=lambda k:len(prompt(S[k]))); Z=np.zeros((len(S),2)); F=np.zeros((len(S),1536),'f4'); t0=time.time()
with torch.inference_mode():
    for b in range(0,len(o),16):
        ix=o[b:b+16]; e=tk([prompt(S[k]) for k in ix],padding=True,truncation=True,max_length=128,return_tensors='pt')
        if job=='sent': Z[ix,0]=(m(**e).logits.softmax(-1)@torch.tensor([-1.,1.])).numpy(); continue
        h=base(**e,output_hidden_states=True).hidden_states; a=e['attention_mask'][...,None].float(); mean=((h[-2]*a).sum(1)/a.sum(1)).numpy()
        for j,k in enumerate(ix):
            q=(e['input_ids'][j]==tk.mask_token_id).nonzero()[:,0]; F[k,:768]=mean[j]
            if not len(q): continue
            F[k,768:]=h[-2][j,q[0]].numpy(); lp=head(h[-1][j,q][None])[0].log_softmax(-1)
            if ds=='zscsd' and len(q)>1:
                L=lambda w:float(lp[0,tid(w[0])]+lp[1,tid(w[1])]); Z[k]=[L('支持')-L('反对'),L('喜欢')-L('讨厌')]
            elif ds=='stance': Z[k]=[float(lp[0,tid('true')]-lp[0,tid('false')]),float(lp[0,tid('good')]-lp[0,tid('bad')])]
        if b==160: print('tốc độ',round(176/(time.time()-t0),1),'bài/s, tổng',len(S),flush=True)
TAG='devall' if FULL else job
np.savez(f'{P}/{ds}_{TAG}_{sh}.npz',i=[r['i'] for r in S],tr=[r['t'] in T for r in S],t=[r['t'] for r in S],y=[r['y'] for r in S],Z=Z,F=F)
print(ds,job,sh,'xong',len(S),round(time.time()-t0),'s')
