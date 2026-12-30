# Chẩn đoán: mô hình cỡ base ĐÃ học ở nơi khác có đọc được phe ở ZS không? Train (cách phát biểu đang giữ) + dev. Không test.
import sys,json,re,random,numpy as np
kind=sys.argv[1]; sys.argv=sys.argv[:1]; sys.path.insert(0,'tools'); import bt_local as L, torch
torch.set_num_threads(5)
from transformers import AutoTokenizer,AutoModelForSequenceClassification as M
from sklearn.metrics import roc_auc_score
E=[dict(e,sp=sp) for sp in ('train','dev') for e in L.Split('zscsd',sp).ex]; rng=random.Random(1)
root=[e for e in E if len(e['sents'])==1 and e['y']<2]; rest=[e for e in E if len(e['sents'])>1 and e['y']<2]; rng.shuffle(rest); rest=rest[:350]
NEG=re.compile(r'^(反对|反感|讨厌|厌恶|排斥|抵制|质疑|不喜欢|不支持|不愿意?|拒绝)|不好$|不应|不该|没什么'); 
def run(name,A,B=None,bs=16):
    tok=AutoTokenizer.from_pretrained(name); m=M.from_pretrained(name).eval(); out=[]
    with torch.inference_mode():
        for i in range(0,len(A),bs): x=tok(A[i:i+bs],B[i:i+bs] if B else None,truncation=True,max_length=128,padding=True,return_tensors='pt'); out.append(torch.log_softmax(m(**x).logits,-1))
    return torch.cat(out).numpy(),m.config.id2label
def rep(n,s,ex):
    y=np.array([e['y']==0 for e in ex]); s=np.array(s); k=len(set(e['target'] for e in ex)); a=roc_auc_score(y,s); r=np.random.default_rng(0); t=np.array([e['target'] for e in ex]); u=np.unique(t); idx={x:np.where(t==x)[0] for x in u}; B=[]
    for _ in range(500):
        q=np.concatenate([idx[x] for x in r.choice(u,len(u))]); B.append(roc_auc_score(y[q],s[q]) if 0<y[q].mean()<1 else .5)
    print(f'  {n:<58} AUC {100*a:.1f} [{100*np.percentile(B,2.5):.0f}, {100*np.percentile(B,97.5):.0f}]  ({len(ex)} bài, {k} chủ đề)')
for nm,ex in (('bài gốc',root),('bài trả lời',rest)):
    X=[e['sents'][-1][:200] for e in ex]; T=[e['target'] for e in ex]; sg=np.array([-1. if NEG.search(t) else 1. for t in T]); print(f'{nm}: {int((sg<0).sum())} bài có chủ đề dạng phủ định')
    if kind=='camxuc':
        o,l=run('IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment',X); d=o[:,1]-o[:,0]; print(l); rep('cảm xúc, bỏ qua chủ đề',d,ex); rep('cảm xúc × dấu của chủ đề',d*sg,ex)
    else:
        n='MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7'
        core=[re.sub(r'^(反对|反感|讨厌|厌恶|排斥|抵制|质疑|不喜欢|不支持|不愿意?|拒绝)','',t) for t in T]; sc=np.array([-1. if c!=t else 1. for c,t in zip(core,T)])
        a,l=run(n,X,[f'作者支持{t}。' for t in core]); b,_=run(n,X,[f'作者反对{t}。' for t in core]); print(l); e=0
        rep('NLI: suy ra(ủng hộ lõi) − suy ra(phản đối lõi), × dấu',(a[:,e]-b[:,e])*sc,ex); rep('  thêm phần mâu thuẫn',((a[:,0]-a[:,2])-(b[:,0]-b[:,2]))*sc,ex)
