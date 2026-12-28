# Hàm chung cho các phép thử trước M4 (docs/M4_THIET_KE.txt). Chỉ đọc train + dev.
import json, os, re, collections, numpy as np
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace('\\','/')+'/'
FN={'zscsd':'data/ZS-CSD/%s_data.json','stance':'data/Stanceosaurus_reconstructed_dialogues/%s_conversations.json'}
NEG=['反对','反感','不喜欢','讨厌','抵制','排斥','厌恶','不愿意','不支持','不赞成','拒绝','吐槽']
def polarity(t,ds):
    """+1 nếu chủ đề phát biểu dạng thuận, -1 nếu dạng phủ định (chỉ đọc chữ của chủ đề)."""
    if ds!='zscsd': return 1
    if any(t.startswith(p) for p in NEG) or re.search(r'(不好|没什么用处|没用|不行|不应|不应该|不得|没必要|不轻松)',t): return -1
    return 1
def load(ds,sp):
    D=json.load(open(ROOT+FN[ds]%sp,encoding='utf-8')); R=[]
    for i,x in enumerate(D):
        R.append(dict(i=i,t=x['target'],txt=x['sentences'][-1],par=x['sentences'][-2] if len(x['sentences'])>1 else '',u=str(x['speakers'][-1]),y=int(x['label']),dep=len(x['sentences'])-1,key=tuple(x['sentences']),tt=x.get('target_type','c')))
    return R
def groups(R):
    """Gộp các chủ đề dùng chung hội thoại (cặp soi gương / gần trùng) thành 1 nhóm chủ đề."""
    by=collections.defaultdict(set)
    for r in R: by[r['key']].add(r['t'])
    par={r['t']:r['t'] for r in R}
    def f(a):
        while par[a]!=a: a=par[a]
        return a
    for ts in by.values():
        ts=list(ts)
        for b in ts[1:]: par[f(b)]=f(ts[0])
    return {t:f(t) for t in par}
def dedup(R,ds):
    """Mỗi nhóm giữ 1 chủ đề đại diện (ưu tiên dạng thuận, rồi nhiều mẫu)."""
    g=groups(R); n=collections.Counter(r['t'] for r in R); best={}
    for t in n:
        k=g[t]; s=(polarity(t,ds),n[t])
        if k not in best or s>best[k][0]: best[k]=(s,t)
    keep={v[1] for v in best.values()}
    return [r for r in R if r['t'] in keep]
