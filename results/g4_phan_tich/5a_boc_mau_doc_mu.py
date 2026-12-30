# Lấy chuỗi hội thoại để gán nhãn MÙ. Nhãn ghi riêng ra file, không in.
import sys,json,random
sys.argv=sys.argv[:1]; sys.path.insert(0,'tools'); import bt_local as L
OUT=__import__('os').path.dirname(__import__('os').path.abspath(__file__))+'/'
import collections
for ds,nt,lo,hi in (('zscsd',26,4,7),('stance',16,3,7)):
    T=L.Split(ds,'train'); by=collections.defaultdict(list); lab={}
    for e in T.ex: lab[(e['target'],tuple(e['sents']),tuple(e['names']))]=(e['y'],e['idx']); by[e['target']].append(e)
    rng=random.Random(20261231); ts=sorted(by); rng.shuffle(ts); key=[]; out=[]; c=0
    for t in ts:
        cand=[e for e in by[t] if lo<=len(e['sents'])<=hi and sum((t,tuple(e['sents'][:j+1]),tuple(e['names'][:j+1])) in lab for j in range(len(e['sents'])))>=(4 if ds=='zscsd' else 2)]
        if not cand: continue
        e=rng.choice(sorted(cand,key=lambda e:e['idx'])); c+=1; out.append(f'\n#{c} CHỦ ĐỀ: {t}')
        for j,(s,n) in enumerate(zip(e['sents'],e['names'])):
            k=(t,tuple(e['sents'][:j+1]),tuple(e['names'][:j+1])); has=k in lab; out.append(f"  {c}.{j}{'' if has else ' (không chấm)'} [{n}] {s[:260]}")
            if has: key.append((f'{c}.{j}',t,int(lab[k][0]),lab[k][1],j))
        if c==nt: break
    open(OUT+f'{ds}_mu.txt','w',encoding='utf-8').write('\n'.join(out)); json.dump(key,open(OUT+f'{ds}_dapan.json','w',encoding='utf-8'),ensure_ascii=False); print(ds,c,'chủ đề',len(key),'bài cần gán')
