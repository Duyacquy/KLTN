# Thử trước A + C (CHỈ DEV): tín hiệu hướng cấp phe của các mô hình có sẵn; điểm hoà vốn của M4
import json, sys, collections, numpy as np
J=lambda f: json.load(open(f,encoding='utf-8'))
ds=sys.argv[1]; L='zh' if ds=='zscsd' else 'en'; SP='dev'
SC={'zscsd':[f'results/scd_dump/scd_dump_zh_LRKFv1_seed{s}.json' for s in('1234_p3','2025_p3')],
    'stance':[f'results/scd_dump/scd_dump_en_LRKFunified_seed{s}_p3.json' for s in(42,1234,2025)]}[ds]
D=[J(f)[SP] for f in SC]; N=D[0]; n=len(N)
y=np.array([v['label'] for v in N]); tg=np.array([v['target'] for v in N]); us=[f"{v['target']}|{v['user']}" for v in N]; pu=[f"{v['target']}|{v['parent_user']}" if v['parent_user'] not in (None,'',-1) else None for v in N]
P={'LRKF':[np.array([v['P'] for v in d]) for d in D]}
for m,nm in(('sitpcl','SITPCL'),('stbase','Stance-base')):
    P[nm]=[np.array([v['P'] for v in J(f'results/{m}_dump/{m}_dump_{L}_seed{s}.json')[SP]]) for s in(42,1234,2025)]
ev={}
for k,v in P.items():
    for i,p in enumerate(v): ev[f'{k} #{i+1}']=p[:,0]-p[:,1]
    ev[f'{k} (TB)']=np.mean([p[:,0]-p[:,1] for p in v],0)
ev['NLI stance']=np.array([v['nli_stance'] for v in N]); ev['NLI claim']=np.array([v['nli_claim'] for v in N])
ev['cả 3 mô hình (TB 9)']=np.mean([ev[f'{k} (TB)'] for k in P],0); ev['cả 3 + NLI']=ev['cả 3 mô hình (TB 9)']+.5*ev['NLI stance']
# M2
M=J(f'results/m2_dump/m2_dump_{ds}.json'); pm=np.mean([M['prob'][f"{M['best_variant']}|{s}"][SP] for s in M['seeds']],0)
def part(edges):   # edges: {(u,v):w}
    adj=collections.defaultdict(dict)
    for (a,b),w in edges.items():
        if w: adj[a][b]=adj[a].get(b,0)+w; adj[b][a]=adj[b].get(a,0)+w
    s,comp,seen,c={}, {}, set(), 0
    for u0 in dict.fromkeys(us):
        if u0 in seen: continue
        C,st=[],[u0]; seen.add(u0)
        while st:
            u=st.pop(); C.append(u)
            for v in adj[u]:
                if v not in seen: seen.add(v); st.append(v)
        if len(C)<2: s[u0]=0; comp[u0]=-1; continue
        W=np.zeros((len(C),)*2); ix={u:i for i,u in enumerate(C)}
        for u in C:
            for v,w in adj[u].items(): W[ix[u],ix[v]]=w
        x=np.where(np.linalg.eigh(W)[1][:,-1]>=0,1,-1)
        for _ in range(50):
            ch=0
            for i in range(len(C)):
                h=W[i]@x-W[i,i]*x[i]
                if h and np.sign(h)!=x[i]: x[i]=np.sign(h); ch=1
            if not ch: break
        for u,v in zip(C,x): s[u]=int(v); comp[u]=c
        c+=1
    return np.array([s[u] for u in us]),np.array([comp[u] for u in us])
E1,E2=collections.Counter(),collections.Counter()
for r,p in zip(M['meta'][SP],pm):
    i=r['idx']; a,b=us[i],pu[i]
    if b is None or a==b: continue
    k=tuple(sorted((a,b))); E1[k]-=1; q=min(max(p,1e-3),1-1e-3); E2[k]+=np.log((1-q)/q)
dirg=np.where(y==0,1,np.where(y==1,-1,0)); fa=y<2
# phe thật: mỗi người lấy chiều đa số thật; "cụm" = thành phần liên thông của đồ thị trả lời
_,compS=part(E1); maj=collections.Counter()
for u,d in zip(us,dirg): maj[u]+=d
camps={'phe THẬT':(np.array([np.sign(maj[u]) for u in us]).astype(int),compS),'phe M2':part(E2),'phe luật':(part(E1)[0],compS)}
rng=np.random.default_rng(0)
print(f'### {ds} {SP}: {fa.sum()} bài F/A, đúng hướng từng bài / tỉ lệ cụm định hướng đúng (chỉ cụm có cả 2 phe hoặc ≥3 bài F/A)')
wN=1-np.mean([p[:,2] for p in P['LRKF']],0)      # trọng số "có lập trường" (không dùng nhãn)
groups={}
for nm,(s,c) in camps.items():
    G=[]
    for k in np.unique(c[c>=0]):
        m=np.where(c==k)[0]; o=(dirg[m]*s[m]).sum()
        if fa[m].sum()>=3 and o!=0: G.append((m,np.sign(o)))
    groups[nm]=G; print(f'  {nm}: {len(G)} cụm, độ thuần {100*sum(((dirg[m]*s[m])*o==1).sum() for m,o in G)/sum((fa[m]&(s[m]!=0)).sum() for m,o in G):.1f}%')
print(f'  {"nguồn":<24}{"từng bài":>9} | '+' | '.join(f'{k}: tổng / hiệu TB phe' for k in camps))
for k,d in ev.items():
    out=[]
    for nm,(s,c) in camps.items():
        a=b=0
        for m,o in groups[nm]:
            w=wN[m]; t=(w*s[m]*d[m]).sum(); a+=np.sign(t)==o
            p1,p2=s[m]>0,s[m]<0
            df=(np.average(d[m][p1],weights=w[p1]) if p1.any() else 0)-(np.average(d[m][p2],weights=w[p2]) if p2.any() else 0); b+=np.sign(df)==o
        g=len(groups[nm]); out.append(f'{100*a/g:14.1f} / {100*b/g:.1f}')
    print(f'  {k:<24}{100*np.mean((d[fa]>=0)==(dirg[fa]>0)):9.1f} | '+' | '.join(out))
# C: điểm hoà vốn: hướng cụm đúng với xác suất q, Neutral theo LRKF
def mf(p): 
    r=0
    for c in range(3): tp=((p==c)&(y==c)).sum(); r+=2*tp/max((p==c).sum()+(y==c).sum(),1)
    return 100*r/3
print('  ĐIỂM HOÀ VỐN: Macro-F1 3 lớp nếu mỗi cụm định hướng đúng với xác suất q (200 lần gieo, TB các seed LRKF)')
base=np.mean([mf(p.argmax(1)) for p in P['LRKF']]); print(f'    LRKF {base:.2f}')
for nm,(s,c) in camps.items():
    big={int(c[m[0]]):o for m,o in groups[nm]}; row=[]
    for q in(.5,.6,.65,.7,.75,.8,.9,1.):
        v=[]
        for t in range(200 if q<1 else 1):
            fl={k:(o if rng.random()<q else -o) for k,o in big.items()}
            p=P['LRKF'][t%len(P['LRKF'])]
            o=np.array([fl.get(int(k),0) for k in c]); dd=np.where((o!=0)&(s!=0),o*s,np.where(p[:,0]>=p[:,1],1,-1))
            v.append(mf(np.where(p.argmax(1)==2,2,np.where(dd>0,0,1))))
        if q==1: v=[mf(np.where(p.argmax(1)==2,2,np.where(np.where((o!=0)&(s!=0),o*s,np.where(p[:,0]>=p[:,1],1,-1))>0,0,1))) for p in P['LRKF']]
        row.append(f'{q:.2f}:{np.mean(v):.1f}')
    print(f'    {nm:<9}','  '.join(row))
