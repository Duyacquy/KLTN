# Thử trước E (DEV): chặn trên/dưới cho tiêu chí. (1) hướng theo CHỦ ĐỀ của LRKF với phe M2 so may rủi; (2) mô phỏng: M4 đúng q% chủ đề, giải mã MỀM -> Macro-F1; (3) phần hướng do gốc / độ sâu 1.
import sys,json,collections; import os; src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'6_pipeline.py'),encoding='utf-8').read()
exec(src[:src.index("print(f'### {ds} dev: probe")])       # dùng lại phần nạp dữ liệu + bp
comp=np.arange(nu)
def f(a):
    while comp[a]!=a: a=comp[a]
    return a
for a,b in e: comp[f(a)]=f(b)
c=np.array([f(u) for u in U]); print(f'### {ds} dev | số cụm có ≥3 bài F/A: {sum(fa[c==k].sum()>=3 for k in np.unique(c))}, cụm lớn nhất/chủ đề chiếm {100*np.mean([collections.Counter(c[(tg==t)&fa]).most_common(1)[0][1]/((tg==t)&fa).sum() for t in ts if ((tg==t)&fa).any()]):.0f}% bài F/A')
base=[np.array([v['P'] for v in d]).argmax(1) for d in D]; b0=np.mean([mf(p,slice(None)) for p in base]); r=np.random.default_rng(1); un=np.unique(c); out=[]
# bằng chứng tổng hợp: nhãn hướng thật × nhiễu, dấu đúng theo CỤM với xác suất q
for q in (.5,.6,.65,.7,.75,.8,.85,.9,1.):
    v=[]; dr=[]
    for it in range(24):
        sg=dict(zip(un,np.where(r.random(len(un))<q,1,-1))); s=np.array([sg[k] for k in c]); g=dg*fa*s*1.0; keep=r.random(len(y))<.35; ev=g*keep; P_=base[it%len(D)]     # chỉ 35% bài có bằng chứng
        H=bp(np.bincount(U,.5*ev,minlength=nu),1.)[U]; l=np.array([v_['P'][0]-v_['P'][1] for v_ in D[it%len(D)]]); p=np.where(P_==2,2,np.where(np.where(abs(H)>1e-6,H,l)>=0,0,1)); v.append(mf(p,slice(None))); dr.append(((p==0)==(y==0))[fa&(p<2)].mean())
    out.append(f'{q:.2f}: {np.mean(v):.1f} ({100*np.mean(dr):.0f}%)')
print(f'  LRKF {b0:.2f} | mềm, hướng cụm đúng q -> Macro-F1 (đúng hướng): ','  '.join(out))
dep=np.array([x['dep'] for x in raw]); print('  đúng hướng LRKF theo độ sâu 0/1/≥2:',[round(100*np.mean([((p==0)==(y==0))[fa&(p<2)&m].mean() for p in base]),1) for m in (dep==0,dep==1,dep>=2)],'| số bài F/A',[int((fa&m).sum()) for m in (dep==0,dep==1,dep>=2)])
