# Nhãn mềm của thầy (train ngoài mẫu) mang bao nhiêu thông tin: (a) có LT? (b) phe nào? (c) cha-con cùng hay khác phe? Không test.
import sys,json,base64,numpy as np
sys.argv=sys.argv[:1]; sys.path.insert(0,'tools'); import bt_local as L
from sklearn.metrics import roc_auc_score
for ds in ('zscsd','stance'):
    ex=L.Split(ds,'train').ex; d=json.load(open(f'results/g2_soft/soft_{ds}.json',encoding='utf-8')); q=np.frombuffer(base64.b64decode(d['b64']),'<u2').reshape(-1,2)/65535; assert len(q)==len(ex)
    y=np.array([e['y'] for e in ex]); s=y<2; r=q[:,0]/q.sum(1); node={(e['target'],e['sents'],tuple(e['names'])):i for i,e in enumerate(ex)}; us=np.array([str(e['names'][-1]) for e in ex])
    par=np.array([node.get((e['target'],e['sents'][:-1],tuple(e['names'][:-1])),-1) if len(e['sents'])>1 else -1 for e in ex]); m=s&(par>=0); m[m]&=(y[par[m]]<2)&(us[m]!=us[par[m]]); g=r-.5; same=y[m]==y[par[m]]
    print(f"{ds}: AUC có LT {100*roc_auc_score(s,q.sum(1)):.1f} | AUC phe {100*roc_auc_score(y[s]==0,r[s]):.1f} | P(phe | có LT) lệch khỏi 0.5 TB {np.abs(g[s]).mean():.3f}, phần bài lệch > 0.2: {100*np.mean(np.abs(g[s])>.2):.0f}% | cha-con cùng phe suy từ nhãn mềm AUC {100*roc_auc_score(same,g[m]*g[par[m]]):.1f} ({m.sum()} cặp, thật cùng phe {100*same.mean():.0f}%)")
    print(f"    cặp cha-con mà nhãn mềm xếp KHÁC phe: {100*np.mean(g[m]*g[par[m]]<0):.0f}% (thật {100*np.mean(~same):.0f}%)")
