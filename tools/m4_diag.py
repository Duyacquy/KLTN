# -*- coding: utf-8 -*-
"""CHẨN ĐOÁN M4 sau khi ZS trượt G0 (docs/KET_QUA_M4.txt). CHỈ train ngoài mẫu + dev, không đọc file test.
  (1) tính lại G0 bằng code độc lập với m4_local.py; (2) epoch khác có cứu được không; (3) 5 mô hình có đồng ý nhau không;
  (4) M4 có học lại tín hiệu của mốc B3/B4 không; (5) con số ZS dev 'mềm, LRKF + M4' so với hướng NGẪU NHIÊN theo chủ đề (200 lần).
Chạy: python -X utf8 tools/m4_diag.py > results/m4_diag_output.txt      (10 tiến trình)"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import collections, itertools, json, sys
from multiprocessing import Pool
import numpy as np
from scipy.stats import binomtest
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace('\\', '/') + '/'
F = {'zscsd': 'data/ZS-CSD/%s_data.json', 'stance': 'data/Stanceosaurus_reconstructed_dialogues/%s_conversations.json'}


def hits(rows):
    d=collections.defaultdict(lambda:([],[]))
    for t,y,g in rows:
        if y<2: d[t][y].append(g)
    return {t:sum(a)/len(a)-sum(b)/len(b) for t,(a,b) in d.items() if len(a)>1 and len(b)>1}


def part_a():
    for ds in F:
        raw={s:json.load(open(R+F[ds]%s,encoding='utf-8')) for s in('train','dev')}; print('###',ds); keep={}
        for v in('bai','phe'):
            m=json.load(open(R+f'results/m4_dump/m4_dump_{ds}_{v}.json',encoding='utf-8')); rt=[(raw['train'][i]['target'],int(raw['train'][i]['label']),g) for i,g in zip(m['train']['idx'],m['train']['g'])]; G=np.array(m['dev']['g']); rd=[(raw['dev'][i]['target'],int(raw['dev'][i]['label']),g) for i,g in zip(m['dev']['idx'],G.mean(0))]
            a,b=hits(rt),hits(rd); k=sum(x>0 for x in [*a.values(),*b.values()]); n=len(a)+len(b); keep[v]={**a,**b}
            fa=[(y==0)==(g>0) for _,y,g in rt if y<2]; ep=np.array([[e['hits'] for e in l] for l in m['log']]).sum(0)
            S=np.array([[x>0 for x in hits([(raw['dev'][i]['target'],int(raw['dev'][i]['label']),g) for i,g in zip(m['dev']['idx'],q)]).values()] for q in G]); ag=np.mean([(S[i]==S[j]).mean() for i,j in itertools.combinations(range(5),2)]); co=np.mean([np.corrcoef(G[i],G[j])[0,1] for i,j in itertools.combinations(range(5),2)])
            print(f"  {v}: tính lại độc lập {k}/{n}, p hai phía so may rủi {binomtest(k,n).pvalue:.3f} | từng bài train ngoài mẫu {100*np.mean(fa):.1f}% | tổng đúng theo epoch (train ngoài mẫu /{len(a)}): {ep.tolist()} | dev: 5 mô hình cùng hướng {100*ag:.0f}% số chủ đề, tương quan điểm {co:.2f}, từng mô hình đúng {S.sum(1).tolist()}")
        b=json.load(open(R+f'results/m4_dump/m4_base_{ds}.json')); 
        for key in('dien_khuyet','dong_cung'):
            h={}
            for s in('train','dev'): h.update(hits([(raw[s][i]['target'],int(raw[s][i]['label']),g) for i,g in zip(b[s]['idx'],b[s][key])]))
            ts=[t for t in keep['bai'] if t in h]; print(f"  cùng hướng với {key}: bai {100*np.mean([(keep['bai'][t]>0)==(h[t]>0) for t in ts]):.0f}%, phe {100*np.mean([(keep['phe'][t]>0)==(h[t]>0) for t in ts]):.0f}% (may rủi ≈ 50%)")


def control(part, n=20):
    """Hướng M4 (|g| giữ nguyên) bị đảo dấu ngẫu nhiên theo từng chủ đề, chạy lại y hệt pipeline dev của m4_local.py."""
    argv, sys.argv = sys.argv, ['x']; sys.path.insert(0, R + 'tools'); import m4_local as L; sys.argv = argv
    d = L.Data('zscsd'); X = d.split('dev'); g = d.m4('bai', 'dev'); ts = np.unique(X['tg']); rng = np.random.default_rng(100 + part)
    f = lambda q: float(np.mean([L.macro(p, X['y']) for p in L.fit_params(d, q)[1]]))
    real = f(g) if part == 0 else None; out = []
    for _ in range(n):
        fl = dict(zip(ts, rng.choice([-1, 1], len(ts)))); out.append(f(g * np.array([fl[t] for t in X['tg']])))
    return real, out


if __name__ == '__main__':
    part_a()
    with Pool(10) as p:
        rs = p.map(control, range(10))
    real, r = rs[0][0], np.array([v for _, o in rs for v in o])
    print(f"### ZS dev, 'mềm, LRKF + M4': thật {real:.2f} | hướng ngẫu nhiên theo chủ đề ({len(r)} lần): TB {r.mean():.2f} ± {r.std():.2f}, 2.5–97.5% [{np.percentile(r, 2.5):.2f}, {np.percentile(r, 97.5):.2f}], tỉ lệ ≥ thật {100 * (r >= real).mean():.1f}%")
