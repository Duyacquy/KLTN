# -*- coding: utf-8 -*-
"""Baseline sai kiểu gì mà ghép lại thì tăng? DEV + train ngoài mẫu, KHÔNG đọc test. python -X utf8 tools/g2_pretest/4_diag.py zscsd|stance"""
from common import *
import itertools, json
ds = sys.argv[1]; X_ = L.Ladder(ds, L.load_dumps(f'{L.ROOT}/results/bt_dump_sua', ds, False), False); T, D = X_.T, X_.V; y = D.y; LG = dict(zscsd='zh', stance='en')[ds]
soft = lambda o: np.exp(o - np.logaddexp.reduce(o, 1, keepdims=True)); J = lambda f: json.load(open(f'{L.ROOT}/results/{f}', encoding='utf-8'))
S = {'SITPCL': [f'sitpcl_dump/sitpcl_dump_{LG}_seed{s}.json' for s in (42, 1234, 2025)], 'Stance-base': [f'stbase_dump/stbase_dump_{LG}_seed{s}.json' for s in (42, 1234, 2025)],
     'LRKF': [f'scd_dump/scd_dump_zh_LRKFv1_seed{s}_p3.json' for s in (1234, 2025)] if ds == 'zscsd' else [f'scd_dump/scd_dump_en_LRKFunified_seed{s}_p3.json' for s in (42, 1234, 2025)]}
P = {n: [np.array([v['P'] for v in J(f)['dev']], float) for f in fs] for n, fs in S.items()}; P['N0'] = [soft(o) for o, _ in X_.dev['N0', '3L']]
def ece(p, y):
    c, h = p.max(1), p.argmax(1) == y; b = np.minimum((c * 10).astype(int), 9); return 100 * sum(abs(c[b == k].mean() - h[b == k].mean()) * (b == k).mean() for k in range(10) if (b == k).any())
print(f'\n### {L.NAME[ds]} DEV\n  {"":<13}{"đúng %":>8}{"tự tin %":>10}{"ECE":>7}{"tự tin ≥ 90% mà sai":>21}{"hai seed đoán khác nhau":>25}{"  ... đảo ủng hộ/phản đối":>26}')
for n, v in P.items():
    ds_ = [((a.argmax(1) != b.argmax(1)).mean(), ((a.argmax(1) != b.argmax(1)) & (a.argmax(1) < 2) & (b.argmax(1) < 2)).mean()) for a, b in itertools.combinations(v, 2)]; q = [p.max(1) >= .9 for p in v]
    print(f'  {n:<13}{100 * np.mean([(p.argmax(1) == y).mean() for p in v]):>8.1f}{100 * np.mean([p.max(1).mean() for p in v]):>10.1f}{np.mean([ece(p, y) for p in v]):>7.1f}{100 * np.mean([(p.argmax(1) != y)[m].mean() for p, m in zip(v, q)]):>14.1f}% của {100 * np.mean([m.mean() for m in q]):.0f}%{100 * np.mean([d[0] for d in ds_]):>19.1f}%{100 * np.mean([d[1] for d in ds_]):>24.1f}%')
o = soft(X_.oof['N0', '3L'][0]); hit = o.argmax(1) == T.y; g = np.array([hit[T.t == t].mean() for t in np.unique(T.t)]); print(f'  N0 trên train NGOÀI MẪU: đúng {100 * hit.mean():.1f}%, tự tin {100 * o.max(1).mean():.1f}%, ECE {ece(o, T.y):.1f}; theo chủ đề đúng từ {100 * np.quantile(g, .1):.0f}% (10% thấp nhất) đến {100 * np.quantile(g, .9):.0f}%')
print('  loss huấn luyện N0 epoch đầu -> cuối: ' + ', '.join(f"{X_.d['N0', k]['log'][0]['loss']:.2f}->{X_.d['N0', k]['log'][-1]['loss']:.2f}" for k in range(5)) + ' | epoch được chọn: ' + ', '.join(str(max(X_.d['N0', k]['log'], key=lambda r: r['3L'])['epoch']) for k in range(5)))
