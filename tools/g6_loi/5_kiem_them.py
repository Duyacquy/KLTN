# -*- coding: utf-8 -*-
"""Kiểm thêm: (1) 3 baseline trên toàn bộ dev theo dấu hiệu bề mặt; (2) 200 bài: hiệu của từng hệ, được thêm bao nhiêu nếu mỉa mai dễ ngang câu thường; (3) lỗi của mọi hệ chia theo 4 loại gần với bài SITPCL. Không đọc test."""
import sys, io, contextlib, json, collections
import numpy as np
sys.path.insert(0, 'tools/g6_loi')
with contextlib.redirect_stdout(io.StringIO()): exec(open('tools/g6_loi/3_dau_hieu.py', encoding='utf-8').read().split('for sp, D in DS.items():')[0])
D = DS['dev']; y, C, h = D['y'], D['y'] < 2, D['k'] == 'mia'; SY = {'học trò': ([E[b] for b, E in vong1('zscsd', D['S'])['mem']])}; SY.update(baseline('zscsd', D['S']))
print('1) TOÀN BỘ DEV (2576 bài), câu có dấu hiệu mỉa mai so với câu còn lại')
for n, P in SY.items():
    p = np.array([q.argmax(1) for q in P]); ok = np.array([(q[:, 0] > q[:, 1]) == (y == 0) for q in P]); e = p != y
    print(f'   {n:12s} % sai: mỉa mai {100 * e[:, h].mean():.1f}, còn lại {100 * e[:, ~h].mean():.1f}, hiệu {ci(lambda i: 100 * (e[:, i][:, h[i]].mean() - e[:, i][:, ~h[i]].mean()), D)} | đúng phía ở câu có từ lập trường rõ {ci(lambda i: 100 * ok[:, i][:, (C & (D["k"] == "thang"))[i]].mean(), D)}')
RS = json.load(open('results/g6_loi/2_bang.json')); print('\n2) 200 BÀI TÔI ĐỌC')
for n in SY:
    m = 'hoc tro' if n == 'học trò' else n; Q = [r for r in RS if m in r]; by = collections.defaultdict(list)
    for r in Q: by[(r['sp'], r['t'])].append((r['k'] in ('M1', 'M2'), np.mean([p != r['y'] for p in r[m]])))
    c = list(by.values()); f = lambda q: 100 * (np.mean([b for a, b in q if a]) - np.mean([b for a, b in q if not a])); v = [f([x for j in g.integers(0, len(c), len(c)) for x in c[j]]) for _ in range(3000)]
    print(f'   {n:12s} n={len(Q)}: % sai ở câu mỉa mai − câu còn lại {f([x for q in c for x in q]):+.1f} [{np.nanpercentile(v, 2.5):+.1f}, {np.nanpercentile(v, 97.5):+.1f}]')
yy = np.array([r['y'] for r in RS]); M = np.array([r['k'] in ('M1', 'M2') for r in RS]); a, b = [], []
for s in range(3):
    p = np.array([r['hoc tro'][s] for r in RS]); w = np.flatnonzero(M & (p != yy)); k = max(0, round(((p != yy)[M].mean() - (p != yy)[~M].mean()) * M.sum())); a.append(macro(yy, p))
    for _ in range(100): c = p.copy(); j = g.permutation(w)[:k]; c[j] = yy[j]; b.append(macro(yy, c))
print(f'   học trò: Macro-F1 {np.mean(a):.1f} -> nếu câu mỉa mai dễ NGANG câu thường {np.mean(b):.1f}')
print('\n3) LỖI CỦA MỖI HỆ TRÊN DEV (% tổng số lỗi)')
for n, P in SY.items():
    t = collections.Counter()
    for q in P:
        p = q.argmax(1); t['nhầm phía'] += ((p != y) & (p < 2) & C).sum(); t['bỏ sót lập trường'] += ((p == 2) & C).sum(); t['suy diễn thừa (thật là trung lập)'] += ((p < 2) & ~C).sum()
    s = sum(t.values()); print(f'   {n:12s}', ' | '.join(f'{k} {100 * v / s:.0f}' for k, v in t.items()))
z = open('results/g6_loi/toi_doc_stance.txt', encoding='utf-8').read().split('\n')[1].split(); print(f'\n4) STANCEOSAURUS: {len(z)}/80 bài tôi đọc là mỉa mai/châm chọc ({100 * len(z) / 80:.0f}%)')
