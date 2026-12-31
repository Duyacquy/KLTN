# -*- coding: utf-8 -*-
"""Bốn cách khai thác nhanh các lỗi nêu trong bài SITPCL, đều chạy trên đầu ra đã có. Học tham số trên train ngoài mẫu, chấm trên dev. Không đọc test."""
import sys, io, contextlib
import numpy as np
sys.path.insert(0, 'tools/g6_loi')
with contextlib.redirect_stdout(io.StringIO()): exec(open('tools/g6_loi/3_dau_hieu.py', encoding='utf-8').read().split('for sp, D in DS.items():')[0])
import collections, json
B_ = baseline('zscsd', DS['dev']['S'])
print('(a) Câu mỉa mai có phải là DẤU HIỆU CÃI người trên không? (cặp cha - con khác người, nhãn thật đều có lập trường)')
for sp, D in DS.items():
    S = D['S']; lab_ = {(e['target'], tuple(e['sents'])): int(e['y']) for e in S.ex}; r = []
    for j, e in enumerate(S.ex):
        p = lab_.get((e['target'], tuple(e['sents'][:-1])))
        if p is not None and p < 2 and e['names'][-1] != e['names'][-2]: r.append((D['k'][j], int(e['y']), p))
    print(f'   {sp:5s}', ' | '.join(f'{TEN[a]}: con trung lập {100 * np.mean([y == 2 for k, y, p in r if k == a]):.0f}%, khác phe {100 * np.mean([y != p for k, y, p in r if k == a and y < 2]):.0f}% (n={sum(k == a and y < 2 for k, y, p in r)})' for a in TEN))
RS = json.load(open('results/g6_loi/2_bang.json')); rr = []
for r, (_, sp, i, _) in zip(RS, key):
    S = DS[sp]['S']; e = S.ex[S.pos[i]]; lab_ = DS[sp].setdefault('lab', {(x['target'], tuple(x['sents'])): int(x['y']) for x in S.ex}); p = lab_.get((e['target'], tuple(e['sents'][:-1])))
    if p is not None and p < 2 and r['y'] < 2 and e['names'][-1] != e['names'][-2]: rr.append((r['k'] in ('M1', 'M2'), r['y'] != p))
print(f'   200 bài tôi đọc: câu mỉa mai khác phe cha {sum(b for a, b in rr if a)}/{sum(a for a, _ in rr)}, câu còn lại {sum(b for a, b in rr if not a)}/{sum(not a for a, _ in rr)}')

print('\n(b) Mạng có bám GIỌNG BỰC TỨC để đoán "phản đối" không (nguyên nhân bài SITPCL nêu ở Figure 5)?  % phản đối trong số bài có lập trường')
GIAN = re.compile(r'\[(怒|怒骂|吐|费解|黑线|悲伤|失望|泪|哼|打脸)\]|垃圾|恶心|有病|傻|蠢|滚|脑残|智障|可怕|无语|烦|气死|不要脸|离谱|奇葩|坏|骂')
for sp, D in DS.items():
    h = np.array([bool(GIAN.search(e['sents'][-1])) for e in D['S'].ex]); C = D['y'] < 2; src = {'học trò': D['P']}
    if sp == 'dev': src.update({n: np.array([p.argmax(1) for p in P]) for n, P in B_.items()})
    print(f'   {sp:5s} có giọng bực {100 * h.mean():.0f}% bài | nhãn thật: có {100 * (D["y"][h & C] == 1).mean():.0f}, không {100 * (D["y"][~h & C] == 1).mean():.0f}', '|', ' | '.join(f'{n}: có {100 * np.mean([(p[h & (p < 2)] == 1).mean() for p in P]):.0f}, không {100 * np.mean([(p[~h & (p < 2)] == 1).mean() for p in P]):.0f}' for n, P in src.items()))

print('\n(c) Chỉnh lại xác suất riêng cho từng nhóm câu (mỉa mai / hỏi / rõ / còn lại), học trên train ngoài mẫu, chấm dev')
D, T = DS['dev'], DS['train']; lo = lambda q: np.log(np.maximum(q, 1e-9)); PT = [lo(sm(o)) for o in ngoai_mau('zscsd', T['S'])]; PD = [lo(sm(E[b])) for b, E in vong1('zscsd', D['S'])['mem']]
def hoc(P, y, G):
    W = np.zeros((G.max() + 1, 3)); 
    for _ in range(3):
        for a in range(len(W)):
            for c in range(3):
                z = []
                for v in np.linspace(-.6, .6, 13): V = W.copy(); V[a, c] = v; z.append(macro(y, (P + V[G]).argmax(1)))
                W[a, c] = np.linspace(-.6, .6, 13)[int(np.argmax(z))]
    return W
ix = {a: i for i, a in enumerate(TEN)}; Gt, Gd = np.array([ix[a] for a in T['k']]), np.array([ix[a] for a in D['k']]); b0, b1, b2 = [], [], []
for p, q in zip(PT, PD):
    b0.append(q.argmax(1)); b1.append((q + hoc(p, T['y'], Gt * 0)[Gd * 0]).argmax(1)); b2.append((q + hoc(p, T['y'], Gt)[Gd]).argmax(1))
bt = Boot(D['y'], D['t']); f = [np.mean([bt.f1(p) for p in b], 0) for b in (b0, b1, b2)]
for n, v in (('gốc', f[0]), ('chỉnh chung', f[1]), ('chỉnh theo nhóm câu', f[2])): print(f'   {n:22s} Macro-F1 {v[0]:.2f}   hiệu so với gốc {fmt(v - f[0])}')

print('\n(d) Hướng của cả chủ đề: bỏ phiếu bằng câu nào thì đúng? (% chủ đề mà tổng điểm phe của mạng cùng chiều nhãn thật; 50 = tung xu)')
def huong(D, w):
    r = []
    for m in D['m']:
        z = np.where(D['y'] == 0, 1., -1.) * (D['y'] < 2); r.append([np.sum((np.sign(m) * z * w)[D['t'] == u]) for u in dict.fromkeys(D['t'])])
    r = np.array(r); return 100 * np.mean((r > 0) + .5 * (r == 0))
for sp, D in DS.items():
    k = D['k']; print(f'   {sp:5s}', ' | '.join(f'{n} {huong(D, w.astype(float)):.0f}' for n, w in (('mọi câu', k == k), ('bỏ câu mỉa mai', k != 'mia'), ('bỏ mỉa mai + câu hỏi', ~np.isin(k, ['mia', 'hoi'])), ('chỉ câu có từ lập trường rõ', k == 'thang'), ('chỉ bài gốc', D['d'] == 0))))
# Mỉa mai không có dấu hiệu
print('\n(e) 200 bài: học trò sai (%) ở câu mỉa mai CÓ dấu hiệu / KHÔNG dấu hiệu / câu thường:', end=' '); z = collections.defaultdict(list)
for r, (_, sp, i, _) in zip(RS, key): z['còn lại' if r['k'] not in ('M1', 'M2') else 'có' if DS[sp]['k'][DS[sp]['S'].pos[i]] == 'mia' else 'không'].append(np.mean([p != r['y'] for p in r['hoc tro']]))
print({a: f'{100 * np.mean(v):.0f} (n={len(v)})' for a, v in z.items()}); by = collections.defaultdict(list); [by[(r['sp'], r['t'])].append((r['k'] in ('M1', 'M2'), np.mean([p != r['y'] for p in r['hoc tro']]))) for r in RS]; c = list(by.values()); v = []
for _ in range(3000): q = [x for j in g.integers(0, len(c), len(c)) for x in c[j]]; v.append(100 * (np.mean([b for a, b in q if a]) - np.mean([b for a, b in q if not a])))
print(f'   hiệu mỉa mai − còn lại: CI [{np.percentile(v, 2.5):+.1f}, {np.percentile(v, 97.5):+.1f}]')
