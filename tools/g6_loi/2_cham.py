# -*- coding: utf-8 -*-
"""Mở nhãn thật + đầu ra mạng cho 200 bài đã đọc mù. Tỉ lệ từng loại câu, mạng sai ở loại nào, trần nếu sửa hết câu mỉa mai. Chỉ dev + train ngoài mẫu, không đọc test."""
import json, os, re, sys, collections
import numpy as np
sys.path.insert(0, 'tools/g5_pretest'); from chung import *
O = 'results/g6_loi/'; key = json.load(open(O + 'dap_an.json')); doc = {}
for x in re.findall(r'(\d+) (M1|M2|H|T|I|N|L) ([FAN])(?=[;\n])', open(O + 'toi_doc.txt', encoding='utf-8').read()): doc[int(x[0])] = (x[1], 'FAN'.index(x[2]))
assert len(doc) == len(key) == 200
D, T = L.Split('zscsd', 'dev'), L.Split('zscsd', 'train'); LOAI = ['T', 'I', 'H', 'M1', 'M2', 'N', 'L']; TEN = dict(T='nói thẳng', I='nói ngầm', H='hỏi tu từ', M1='châm chọc, ý lộ', M2='mỉa mai, nghĩa ngược', N='dựa câu cha', L='không nói về chủ đề')
pd = {'hoc tro': [E[b].argmax(1) for b, E in vong1('zscsd', D)['mem']]}; sd = {'hoc tro': [(E[b][:, 0] > E[b][:, 1]) for b, E in vong1('zscsd', D)['mem']]}
for n, P in baseline('zscsd', D).items(): pd[n] = [p.argmax(1) for p in P]; sd[n] = [p[:, 0] > p[:, 1] for p in P]
oof = ngoai_mau('zscsd', T); assert not np.isnan(oof[0]).any(); pt = [o.argmax(1) for o in oof]; st = [o[:, 0] > o[:, 1] for o in oof]
R = []
for i, sp, idx, y in key:
    S = D if sp == 'dev' else T; j = S.pos[idx]; assert S.y[j] == y; k, m = doc[i]
    r = dict(i=i, sp=sp, t=S.t[j], k=k, m=m, y=y); src = {n: (pd[n], sd[n]) for n in pd} if sp == 'dev' else {'hoc tro': (pt, st)}
    for n, (p, s) in src.items(): r[n] = [int(q[j]) for q in p]; r['s' + n] = [int(not q[j]) for q in s]
    R.append(r)
g = np.random.default_rng(0)
def ci(f, R, B=2000):
    by = collections.defaultdict(list); [by[(r['sp'], r['t'])].append(r) for r in R]; c = list(by.values()); v = []
    for _ in range(B): v.append(f([r for q in g.integers(0, len(c), len(c)) for r in c[q]]))
    v = np.array(v, float); v = v[~np.isnan(v)]; return f'{f(R):.1f} [{np.percentile(v, 2.5):.1f}, {np.percentile(v, 97.5):.1f}]'
print('1) TỈ LỆ TỪNG LOẠI CÂU (%, CI theo chủ đề)            dev100   train100')
for k in LOAI + ['M1+M2']:
    s = k.split('+'); f = lambda Q: 100 * np.mean([r['k'] in s for r in Q]); print(f'   {TEN.get(k, "MỈA MAI + CHÂM CHỌC"):24s} {ci(f, R):22s} {f([r for r in R if r["sp"] == "dev"]):6.0f} {f([r for r in R if r["sp"] == "train"]):8.0f}   nhãn thật F/A/N {np.bincount([r["y"] for r in R if r["k"] in s], minlength=3).tolist()}')
print('\n2) Người đọc (LLM) khớp nhãn thật (%):', ' | '.join(f'{k} {100 * np.mean([r["m"] == r["y"] for r in R if r["k"] == k]):.0f}' for k in LOAI), '| chung', f'{100 * np.mean([r["m"] == r["y"] for r in R]):.0f}')
q = [r for r in R if r['y'] < 2 and r['m'] < 2]; print('   Bài thật có lập trường và tôi đọc ra lập trường: đúng phía', ' | '.join(f'{k} {sum(r["m"] == r["y"] for r in q if r["k"] == k)}/{sum(r["k"] == k for r in q)}' for k in LOAI))
print('\n3) MẠNG SAI Ở LOẠI NÀO (% bài sai, trung bình 3 seed)\n   ' + 'loại'.ljust(24) + ' n(200)  học trò (dev+train ngoài mẫu)'.ljust(38) + '  dev100: học trò  SITPCL  St-base  LRKF')
G = [('T', 'T'), ('I', 'I'), ('H', 'H'), ('M1', 'M1'), ('M2', 'M2'), ('N', 'N'), ('L', 'L'), ('MỈA MAI (M1+M2)', 'M1 M2'), ('CÒN LẠI', 'T I H N L')]
for n, s in G:
    s = s.split(); Q = [r for r in R if r['k'] in s]; f = lambda Z, m='hoc tro': 100 * np.mean([np.mean([p != r['y'] for p in r[m]]) for r in Z]) if Z else np.nan
    d = [r for r in Q if r['sp'] == 'dev']; print(f'   {TEN.get(n, n):24s} {len(Q):4d}   {ci(f, Q):28s}      ' + '  '.join(f'{f(d, m):6.1f}' for m in pd), f'  (n={len(d)})')
print('\n4) RIÊNG VIỆC CHỌN PHÍA: bài thật có lập trường, ép mạng chọn ủng hộ/phản đối, % đúng (50 = tung xu)')
for n, s in G:
    s = s.split(); Q = [r for r in R if r['k'] in s and r['y'] < 2]; f = lambda Z, m='hoc tro': 100 * np.mean([np.mean([p == r['y'] for p in r['s' + m]]) for r in Z]) if Z else np.nan
    d = [r for r in Q if r['sp'] == 'dev']; print(f'   {TEN.get(n, n):24s} {len(Q):4d}   {ci(f, Q) if len(Q) > 3 else "":28s}      ' + '  '.join(f'{f(d, m):6.1f}' for m in pd))
print('\n5) TỔNG SỐ LỖI CỦA HỌC TRÒ CHIA THEO LOẠI (%)'); e = collections.Counter(); tot = 0; w = collections.Counter()
for r in R:
    for p in r['hoc tro']:
        if p != r['y']: e[r['k']] += 1; tot += 1; w[(r['k'] in ('M1', 'M2'), 'sai phía' if p < 2 and r['y'] < 2 else 'bỏ sót' if p == 2 else 'thừa')] += 1
print('  ', ' | '.join(f'{TEN[k]} {100 * e[k] / tot:.0f}' for k in LOAI), '| tổng', tot); print('  ', {f'{"mỉa mai" if k[0] else "còn lại"} · {k[1]}': f'{100 * v / tot:.0f}%' for k, v in sorted(w.items(), reverse=True)})
print('\n6) NẾU SỬA ĐÚNG HẾT MỘT NHÓM CÂU (Macro-F1 trên 200 bài, học trò)'); y = np.array([r['y'] for r in R]); K = np.array([r['k'] for r in R])
b = np.mean([macro(y, np.array([r['hoc tro'][s] for r in R])) for s in range(3)]); print(f'   hiện tại {b:.1f}')
for n, s in G[:7] + [('MỈA MAI (M1+M2)', 'M1 M2'), ('L', 'L'), ('I H N (ngầm khác)', 'I H N')]:
    h = np.isin(K, s.split()); print(f'   sửa hết {TEN.get(n, n):24s} -> {np.mean([macro(y, np.where(h, y, np.array([r["hoc tro"][s2] for r in R]))) for s2 in range(3)]):.1f}')
dp = np.array([r['y'] < 2 for r in R]); f3 = []
for s in range(3): p = np.array([r['hoc tro'][s] for r in R]); f3.append(macro(y, np.where((p < 2) & dp, y, p)))
print(f'   chỉ sửa PHÍA (mọi loại câu)            -> {np.mean(f3):.1f}')
json.dump(R, open(O + '2_bang.json', 'w'))
