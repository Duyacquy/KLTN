# -*- coding: utf-8 -*-
"""Bốc ngẫu nhiên 200 bài ZS-CSD (100 dev, 100 train) để đọc MÙ và gán loại khó. Nhãn thật ghi riêng ra file, không in. Không đọc test."""
import json, os, random, sys
sys.path.insert(0, 'tools'); import bt_local as L
O = 'results/g6_loi/'; r = random.Random(612); out, key = [], []; i = 0
for sp in ('dev', 'train'):
    S = L.Split('zscsd', sp); c = {}; ex = list(S.ex); r.shuffle(ex); n = 0
    for e in ex:
        if c.get(e['target'], 0) >= (3 if sp == 'dev' else 2) or n == 100: continue
        c[e['target']] = c.get(e['target'], 0) + 1; n += 1; i += 1; k = len(e['sents']); out.append(f'#{i} 【{e["target"]}】'); key.append([i, sp, e['idx'], int(e['y'])])
        ten = {u: 'ABCDEFGHIJKLMNOP'[q] for q, u in enumerate(dict.fromkeys(e['names']))}
        for j, (s, u) in enumerate(zip(e['sents'], e['names'])):
            if j == 0 or j >= k - 4: out.append(f'  {">>" if j == k - 1 else "  "}{ten[u]}: {s[:130 if j == k - 1 else 75]}')
            elif j == k - 5: out.append('    …')
open(O + 'doc_mu.txt', 'w', encoding='utf-8').write('\n'.join(out)); json.dump(key, open(O + 'dap_an.json', 'w')); print(len(key), 'bài', sum(map(len, out)), 'chữ')
