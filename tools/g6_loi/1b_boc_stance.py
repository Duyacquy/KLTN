# -*- coding: utf-8 -*-
"""Bốc 80 bài Stanceosaurus (40 dev, 40 train) để đọc mù xem mỉa mai có là chuyện chung của cả hai bộ không. Không đọc test."""
import json, random, sys
sys.path.insert(0, 'tools'); import bt_local as L
r = random.Random(613); out, key, i = [], [], 0
for sp in ('dev', 'train'):
    S = L.Split('stance', sp); c = {}; ex = list(S.ex); r.shuffle(ex); n = 0
    for e in ex:
        if c.get(e['target'], 0) >= 2 or n == 40: continue
        c[e['target']] = c.get(e['target'], 0) + 1; n += 1; i += 1; key.append([i, sp, e['idx'], int(e['y'])]); out.append(f'#{i} 【{e["target"][:110]}】'); k = len(e['sents'])
        for j, s in enumerate(e['sents']):
            if j >= k - 2: out.append(f'  {">>" if j == k - 1 else "  "}{" ".join(s.split())[:190 if j == k - 1 else 90]}')
open('results/g6_loi/doc_mu_stance.txt', 'w', encoding='utf-8').write('\n'.join(out)); json.dump(key, open('results/g6_loi/dap_an_stance.json', 'w'))
