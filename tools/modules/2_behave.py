# -*- coding: utf-8 -*-
"""MỔ XẺ MODULE (2): trên dev, module THỰC SỰ làm được việc nó sinh ra để làm không? Chỉ DEV, không đọc test. TB các seed.
  python -X utf8 tools/modules/2_behave.py zscsd|stance     (vài giây)"""
import collections, json, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace('\\', '/') + '/'; sys.path[:0] = [R + 'tools']
from m1_hc_test import Boot, fmt                                                   # noqa: E402
ds = sys.argv[1]; J = lambda f: json.load(open(R + f, encoding='utf-8')); NM = lambda x: tuple(map(str, x.get('raw_usernames') or x['speakers']))
raw = J({'zscsd': 'data/ZS-CSD/dev_data.json', 'stance': 'data/Stanceosaurus_reconstructed_dialogues/dev_conversations.json'}[ds])
y = np.array([int(x['label']) for x in raw]); t = np.array([x['target'] for x in raw]); fa = y < 2; n = np.array([len(x['sentences']) for x in raw]); L = {'zscsd': 'zh', 'stance': 'en'}[ds]
SY = {'Stance-base': [f'results/stbase_dump/stbase_dump_{L}_seed{s}.json' for s in (42, 1234, 2025)], 'SITPCL': [f'results/sitpcl_dump/sitpcl_dump_{L}_seed{s}.json' for s in (42, 1234, 2025)],
      'LRKF': [f'results/scd_dump/scd_dump_zh_LRKFv1_seed{s}_p3.json' for s in (1234, 2025)] if L == 'zh' else [f'results/scd_dump/scd_dump_en_LRKFunified_seed{s}_p3.json' for s in (42, 1234, 2025)]}
if L == 'zh': SY['LRKF s1234'] = SY['LRKF'][:1]; SY['s1234 bỏ LRL'] = ['abl_dump_zh_noLRL_seed1234_p3.json']
P = {}
for k, fs in SY.items():
    P[k] = []
    for f in fs:
        d = J(f)['dev']; assert [v['label'] for v in d] == list(y) and [v['target'] for v in d] == list(t), f; P[k].append(np.array([v['P'] for v in d], float))
lo = lambda p: np.log(p[:, 0] + 1e-6) - np.log(p[:, 1] + 1e-6)
node = {}
for i, x in enumerate(raw): node.setdefault((x['target'], tuple(x['sentences']), NM(x)), i)
par = np.array([node.get((x['target'], tuple(x['sentences'][:-1]), NM(x)[:-1]), -1) if n[i] > 1 else -1 for i, x in enumerate(raw)]); same = np.array([n[i] > 1 and NM(x)[-1] == NM(x)[-2] for i, x in enumerate(raw)])
prev = np.full(len(y), -1)                                                          # lượt gần nhất của chính người viết, trên cùng đường đi
for i, x in enumerate(raw):
    u = NM(x)
    for j in range(n[i] - 2, -1, -1):
        if u[j] == u[-1]: prev[i] = node.get((x['target'], tuple(x['sentences'][:j + 1]), u[:j + 1]), -1); break
said = np.array([NM(x)[-1] in NM(x)[:-1] for x in raw])
c = np.flatnonzero((par >= 0) & ~same); cf = c[fa[c] & fa[par[c]]]; q = np.flatnonzero(prev >= 0); qf = q[fa[q] & fa[prev[q]]]
def mf(p, m):
    K = np.zeros((3, 3)); np.add.at(K, (y[m], p[m]), 1); return 100 * (2 * np.diag(K) / np.maximum(K.sum(0) + K.sum(1), 1)).mean()
def share(v):                                                                       # % phương sai nằm GIỮA các chủ đề
    u, k = np.unique(t, return_inverse=True); mu = (np.bincount(k, v) / np.bincount(k))[k]; return 100 * mu.var() / v.var()
def wc(a, b, g):                                                                    # tương quan trong từng chủ đề
    u, k = np.unique(g, return_inverse=True); z = lambda v: v - (np.bincount(k, v) / np.bincount(k))[k]; return 100 * np.corrcoef(z(a), z(b))[0, 1]
al = np.ones(len(y), bool); Q = [('Macro-F1', lambda p: mf(p.argmax(1), al)),
 ('ĐỒ THỊ: tương quan hướng cha-con (hai người khác nhau), trong chủ đề', lambda p: wc(lo(p)[cf], lo(p)[par[cf]], t[cf])),
 ('ĐỒ THỊ: đoán con KHÁC phe cha, %', lambda p: 100 * np.mean((lo(p)[cf] > 0) != (lo(p)[par[cf]] > 0))),
 ('ĐỒ THỊ: đúng hướng khi con ĐỒNG TÌNH cha, %', lambda p: 100 * np.mean(((lo(p) > 0) == (y == 0))[cf[y[cf] == y[par[cf]]]])),
 ('ĐỒ THỊ: đúng hướng khi con PHẢN ĐỐI cha, %', lambda p: 100 * np.mean(((lo(p) > 0) == (y == 0))[cf[y[cf] != y[par[cf]]]])),
 ('NGƯỜI NÓI: đoán ngược chính mình ở lượt trước, %', lambda p: 100 * np.mean((lo(p)[qf] > 0) != (lo(p)[prev[qf]] > 0))),
 ('NGƯỜI NÓI: Macro-F1 khi đã nói trước đó', lambda p: mf(p.argmax(1), said)), ('NGƯỜI NÓI: Macro-F1 khi nói lần đầu', lambda p: mf(p.argmax(1), ~said)),
 ('TẦM NHÌN: Macro-F1 chuỗi ≤ 3 lượt', lambda p: mf(p.argmax(1), n <= 3)), ('TẦM NHÌN: Macro-F1 chuỗi > 3 lượt', lambda p: mf(p.argmax(1), n > 3)),
 ('CHỦ ĐỀ: % phương sai của P(trung lập) nằm giữa các chủ đề', lambda p: share(p[:, 2])), ('CHỦ ĐỀ: % phương sai của hướng nằm giữa các chủ đề', lambda p: share(lo(p)))]
D = np.where(y == 0, 1., -1.); ref = {1: wc(D[cf], D[par[cf]], t[cf]), 2: 100 * np.mean(y[cf] != y[par[cf]]), 5: 100 * np.mean(y[qf] != y[prev[qf]]), 10: share((y == 2) * 1.), 11: share(np.where(fa, D, 0))}
print(f'\n### {ds} dev | cặp cha-con khác người {len(cf)}, cặp với lượt trước của chính mình {len(qf)}, đã nói trước đó {100 * said.mean():.1f}%, chuỗi > 3 lượt {100 * (n > 3).mean():.1f}%')
print(f"  {'':72}" + ''.join(f'{k:>14}' for k in SY) + '   nhãn thật')
for i, (k, f) in enumerate(Q): print(f'  {k:72}' + ''.join(f'{np.mean([f(p) for p in P[s]]):>14.1f}' for s in SY) + (f'{ref[i]:>12.1f}' if i in ref else ''))
B = Boot(y, t); F = lambda k: np.mean([B.f1(p.argmax(1)) for p in P[k]], 0)
for a, b in [('LRKF', 'Stance-base'), ('SITPCL', 'Stance-base')] + ([('LRKF s1234', 's1234 bỏ LRL')] if L == 'zh' else []): print(f'  Macro-F1 {a} − {b}: {fmt(F(a) - F(b))[0]}')
