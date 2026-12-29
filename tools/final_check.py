# -*- coding: utf-8 -*-
"""KIỂM LẠI KẾT QUẢ TEST bằng code viết riêng (SAU khi mở test, 2026-12-28). Không đổi hệ, tham số hay tiêu chí; không thử biến thể nào.
  (1) Tính lại hệ E - O - R trên test từ file gốc: đọc dữ liệu, đồ thị, lan truyền niềm tin (dạng xác suất, 200 vòng), Macro-F1 của sklearn.
  (2) So từng cặp trong 5 hệ của bảng chính: khác biệt nào vượt được nhiễu do chọn chủ đề?
  python -X utf8 tools/final_check.py     (dưới 1 phút)"""
import collections, itertools, json, zipfile
import numpy as np
from sklearn.metrics import f1_score
R = 'D:/KLTN/'; J = lambda f: json.load(open(R + f, encoding='utf-8')); Z = J('results/final/dong_bang.json')['he']; LG = dict(zscsd='zh', stance='en')
RAW = dict(zscsd='data/ZS-CSD/test_data.json', stance='data/Stanceosaurus_reconstructed_dialogues/test_conversations.json'); f1 = lambda y, p: 100 * f1_score(y, p, average='macro', labels=[0, 1, 2])
LR = dict(zscsd=[f'results/scd_dump/scd_dump_zh_LRKFv1_seed{s}_p3.json' for s in (1234, 2025)], stance=[f'results/scd_dump/scd_dump_en_LRKFunified_seed{s}_p3.json' for s in (42, 1234, 2025)])


def bp_prob(h, E):
    """Sum-product cho biến ±1: thông điệp là xác suất (2 trạng thái), viết theo định nghĩa, không dùng công thức tanh của tools/m4_local.py."""
    nb = collections.defaultdict(list); m = {}
    for (a, b), w in E.items():
        nb[a].append(b); nb[b].append(a); m[a, b] = m[b, a] = np.array([.5, .5])
    psi = {k: np.exp(np.clip(w, -3, 3) * np.array([[1, -1], [-1, 1]])) for k, w in E.items()}; phi = {u: np.exp(np.clip(h[u], -300, 300) * np.array([1., -1.]) - abs(h[u])) for u in nb}
    for _ in range(200):
        new, gap = {}, 0
        for (a, b), old in m.items():
            v = phi[a].copy()
            for c in nb[a]:
                if c != b:
                    v = v * m[c, a]; v = v / v.sum()
            q = v @ psi[(a, b) if (a, b) in psi else (b, a)]; q = q / q.sum(); new[a, b] = .5 * old + .5 * q; gap = max(gap, abs(new[a, b] - old).max())
        m = new
        if gap < 1e-9:
            break
    H = h.astype(float).copy()
    for u in nb:
        H[u] += sum(.5 * np.log(max(m[c, u][0], 1e-300) / max(m[c, u][1], 1e-300)) for c in nb[u])
    return H


for ds in ('zscsd', 'stance'):
    raw = J(RAW[ds]); n = len(raw); y = np.array([int(x['label']) for x in raw]); t = [x['target'] for x in raw]; nm = [[str(u) for u in (x.get('raw_usernames') or x['speakers'])] for x in raw]; z = Z[ds]; h = z['he']['E - O - R']; a, c, k, tau = h['tham_so']
    m1, m2, m4 = J(f'results/m1v2_dump/m1v2_dump_{ds}.json'), J(f'results/m2_dump/m2_dump_{ds}.json'), J(f'results/m4_dump/m4_test_{ds}_bai.json')['test']; cz = J(f'results/gp_dump/cloze_test_{ds}.json')['dien_khuyet']
    def cen(v):
        g = collections.defaultdict(list); [g[q].append(float(x)) for q, x in zip(t, v)]; return np.array([float(x) - np.mean(g[q]) for q, x in zip(t, v)])
    P = []
    for i in range(3):
        e = dict(zip([r['idx'] for r in m1['meta']['test']], m1['prob'][f'ctx-all|{m1["seeds"][i]}']['test'])); r = dict(zip([r['idx'] for r in m2['meta']['test']], m2['prob'][f'pair+ctx|{m2["seeds"][i]}']['test']))
        o = (z['w1'] * cen(m4['g'][i]) / z['sd1'] + z['w2'] * cen(cz) / z['sd2']) / h['sd_dev'][i]; uid = {}; hu = collections.defaultdict(float); E = collections.defaultdict(float)
        for j in range(n):
            u = uid.setdefault((t[j], nm[j][-1]), len(uid)); hu[u] += a * e[j] * o[j]
            if len(nm[j]) > 1 and nm[j][-2] != nm[j][-1]:
                v = uid.setdefault((t[j], nm[j][-2]), len(uid)); q = min(max(r[j], .02), .98); E[min(u, v), max(u, v)] += .5 * np.log((1 - q) / q)
        H = bp_prob(np.array([hu[u] for u in range(len(uid))]), {p: c * w for p, w in E.items()})
        P.append(np.array([2 if e[j] < tau else 0 if a * o[j] + k * H[uid[t[j], nm[j][-1]]] >= 0 else 1 for j in range(n)]))
    S = {'E - O - R': P, 'SITPCL': [np.array([v['P'] for v in J(f'results/sitpcl_dump/sitpcl_dump_{LG[ds]}_seed{s}.json')['test']]).argmax(1) for s in (42, 1234, 2025)], 'Stance-base': [np.array([v['P'] for v in J(f'results/stbase_dump/stbase_dump_{LG[ds]}_seed{s}.json')['test']]).argmax(1) for s in (42, 1234, 2025)],
         'LRKF': [np.array([v['P'] for v in J(f)['test']]).argmax(1) for f in LR[ds]], 'N0': []}
    with zipfile.ZipFile(f'{R}results/bt_dump_sua/bt_{ds}_A.zip') as zf:
        for q in range(5):
            d = json.loads(zf.read(f'bt_test_{ds}_N0_{q}.json'))['q']['3L']['test']; p = np.zeros(n, int); p[d['idx']] = np.argmax(d['out'], 1); S['N0'].append(p)
    print(f'\n### {ds} test, tính lại độc lập (Macro-F1 của sklearn, TB các bản): ' + ', '.join(f'{q} {np.mean([f1(y, p) for p in v]):.2f}' for q, v in S.items()))
    ts = sorted(set(t)); C = {q: np.zeros((len(v), len(ts), 3, 3)) for q, v in S.items()}; ti = np.array([ts.index(q) for q in t])
    for q, v in S.items():
        for i, p in enumerate(v):
            np.add.at(C[q][i], (ti, y, p), 1)
    W = np.random.default_rng(1).multinomial(len(ts), [1 / len(ts)] * len(ts), 4000).astype(float)
    def bs(q):
        K = np.einsum('bt,itjk->ibjk', W, C[q]); d = np.einsum('ibjj->ibj', K); return (200 * d / np.maximum(K.sum(2) + K.sum(3), 1e-9)).mean(2).mean(0)
    F = {q: bs(q) for q in S}; mean = {q: np.mean([f1(y, p) for p in v]) for q, v in S.items()}
    print('  Từng cặp (CI 95% bootstrap theo chủ đề, 4000 lần, seed khác):')
    for p, q in itertools.combinations(sorted(S, key=lambda q: -mean[q]), 2):
        lo, hi = np.percentile(F[p] - F[q], [2.5, 97.5]); print(f'    {p:<12} − {q:<12}{mean[p] - mean[q]:+.2f} [{lo:+.2f}, {hi:+.2f}]' + ('   <- CI không chứa 0' if lo > 0 or hi < 0 else ''))
