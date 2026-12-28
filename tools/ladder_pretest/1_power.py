# -*- coding: utf-8 -*-
"""BẬC THANG — ĐỘ NHẠY: chỉ dùng dev thì thấy được khác biệt cỡ nào? Chấm chéo trên train (mô hình chưa thấy chủ đề) thì sao? Chỉ dùng dự đoán DEV đã có, không đọc test.
Mô phỏng một lần chấm: bốc G chủ đề (có lặp) từ dev; mỗi phần chủ đề do một bản huấn luyện (seed) bốc ngẫu nhiên chấm -> gồm cả nhiễu chủ đề lẫn nhiễu huấn luyện.
In độ lệch chuẩn của Δ giữa hai mô hình; khác biệt nhỏ nhất thấy được (80% lực, CI 95%) ≈ 2.8 × ĐLC.
Cột 'chỉ dev' lấy TB 3 seed cố định nên THIẾU nhiễu huấn luyện, tức lạc quan hơn thực tế.
  python -X utf8 tools/ladder_pretest/1_power.py zscsd|stance     (khoảng 40 giây)"""
import json, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace('\\', '/') + '/'; J = lambda f: json.load(open(R + f, encoding='utf-8')); rng = np.random.default_rng(0); NS = 400
RAW = {'zscsd': 'data/ZS-CSD/dev_data.json', 'stance': 'data/Stanceosaurus_reconstructed_dialogues/dev_conversations.json'}; NG = {'zscsd': (45, 89), 'stance': (34, 110)}
def mac(y, p): K = np.zeros((3, 3)); np.add.at(K, (y, p), 1); return 100 * (2 * np.diag(K) / np.maximum(K.sum(0) + K.sum(1), 1)).mean()
def auc(y, s): return 100 * roc_auc_score(y, s) if 0 < y.mean() < 1 else np.nan
def sim(A, B, y, G, n, folds, metric, pool):
    """A, B: [bản huấn luyện][mẫu]. folds = 1: cả dev do TB các bản chấm; folds = 5: mỗi phần một bản riêng."""
    d = []
    for _ in range(NS):
        g = rng.integers(0, len(G), n)
        if folds == 1:
            ix = np.concatenate([G[i] for i in g]); d.append(np.mean([metric(y[ix], a[ix]) for a in A]) - np.mean([metric(y[ix], b[ix]) for b in B])); continue
        P = [np.concatenate([G[i] for i in g[f::folds]]) for f in range(folds)]; ra, rb = rng.integers(0, len(A), folds), rng.integers(0, len(B), folds)
        if pool: Y = np.concatenate([y[p] for p in P]); d.append(metric(Y, np.concatenate([A[r][p] for r, p in zip(ra, P)])) - metric(Y, np.concatenate([B[r][p] for r, p in zip(rb, P)])))
        else: w = [len(p) for p in P]; d.append(np.average([metric(y[p], A[r][p]) - metric(y[p], B[q][p]) for r, q, p in zip(ra, rb, P)], weights=w))
    return np.nanstd(d)
for ds in sys.argv[1:] or RAW:
    raw = J(RAW[ds]); y3 = np.array([int(x['label']) for x in raw]); t = np.array([x['target'] for x in raw]); G = [np.flatnonzero(t == q) for q in np.unique(t)]; L = {'zscsd': 'zh', 'stance': 'en'}[ds]; n1, n2 = NG[ds]
    print(f'\n### {ds}: khác biệt nhỏ nhất thấy được với 80% lực | chỉ dev ({n1} chủ đề, 3 seed) | chấm chéo, chỉ chủ đề train ngoài mẫu ({n2} nhóm chủ đề, 5 phần)')
    m1 = J(f'results/m1v2_dump/m1v2_dump_{ds}.json'); ix = np.array([r['idx'] for r in m1['meta']['dev']]); E = {}
    for v in ('tgt+par', 'ctx-all', 'chain'): E[v] = [np.array(m1['prob'][f'{v}|{s}']['dev'])[np.argsort(ix)] for s in m1['seeds']]
    ye = (y3 < 2).astype(int); pr = [('tgt+par', 'ctx-all'), ('ctx-all', 'chain')]; f = lambda n, k: 2.8 * np.mean([sim(E[a], E[b], ye, G, n, k, auc, False) for a, b in pr]); print(f'  AUC có lập trường      {f(n1, 1):5.1f} | {f(n2, 5):5.1f}')
    m2 = J(f'results/m2_dump/m2_dump_{ds}.json'); k = [i for i, r in enumerate(m2['meta']['dev']) if r['y'] is not None]; yr = np.array([m2['meta']['dev'][i]['y'] for i in k]); tr = np.array([raw[m2['meta']['dev'][i]['idx']]['target'] for i in k]); Gr = [np.flatnonzero(tr == q) for q in np.unique(tr)]
    Q = {v: [np.array(m2['prob'][f'{v}|{s}']['dev'])[k] for s in m2['seeds']] for v in ('pair', 'pair+ctx', 'pair+target')}; f = lambda n, z: 2.8 * np.mean([sim(Q[a], Q[b], yr, Gr, n, z, auc, False) for a, b in (('pair', 'pair+ctx'), ('pair', 'pair+target'))]); print(f'  AUC quan hệ phe        {f(n1, 1):5.1f} | {f(n2, 5):5.1f}')
    D = lambda fs: [np.array([v['P'] for v in J(q)['dev']]).argmax(1) for q in fs]; S = {'sit': D([f'results/sitpcl_dump/sitpcl_dump_{L}_seed{s}.json' for s in (42, 1234, 2025)]), 'stb': D([f'results/stbase_dump/stbase_dump_{L}_seed{s}.json' for s in (42, 1234, 2025)])}
    S['lrkf'] = D([f'results/scd_dump/scd_dump_zh_LRKFv1_seed{s}_p3.json' for s in (1234, 2025)] if L == 'zh' else [f'results/scd_dump/scd_dump_en_LRKFunified_seed{s}_p3.json' for s in (42, 1234, 2025)])
    f = lambda n, z: 2.8 * np.mean([sim(S[a], S[b], y3, G, n, z, mac, True) for a, b in (('sit', 'stb'), ('lrkf', 'stb'))]); print(f'  Macro-F1 (3 lớp)       {f(n1, 1):5.1f} | {f(n2, 5):5.1f}')
