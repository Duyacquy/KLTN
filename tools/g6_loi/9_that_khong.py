# -*- coding: utf-8 -*-
"""Tín hiệu hướng 70% có thật không? Đối chứng: (a) đảo chiều ngẫu nhiên từng chủ đề, (b) danh sách phủ định CŨ của repo (không có chữ tôi thêm sau khi nhìn tên chủ đề), (c) CI theo chủ đề, (d) C khác. tau = 9 (mọi chủ đề train nặng như nhau) để không có núm nào phải chọn. Không đọc test."""
import sys, re, numpy as np
sys.path.insert(0, 'tools/g6_loi'); import importlib.util
sp = importlib.util.spec_from_file_location('td', 'tools/g6_loi/8_tu_dong.py'); td = importlib.util.module_from_spec(sp); sp.loader.exec_module(td)
from sklearn.linear_model import LogisticRegression
A, B, XA, XB = td.A, td.B, td.XA, td.XB; CU = re.compile(r'反对|反感|讨厌|厌恶|排斥|不好|不应|不喜欢|不愿|质疑|没什么|抵制|不该|不支持|拒绝|不要|不用'); g = np.random.default_rng(0)
def dau(rx, t): return np.array([(-1) ** len(rx.findall(u)) for u in t])
def hoc(sa, sb, C=10):
    z = (A['y'] == 0) ^ (sa < 0); oa, ob = np.zeros(len(sa)), np.zeros(len(sb)); f = lambda i: LogisticRegression(C=C, max_iter=200, class_weight='balanced', solver='liblinear').fit(XA[i], z[i])
    for k in range(5): h = A['f'] == k; oa[h] = f(np.flatnonzero(~h & A['C'])).decision_function(XA[h])
    return oa * sa, f(np.flatnonzero(A['C'])).decision_function(XB) * sb
def tom(o, S, k): r = td.bang(o, S, td.near[k]); b = g.integers(0, len(r), (4000, len(r))); q = lambda j: f'{100 * r[:, j].mean():.1f} [{np.percentile(100 * r[b, j].mean(1), 2.5):.1f}, {np.percentile(100 * r[b, j].mean(1), 97.5):.1f}]'; return f'AUC phe {q(1)}, đúng hướng {q(2)} (n={len(r)})', r
for n, rx, C in (('danh sách mở rộng, C=10', td.PHU, 10), ('danh sách mở rộng, C=1', td.PHU, 1), ('danh sách CŨ, C=10', CU, 10), ('không đưa về cùng chiều', re.compile('ㅎ'), 10)):
    oa, ob = hoc(dau(rx, A['t']), dau(rx, B['t']), C); (a, ra), (b, rb) = tom(oa, A, 'train'), tom(ob, B, 'dev'); r = np.r_[ra, rb]; print(f'{n:26s} train {a} | dev {b} | gộp {100 * r[:, 2].mean():.0f}% của {len(r)}', flush=True)
r = []
for _ in range(12):
    m = {u: g.choice([-1, 1]) for u in set(A['t']) | set(B['t'])}; oa, ob = hoc(np.array([m[u] for u in A['t']]), np.array([m[u] for u in B['t']])); r.append([np.r_[td.bang(oa, A, td.near['train']), td.bang(ob, B, td.near['dev'])][:, j].mean() * 100 for j in (1, 2)])
r = np.array(r); print(f'đối chứng đảo chiều ngẫu nhiên (12 lần): AUC phe {r[:, 0].mean():.1f} ± {r[:, 0].std():.1f}, đúng hướng {r[:, 1].mean():.1f} ± {r[:, 1].std():.1f}, cao nhất {r[:, 1].max():.1f}')
