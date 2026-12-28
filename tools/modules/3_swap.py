# -*- coding: utf-8 -*-
"""MỔ XẺ MODULE (3): giữ nguyên mô hình cũ, chỉ THAY từng module hỏng ở phía sau. Nếu chẩn đoán đúng, cách sửa phải giúp CẢ BA mô hình.
Tham số suy luận (a, c, k, τ) chọn chéo 5 phần theo chủ đề trên DEV; không đọc test. THĂM DÒ, không phải kết quả cuối.
  python -X utf8 tools/modules/3_swap.py zscsd|stance     (khoảng 30 giây)"""
import os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace('\\', '/') + '/'; sys.path[:0] = [R + 'tools']; ds = sys.argv[1]
import gp_dev as G                                                                 # noqa: E402
from m1_hc_test import Boot, fmt                                                   # noqa: E402
B = Boot(G.y, G.tg); P0 = G.P1; f1 = lambda v: np.mean([B.f1(p) for p in v], 0); st = lambda v: np.mean([100 * (p == G.y)[(G.y < 2) & (p < 2)].mean() for p in v])
print(f"\n### {ds} dev, Macro-F1 (Δ so với chính mô hình đó, 95% theo chủ đề)\n  {'':50}" + ''.join(f'{k:^38}' for k in G.base)); T = {}
for k, fs in G.base.items():
    P = [np.array([v['P'] for v in G.J(q)['dev']], float) for q in fs]; run = list(range(len(P))); d = [np.log(p[:, 0] + 1e-6) - np.log(p[:, 1] + 1e-6) for p in P]; ev = [v / v.std() for v in d]; dc = [G.center(v, G.tg)[0] for v in d]
    G.P1 = [1 - p[:, 2] for p in P]; r = {'0. mô hình gốc': [p.argmax(1) for p in P]}
    r['1. chỉ chỉnh ngưỡng (đối chứng)'] = G.run(ev, G.S0, run); r['2. + mỗi người một phe'] = G.run(ev, G.SU, run); r['3. + quan hệ CÓ DẤU (R) thay đồ thị trung bình'] = G.run(ev, G.S1, run)
    r['4. + nguồn hướng ngoài mẫu (O) thay hướng của nó'] = G.run([G.EO[i] for i in run], G.S1, run); r['   chỉ O, không quan hệ, không người'] = G.run([G.EO[i] for i in run], G.S0, run)
    G.P1 = P0; r['   chỉ thay E, hướng giữ của nó'] = G.run(ev, G.S0, run); r['   thay E + R, hướng giữ của nó'] = G.run(ev, G.S1, run); r['   thay E + O, không quan hệ, không người'] = G.run([G.EO[i] for i in run], G.S0, run)
    r['5. + E riêng (= hệ đầy đủ E + O + R)'] = G.run([G.EO[i] for i in run], G.S1, run); f0 = f1(r['0. mô hình gốc'])
    for a, v in r.items(): F = f1(v); T.setdefault(a, []).append(f'{F[0]:.2f}' + ('' if a[0] == '0' else ' ' + fmt(F - f0)[0]) + f' h{st(v):.0f}')
for a, v in T.items(): print(f'  {a:50}' + ''.join(f'{x:^38}' for x in v))
print('  (h = % đúng hướng trong các bài được đoán có lập trường và thật sự có lập trường)')
