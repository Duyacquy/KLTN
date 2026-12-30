# -*- coding: utf-8 -*-
"""HỌC TRÒ THẾ HỆ HAI, độ nhạy của tiêu chí (dùng sai số đo ở 5_power.py; học trò 3 bản, chấm trên train ngoài mẫu).   python -X utf8 tools/g3_pretest/10_power2.py"""
import json, os
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); s = [np.hypot(v['f1_cd'], v['f1_hl']) for v in (json.load(open(f'{R}/results/g3_pretest/5_{d}.json', encoding='utf-8')) for d in ('zscsd', 'stance'))]; rng = np.random.default_rng(0); n = 400000
print(f'sai số chuẩn của hiệu F1: ZS {s[0]:.2f}, Stance {s[1]:.2f}, TB hai bộ {np.hypot(*s) / 2:.2f}\n{"tăng thật ZS / Stance":<24}{"ZS > 0 (chạy tiếp)":>20}{"> 0 cả 2 bộ":>14}{"ĐẠT":>8}')
for a, b in ((0, 0), (.3, .3), (.5, .5), (1, 0), (0, 1), (1, 1), (1.5, 1.5)): x, y = a + rng.normal(size=n) * s[0], b + rng.normal(size=n) * s[1]; k = (x > 0) & (y > 0); print(f'{f"{a} / {b}":<24}{(x > 0).mean():>20.2f}{k.mean():>14.2f}{(k & (x + y >= 2)).mean():>8.2f}')
