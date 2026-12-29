# -*- coding: utf-8 -*-
"""VÒNG 2, phép đo 1: thời gian GPU thật của mỗi lần huấn luyện (suy từ giờ ghi file trong zip Kaggle) và ước tính cho vòng 2. Không đọc file *_test_*.
  python -X utf8 tools/g2_v2_pretest/1_time.py"""
import datetime as dt, json, os, zipfile
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'
G2 = lambda ds: next(p for p in (f'{R}results/g2_dump/g2_{ds}_V1V2.zip', f'{R}g2_{ds}_V1V2.zip') if os.path.exists(p)); NETS = ('N0', 'N1E', 'N1D', 'N2D', 'N3E', 'N3D')
for ds in ('zscsd', 'stance'):
    G = {}
    for f, pre in ((G2(ds), f'g2_{ds}_'), (f'{R}results/bt_dump/bt_{ds}_A.zip', f'bt_{ds}_'), (f'{R}results/bt_dump/bt_{ds}_B.zip', f'bt_{ds}_')):
        z = zipfile.ZipFile(f); I = sorted((dt.datetime(*i.date_time), i.filename) for i in z.infolist() if i.filename.startswith(pre))
        for (a, _), (b, n) in zip(I, I[1:]):               # lần đầu của mỗi phiên không có mốc bắt đầu nên bỏ
            k = n[len(pre):-5]; k = '_'.join(k.split('_')[:2]) if k[:2] == 'S_' else k.split('_')[0]; G.setdefault(k, []).append(((b - a).total_seconds() / 60, len(json.loads(z.read(n))['log'])))
    per = lambda ks: sum(m for k in ks for m, _ in G[k]) / sum(e for k in ks for _, e in G[k]); ep = lambda k: np.mean([e for _, e in G[k]]); t4, t5 = per(['N0']), per(['S_cung', 'S_mem', 'S_deu']); t3 = 2 * t4 - t5
    print(f'\n### {ds}'); [print(f'  {k:<7} {len(v):>2} lần đo được, TB {np.mean([m for m, _ in v]):5.1f} phút, {ep(k):.1f} epoch') for k, v in G.items()]
    th = 10 * sum(np.mean([m for m, _ in G[k]]) for k in NETS) * t3 / t4 / 60
    print(f'  phút / epoch của N0: học 5 phần {t5:.2f}, 4 phần {t4:.2f}, 3 phần (ngoại suy) {t3:.2f}')
    print(f'  ƯỚC TÍNH vòng 2: 60 mạng thầy (học 3 phần) {th:.1f} giờ | 15 học trò nhãn mềm {15 * ep("S_mem") * t4 / 60:.1f} giờ | 15 học trò làm mượt đều {15 * ep("S_deu") * t4 / 60:.1f} giờ')
