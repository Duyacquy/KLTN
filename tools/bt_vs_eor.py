# -*- coding: utf-8 -*-
"""HỆ E - O - R (3 PLM) SO VỚI MỐC N0 CỦA BẬC THANG, trên DEV. Xem SAU khi có kết quả bậc thang, không phải tiêu chí. Không đọc test.
Lưu ý: E - O - R học 100% chủ đề train, N0 học 80% (bất lợi cho N0); tham số của E - O - R chọn chéo trên dev, N0 chọn epoch trên dev.
  python -X utf8 tools/bt_vs_eor.py zscsd|stance     (khoảng 10 giây)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gp_dev as G                                               # noqa: E402
import bt_local as L                                             # noqa: E402
ds = sys.argv[1]; X = L.Ladder(ds, L.load_dumps(f'{L.ROOT}/results/bt_dump_sua', ds, False), False); assert (X.V.y == G.y).all()
S = {'E - O - R': G.run(G.EO, G.S1, G.one), 'N0': X.devp['N0'], 'N5': X.devp['N5']}
for n, fs in G.base.items():
    S[n] = [np.array([v['P'] for v in G.J(q)['dev']]).argmax(1) for q in fs]
B = L.Boot(G.y, G.tg); F = {k: np.mean([B.f1(p) for p in v], 0) for k, v in S.items()}
print(f'\n### {L.NAME[ds]} dev, Macro-F1 (TB các bản): ' + ', '.join(f'{k} {f[0]:.2f}' for k, f in F.items()))
for a, b in (('E - O - R', 'N0'), ('N5', 'N0'), ('N0', 'SITPCL'), ('N0', 'Stance-base'), ('N0', 'LRKF')):
    print(f'  {a:<10} − {b:<12} {L.fmt(F[a] - F[b])[0]}')
