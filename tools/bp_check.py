# -*- coding: utf-8 -*-
"""LAN TRUYỀN NIỀM TIN CÓ HỘI TỤ KHÔNG? (2026-12-28, SAU khi mở test). Chỉ đổi SỐ VÒNG của cùng công thức, để biết số đã báo có phụ thuộc chỗ dừng không.
Không chọn số vòng theo kết quả; số chính thức vẫn là 40 vòng như bản đóng băng.
  python -X utf8 tools/bp_check.py zscsd|stance     (khoảng 1 phút)"""
import json, os, sys
import numpy as np
ds = sys.argv[1]; sys.argv = sys.argv[:1]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import final_test as F                                           # noqa: E402
import bt_local as L                                             # noqa: E402
bp0 = F.bp; fz = json.load(open(F.FREEZE, encoding='utf-8'))['he'][ds]; W = (fz['w1'], fz['w2'], fz['sd1'], fz['sd2']); DV, TS = F.Data(ds, 'dev', W), F.Data(ds, 'test', W); h = fz['he'][F.FULL]
print(f'\n### {F.NAME[ds]}\n  {"số vòng":<9}{"dev, tham số đóng băng":>24}{"dev, chọn chéo lại":>20}{"TEST, tham số đóng băng":>25}{"bậc thang N5 ngoài mẫu":>24}{"N5 − N0":>26}{"N5 − N4":>26}   thay đổi lớn nhất ở vòng cuối (test)')
dump = L.load_dumps(f'{L.ROOT}/results/bt_dump_sua', ds, False)
for it in (20, 30, 40, 50, 80, 200):
    f = lambda u, c, G, it=it: bp0(u, c, G, it); F.bp = L.bp = f; sc = lambda D: np.mean([F.macro(p, D.S.y) for p in F.decode(D, D.E, D.O[F.FULL], h['sd_dev'], h['tham_so'])])
    sd = [float(o.std()) for o in DV.O[F.FULL]]; cv = np.mean([F.macro(p, DV.S.y) for p in L.cross_dev(F.grid(DV, DV.E, DV.O[F.FULL], sd, F.S1), DV.S.y, DV.S.t)])
    X = L.Ladder(ds, dump, False); B = F.Boot(X.T.y, X.T.t); q = {n: B.f1(X.pred[n]) for n in ('N0', 'N4', 'N5')}; a, c, k, t = h['tham_so']
    hu = np.bincount(TS.S.U, a * TS.E[0] * TS.O[F.FULL][0] / h['sd_dev'][0], minlength=TS.S.nu); gap = np.abs(bp0(hu, c, TS.G[0], it + 1) - bp0(hu, c, TS.G[0], it)).max()
    print(f'  {it:<9}{sc(DV):>24.2f}{cv:>20.2f}{sc(TS):>25.2f}{q["N5"][0]:>24.2f}{F.fmt(q["N5"] - q["N0"])[0]:>26}{F.fmt(q["N5"] - q["N4"])[0]:>26}   {gap:.0e}' + ('   <- số đã báo' if it == 40 else ''), flush=True)
