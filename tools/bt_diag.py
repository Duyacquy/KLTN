# -*- coding: utf-8 -*-
"""VÌ SAO V0 TRƯỢT? — xem SAU KHI thấy kết quả bậc thang (2026-12-28). KHÔNG phải tiêu chí, không thay kết luận của tools/bt_local.py. Không đọc test.
  (1) nhật ký huấn luyện N0; (2) Macro-F1 ngoài mẫu từng phần; (3) tính lại các hiệu có dính N0 khi bỏ những phần mà N0 bị sập.
  python -X utf8 tools/bt_diag.py     (vài giây)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bt_local as L                                             # noqa: E402

for ds in L.DS:
    d = L.load_dumps(f'{L.ROOT}/results/bt_dump', ds, False); X = L.Ladder(ds, d, False); T, V = X.T, X.V
    print(f'\n{"=" * 100}\n{L.NAME[ds]}\n{"=" * 100}\n(1) Nhật ký N0: loss từng epoch | Macro-F1 dev từng epoch | % bài dev N0 đoán (ủng hộ / phản đối / trung lập)')
    for k in L.K5:
        g = d['N0', k]['log']; c = np.bincount(X.devp['N0'][k], minlength=3) / V.n * 100
        print(f'  phần {k}: ' + ' '.join(f'{e["loss"]:.2f}' for e in g) + '  | ' + ' '.join(f'{e["3L"]:.1f}' for e in g) + f'  | {c[0]:.0f} / {c[1]:.0f} / {c[2]:.0f}')
    c = np.bincount(V.y, minlength=3) / V.n * 100; print(f'  nhãn thật dev: {c[0]:.0f} / {c[1]:.0f} / {c[2]:.0f}')
    print('    loss của N1E, N1D cùng phần, cùng seed:'); [print(f'      phần {k}: N1E ' + ' '.join(f'{e["loss"]:.2f}' for e in d['N1E', k]['log']) + '  | N1D ' + ' '.join(f'{e["loss"]:.2f}' for e in d['N1D', k]['log'])) for k in L.K5]
    q = {(r, k): v['log'][-1]['loss'] / v['log'][0]['loss'] for (r, k), v in d.items()}; o = sorted(q.items(), key=lambda t: -t[1])
    print(f'    loss epoch cuối / epoch đầu của cả {len(q)} lần huấn luyện, 4 lần cao nhất: ' + ', '.join(f'{r} phần {k} {v:.2f}' for (r, k), v in o[:4]))
    print('(2) Macro-F1 ngoài mẫu từng phần'); print('  ' + ' ' * 8 + ''.join(f'{"phần " + str(k):>9}' for k in L.K5))
    for n, p in X.pred.items():
        print(f'  {n:<8}' + ''.join(f'{L.macro(p[T.fold == k], T.y[T.fold == k]):>9.2f}' for k in L.K5))
    bad = [k for k in L.K5 if d['N0', k]['q']['3L']['score'] < 35]; ok = ~np.isin(T.fold, bad); print(f'(3) Phần N0 bị sập (dev < 35): {bad}')
    AE = {'N0': X.p0, 'N1': X.oof['N1E', 'E'][0][:, 0]}; pres = (T.y < 2).astype(int)
    for name, m in [('mọi phần', np.ones(T.n, bool))] + ([('bỏ phần sập', ok)] if bad else []):
        B = L.Boot(T.y[m], T.t[m]); F = {n: B.f1(p[m]) for n, p in X.pred.items()}; A = L.FoldAUC(pres[m], T.t[m], T.fold[m]); kk = [k for k in L.K5 if name == 'mọi phần' or k not in bad]
        print(f'  [{name}] N0 dev {np.mean([L.macro(X.devp["N0"][k], V.y) for k in kk]):.2f} (cần ≥ {L.V0[ds]}) | Macro-F1 ngoài mẫu: ' + ', '.join(f'{n} {f[0]:.2f}' for n, f in F.items()))
        print(f'     AUC có lập trường N1 − N0: {L.fmt(A(AE["N1"][m]) - A(AE["N0"][m]))[0]}')
        for a, b in (('N1', 'N0'), ('N2', 'N0'), ('N5', 'N0'), ('N5', 'N0 + τ'), ('N5', 'N1'), ('N5', 'N2'), ('N3', 'N2')):
            print(f'     Macro-F1 {a} − {"(" + b + ")" if "+" in b else b}: {L.fmt(F[a] - F[b])[0]}')
