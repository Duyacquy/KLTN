# -*- coding: utf-8 -*-
"""VÒNG 2, phép đo 2: nhãn mềm NGOÀI MẪU của từng kiểu thầy tốt tới đâu? Bộ chỉnh thang / ghép học trên 4 phần kia. Không đọc dev, test.
  python -X utf8 tools/g2_v2_pretest/2_teacher.py"""
import json, os, sys, zipfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'g2_pretest'))
from common import *                                             # noqa: E402,F403
soft = lambda o: np.exp(o - np.logaddexp.reduce(o, 1, keepdims=True)); N1 = (('e0',), ('d0',))
for ds in ('zscsd', 'stance'):
    X = L.Ladder(ds, L.load_dumps(f'{L.ROOT}/results/bt_dump_sua', ds, False), False); T, y = X.T, X.T.y; B = Boot(y, T.t); O = [X.oof['N0', '3L'][0]]
    z = zipfile.ZipFile(next(p for p in (f'{L.ROOT}/results/g2_dump/g2_{ds}_V1V2.zip', f'{L.ROOT}/g2_{ds}_V1V2.zip') if os.path.exists(p)))
    for j in (1, 2):
        o = np.full((T.n, 3), np.nan)
        for k in range(5):
            h = json.loads(z.read(f'g2_{ds}_N0_{k}_v{j}.json'))['q']['3L']['held']; ok = [i in T.pos for i in h['idx']]; o[[T.pos[i] for i in h['idx'] if i in T.pos]] = np.array(h['out'], float)[ok]
        assert np.isfinite(o).all(); O.append(o)
    M = np.log(np.clip(np.mean([soft(o) for o in O], 0), 1e-9, 1)); V6 = View(T, X.oof, T.fold); W = lambda o: View(T, {**X.oof, ('N0', '3L'): (o, X.oof['N0', '3L'][1])}, T.fold)
    Q = {'chỉ biết tần suất nhãn': [np.stack([np.bincount(y[T.fold != k], minlength=3) / (T.fold != k).sum() for k in T.fold])], 'N0 × 1, nguyên bản': [soft(o) for o in O], 'N0 × 3, nguyên bản': [soft(M)],
         'N0 × 1, chỉnh thang': [council_oof(W(o), y, T.fold, nets=N1, vote=False)[1] for o in O], 'N0 × 3, chỉnh thang': [council_oof(W(M), y, T.fold, nets=N1, vote=False)[1]],
         '6 mạng, không phiếu': [council_oof(V6, y, T.fold, vote=False)[1]], '6 mạng + phiếu (vòng 1)': [council_oof(V6, y, T.fold)[1]]}
    nl = lambda q: -np.log(np.clip(q[np.arange(T.n), y], 1e-6, 1)); s = y < 2; ti = T.ti; nt = ti.max() + 1; draw = np.random.default_rng(0).integers(0, nt, (2000, nt)); c = np.bincount(ti); E = {n: np.mean([nl(q) for q in v], 0) for n, v in Q.items()}
    print(f'\n### {L.NAME[ds]} ({T.n} bài, {nt} chủ đề)\n  {"":<26}{"NLL":>7}{"AUC có LT":>11}{"AUC hướng":>11}   NLL trừ thầy vòng 1 (dương = kém hơn)')
    for n, v in Q.items():
        d = E[n] - E['6 mạng + phiếu (vòng 1)']; b = np.bincount(ti, d)[draw].sum(1) / c[draw].sum(1); lo, hi = np.percentile(b, [2.5, 97.5]); f = n[:3] == 'chỉ'
        print(f'  {n:<26}{E[n].mean():>7.3f}{50 if f else np.mean([L.plain_auc(s.astype(int), q[:, :2].sum(1)) for q in v]):>11.1f}{50 if f else np.mean([L.plain_auc((y[s] == 0).astype(int), (q[:, 0] / q[:, :2].sum(1))[s]) for q in v]):>11.1f}   {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]')
