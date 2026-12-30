# -*- coding: utf-8 -*-
"""CẢI THIỆN THẦY, phép thử trước số 5: ĐỘ NHẠY của cổng 1 và tiêu chí 2 (TRAIN NGOÀI MẪU, không chấm dev, không đọc test).
  python -X utf8 tools/g3_pretest/5_power.py zscsd|stance    đo sai số, ghi results/g3_pretest/5_<bộ>.json (khoảng 15 giây, chạy song song được)
  python -X utf8 tools/g3_pretest/5_power.py                 mô phỏng từ 2 file đó
Sai số của một hiệu = nhiễu chủ đề (bootstrap) + nhiễu huấn luyện (đo từ các bản khác seed)."""
import datetime as dt, json, os, sys, zipfile
import numpy as np
a = sys.argv[1:]; sys.argv = sys.argv[:1]; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R, os.path.join(R, 'g2_pretest')]
OUT = os.path.join(os.path.dirname(R), 'results', 'g3_pretest'); M = np.mean
if a:
    import v2_soft as S2, v2_local as V2L                          # noqa: E402
    from common import *                                           # noqa: E402,F403
    ds = a[0]; FD = [f'{L.ROOT}/results/g2_v2_dump', L.ROOT]; X = L.Ladder(ds, L.load_dumps(f'{L.ROOT}/results/bt_dump_sua', ds, False), False); T = X.T; y, fold = T.y, T.fold; B = Boot(y, T.t)
    nl = lambda Q: -np.log(np.clip(Q[np.arange(T.n), y], 1e-12, 1)); tb = lambda x: (B.W @ np.bincount(B.t, x)) / (B.W @ np.bincount(B.t)); run = lambda s, **k: council_oof(View(T, s, fold), y, fold, **k)
    q = [tb(nl(run({**X.oof, ('N0', '3L'): (o, X.oof['N0', '3L'][1])})[1])) for o in V2L.control(ds, X)]                     # thầy hiện tại với 3 bản N0 khác seed
    bo = tb(nl(council_oof(View(T, X.oof, fold), y, fold, nets=(('e1', 'e3'), ('o1', 'o2', 'o3')))[1])); D = S2.read(FD, f'v2_{ds}_S_', False); F = {}
    for kd in ('mem', 'deu'):
        F[kd] = []
        for j in V2L.BAN:
            o = np.full((T.n, 3), np.nan)
            for k in range(5): h = S2.pick(D, f'{kd}_{k}_v{j}', lambda *_: None)['q']['3L']['held']; o[[T.pos[i] for i in h['idx']]] = np.array(h['out'], float)
            F[kd].append(B.f1(o.argmax(1)))
    d = np.array(F['mem']) - np.array(F['deu']); z = sorted(dt.datetime(*i.date_time) for i in zipfile.ZipFile(f'{L.ROOT}/v2_{ds}_tro.zip').infolist()); g = [(v - u).total_seconds() / 60 for u, v in zip(z, z[1:])]
    r = dict(nll_ban=[float(v[0]) for v in q], nll_bo_n0=float(bo[0] - q[0][0]), nll_cd=float(np.std((q[1] - q[0])[1:], ddof=1)), nll_hl=float(np.std([v[0] for v in q], ddof=1) * 2 ** .5), f1_cd=float(np.std(M(d, 0)[1:], ddof=1)), f1_hl=float(np.std(d[:, 0], ddof=1) / 3 ** .5), phut_hoc_tro=float(np.median(g)))
    json.dump(r, open(f'{OUT}/5_{ds}.json', 'w', encoding='utf-8')); sys.exit()
r = {d: json.load(open(f'{OUT}/5_{d}.json', encoding='utf-8')) for d in ('zscsd', 'stance')}; rng = np.random.default_rng(0); n = 200000
for d, v in r.items(): print(f'{d}: NLL thầy với 3 bản N0 khác seed {[round(x, 4) for x in v["nll_ban"]]}; bỏ hẳn N0 {v["nll_bo_n0"]:+.4f} | sai số hiệu NLL: chủ đề {v["nll_cd"]:.4f}, huấn luyện {v["nll_hl"]:.4f} | sai số hiệu F1 (3 bản): chủ đề {v["f1_cd"]:.2f}, huấn luyện {v["f1_hl"]:.2f} | một học trò (trung vị) {v["phut_hoc_tro"]:.1f} phút')
s = [[np.hypot(v['nll_cd'], v['nll_hl']), np.hypot(v['f1_cd'], v['f1_hl'])] for v in r.values()]
print('\nCỔNG 1: NLL giảm ≥ 0.020 ở cả 2 bộ'); [print(f'  giảm thật {t:.3f} ở cả 2 bộ -> qua {M(np.all([t + rng.normal(size=n) * e[0] >= .02 for e in s], 0)):.2f}') for t in (0, .01, .015, .02, .025, .03, .04)]
print('\nTIÊU CHÍ 2: F1 học trò mới − học trò hiện tại'); print(f'  {"tăng thật (mỗi bộ)":<22}{"> 0 cả 2 bộ":>14}{"TB ≥ +1.0 và > 0 cả 2":>24}')
for t in (0, .3, .5, 1., 1.5, 2.): x = np.stack([t + rng.normal(size=n) * e[1] for e in s]); print(f'  {t:<22}{M((x > 0).all(0)):>14.2f}{M((x > 0).all(0) & (x.mean(0) >= 1)):>24.2f}')
