# -*- coding: utf-8 -*-
"""Mức tăng ở 1_sources.py có THẬT không, hay chỉ do ghép nhiều mô hình? Trên DEV, bộ ghép học trên TRAIN NGOÀI MẪU (không học gì từ dev).
Đối chứng: ghép cùng số bản N0; baseline ghép 3 seed. KHÔNG đọc test. python -X utf8 tools/g2_pretest/2_dev.py zscsd|stance   (khoảng 30 giây)"""
from common import *
import itertools, json
ds = sys.argv[1]; X_ = L.Ladder(ds, L.load_dumps(f'{L.ROOT}/results/bt_dump_sua', ds, False), False); T, D = X_.T, X_.V; y = D.y; B = Boot(y, D.t)
VT = View(T, X_.oof, T.fold); VD = [View(D, {k: v[i] for k, v in X_.dev.items()}, np.zeros(D.n, int)) for i in range(5)]
def feats(V, kind):
    z = V.z; p0, d0 = sig(z['e0']), z['d0']; q = V.prop(p0, d0, V.r2); C = lambda *k: np.stack([z[i] if isinstance(i, str) else i for i in k], 1); H, P = [q[i] for i in ('fu', 'fp', 'fc')], [q[i] for i in ('pp', 'pc', 'pu')]
    return {'N0 + τ': (C('e0'), C('d0')), 'E riêng': (C('e0', 'e1'), C('d0')), 'N2D': (C('e0'), C('d0', 'o2')), 'E riêng + N2D': (C('e0', 'e1'), C('d0', 'o2')), 'E1 + E3 + O1 + O2': (C('e0', 'e1', 'e3'), C('d0', 'o1', 'o2')),
            'E1 + E3 + O1 + O2 + O3': (C('e0', 'e1', 'e3'), C('d0', 'o1', 'o2', 'o3')), 'tất cả': (C('e0', 'e1', 'e3', *P), C('d0', 'o1', 'o2', 'o3', 'cz', *H))}[kind]
soft = lambda o: np.exp(o - np.logaddexp.reduce(o, 1, keepdims=True)); N0 = [soft(v.n0) for v in VD]; R = {}
for m in (1, 2, 3, 5): R[f'N0 × {m}' + (' (đối chứng)' if m > 1 else '')] = (m, [np.mean([N0[i] for i in c], 0).argmax(1) for c in itertools.combinations(range(5), m)])
for kind, m in (('N0 + τ', 1), ('E riêng', 2), ('N2D', 2), ('E riêng + N2D', 3), ('E1 + E3 + O1 + O2', 5), ('E1 + E3 + O1 + O2 + O3', 6), ('tất cả', 6)):
    f = fit(*feats(VT, kind), T.y, np.ones(T.n, bool)); O = [apply(f, *feats(v, kind)) for v in VD]; n = kind if m == 1 else 'N0 + ' + kind; R[n] = (m, [o[0] for o in O])
    if kind in ('E1 + E3 + O1 + O2', 'tất cả'): R[n + ' × 5 bộ'] = (5 * m, [np.where(np.mean([o[1] for o in O], 0) < f[2], 2, np.where(np.mean([o[2] for o in O], 0) >= 0, 0, 1))])
LG = dict(zscsd='zh', stance='en')[ds]; J = lambda f: json.load(open(f'{L.ROOT}/results/{f}', encoding='utf-8'))
LR = [f'scd_dump/scd_dump_zh_LRKFv1_seed{s}_p3.json' for s in (1234, 2025)] if ds == 'zscsd' else [f'scd_dump/scd_dump_en_LRKFunified_seed{s}_p3.json' for s in (42, 1234, 2025)]
for n, fs in (('SITPCL', [f'sitpcl_dump/sitpcl_dump_{LG}_seed{s}.json' for s in (42, 1234, 2025)]), ('Stance-base', [f'stbase_dump/stbase_dump_{LG}_seed{s}.json' for s in (42, 1234, 2025)]), ('LRKF', LR)):
    P = []
    for f in fs:
        d = J(f)['dev']; assert [int(v['label']) for v in d] == y.tolist() and [v['target'] for v in d] == list(D.t), f; P.append(np.array([v['P'] for v in d], float))
    R[n] = (1, [p.argmax(1) for p in P]); R[f'{n} × {len(P)}'] = (len(P), [np.mean(P, 0).argmax(1)])
F = {n: np.mean([B.f1(p) for p in v], 0) for n, (_, v) in R.items()}
print(f'\n### {L.NAME[ds]} DEV: {D.n} bài, {len(set(D.t))} chủ đề\n  {"":<34}{"số mạng":>8}{"Macro-F1":>10}{"đúng hướng":>12}   {"so với N0 × 1":<24}{"so với N0 ghép cùng cỡ (tối đa 5)"}')
for n, (m, v) in R.items():
    c = {1: 'N0 × 1', 2: 'N0 × 2 (đối chứng)', 3: 'N0 × 3 (đối chứng)'}.get(m, 'N0 × 5 (đối chứng)'); print(f'  {n:<34}{m:>8}{F[n][0]:>10.2f}{np.mean([right(p, y) for p in v]):>11.1f}%   {fmt(F[n] - F["N0 × 1"])[0] if n != "N0 × 1" else "":<24}{fmt(F[n] - F[c])[0] if not n.startswith("N0 ×") and m > 1 else ""}')
