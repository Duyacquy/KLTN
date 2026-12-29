# -*- coding: utf-8 -*-
"""(a) Nhãn mềm NGOÀI CHỦ ĐỀ của thầy (6 mạng + cùng người + cha, con) có thông tin thật không? (b) Hệ thầy so với 3 baseline trên DEV. KHÔNG đọc test.
  python -X utf8 tools/g2_pretest/5_teacher.py zscsd|stance"""
from common import *
import json
ds = sys.argv[1]; X_ = L.Ladder(ds, L.load_dumps(f'{L.ROOT}/results/bt_dump_sua', ds, False), False); T, D = X_.T, X_.V; y, yd = T.y, D.y; BD = Boot(yd, D.t); VT = View(T, X_.oof, T.fold); VD = [View(D, {k: v[i] for k, v in X_.dev.items()}, np.zeros(D.n, int)) for i in range(5)]
C = lambda V, ks: np.stack([V.z[i] for i in ks], 1); BASE = {'6 mạng': (('e0', 'e1', 'e3'), ('d0', 'o1', 'o2', 'o3')), 'N0': (('e0',), ('d0',))}
def run(tr, V, base, nb):
    E, O = BASE[base]; f = fit(C(VT, E), C(VT, O), y, tr)
    def ft(V):
        p, d = apply(f, C(V, E), C(V, O))[1:]; q = V.prop(p, d, (V.r2 + V.r3) / 2); return np.log(p / (1 - p))[:, None], np.stack([d] + ([q['fu'], q['fp'], q['fc']] if nb else []), 1)
    g = fit(*ft(VT), y, tr); return apply(g, *ft(V)), g[2]
prob = lambda p, d: np.stack([p * sig(d), p * (1 - sig(d)), 1 - p], 1); nll = lambda P, y: -np.log(np.clip(P[np.arange(len(y)), y], 1e-6, 1)).mean(); soft = lambda o: np.exp(o - np.logaddexp.reduce(o, 1, keepdims=True))
Q = {n: np.zeros((T.n, 3)) for n in ('thầy', 'N0 (đã chỉnh thang)', 'tần suất nhãn')}
for k in range(5):
    m = T.fold == k
    for n, b, nb in (('thầy', '6 mạng', True), ('N0 (đã chỉnh thang)', 'N0', False)): (h, p, d), _ = run(~m, VT, b, nb); Q[n][m] = prob(p, d)[m]
    Q['tần suất nhãn'][m] = np.bincount(y[~m], minlength=3) / (~m).sum()
Q['N0 (nguyên bản)'] = soft(X_.oof['N0', '3L'][0]); B = Boot(y, T.t)
print(f'\n### {L.NAME[ds]}\n  (a) nhãn mềm trên TRAIN NGOÀI MẪU{"":<8}{"NLL (thấp = tốt)":>18}{"đúng %":>9}{"tự tin %":>10}{"P(nhãn đúng) TB":>17}')
for n, q in Q.items(): print(f'      {n:<34}{nll(q, y):>18.3f}{100 * (q.argmax(1) == y).mean():>9.1f}{100 * q.max(1).mean():>10.1f}{q[np.arange(T.n), y].mean():>17.3f}')
q = Q['thầy']; c = q[:, :2].sum(1); s = y < 2; print(f'      thầy: AUC có lập trường {L.plain_auc(s.astype(int), c):.1f}; AUC ủng hộ/phản đối {L.plain_auc((y[s] == 0).astype(int), (q[:, 0] / c)[s]):.1f}')
LG = dict(zscsd='zh', stance='en')[ds]; J = lambda f: json.load(open(f'{L.ROOT}/results/{f}', encoding='utf-8')); R = {}
for n, fs in (('SITPCL', [f'sitpcl_dump/sitpcl_dump_{LG}_seed{s}.json' for s in (42, 1234, 2025)]), ('Stance-base', [f'stbase_dump/stbase_dump_{LG}_seed{s}.json' for s in (42, 1234, 2025)]), ('LRKF', [f'scd_dump/scd_dump_zh_LRKFv1_seed{s}_p3.json' for s in (1234, 2025)] if ds == 'zscsd' else [f'scd_dump/scd_dump_en_LRKFunified_seed{s}_p3.json' for s in (42, 1234, 2025)])):
    P = [np.array([v['P'] for v in J(f)['dev']], float) for f in fs]; R[n] = [p.argmax(1) for p in P]; R[n + ' ghép seed'] = [np.mean(P, 0).argmax(1)]
S = {}; al = np.ones(T.n, bool)
for n, b, nb in (('N0', 'N0', False), ('N0 + hàng xóm', 'N0', True), ('6 mạng', '6 mạng', False), ('6 mạng + hàng xóm', '6 mạng', True)):
    O = [run(al, v, b, nb) for v in VD]; S[n] = [o[0][0] for o in O]; S[n + ' × 5'] = [np.where(np.mean([o[0][1] for o in O], 0) < O[0][1], 2, np.where(np.mean([o[0][2] for o in O], 0) >= 0, 0, 1))]
F = {n: np.mean([BD.f1(p) for p in v], 0) for n, v in {**S, **R}.items()}; print(f'  (b) DEV, hiệu so với từng baseline\n      {"":<26}{"F1":>6}   ' + ''.join(f'{"− " + n:<25}' for n in ('SITPCL', 'Stance-base', 'LRKF')) + 'so với bản ghép seed của cả 3')
for n in S: print(f'      {n:<26}{F[n][0]:>6.2f}   ' + ''.join(f'{fmt(F[n] - F[r])[0]:<25}' for r in ('SITPCL', 'Stance-base', 'LRKF')) + ' | '.join(fmt(F[n] - F[r + ' ghép seed'])[0] for r in ('SITPCL', 'Stance-base', 'LRKF')))
