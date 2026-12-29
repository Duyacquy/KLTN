# -*- coding: utf-8 -*-
"""VÒNG 2: chạy thử script nhãn mềm và script chấm bằng DỮ LIỆU GIẢ, trước khi có kết quả GPU (docs/G2_VONG2_THIET_KE.txt mục 7). Mọi file giả ghi smoke = True, nằm ngoài repo. Khoảng 1 phút.
  python -X utf8 tools/v2_test.py <thư mục tạm>"""
import concurrent.futures as cf, json, os, re, subprocess, sys, zipfile
import numpy as np
from sklearn.metrics import f1_score
TMP = os.path.abspath(sys.argv[1]).replace('\\', '/') if len(sys.argv) > 1 else None; sys.argv = sys.argv[:1]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import v2_local as V                                              # noqa: E402
V2, L = V.V2, V.L; r5 = lambda a: np.round(a, 5).tolist(); LG = dict(zscsd='zh', stance='en')


def put(name, D):
    os.makedirs(os.path.dirname(name), exist_ok=True)
    with zipfile.ZipFile(name, 'w', zipfile.ZIP_DEFLATED) as z:
        for n, d in D.items(): z.writestr(n, json.dumps(d))


def ladder(ds): return L.Ladder(ds, L.load_dumps(f'{L.ROOT}/results/bt_dump_sua', ds, False), False)


def fake_teachers(ds, X, folder, noise=.3, leak=False):
    """Mạng thầy giả = dự đoán ngoài mẫu có thật của bậc thang + nhiễu riêng cho từng cặp."""
    T, D = X.T, {}; rng = np.random.default_rng(5); idx = np.array([e['idx'] for e in T.ex])
    for a, b in V2.PAIRS:
        m = np.isin(T.fold, (a, b)); hoc = sorted(set(T.t[~m]))
        for run, qs in V2.RUNQ.items():
            Q = {}
            for q in qs:
                o, r = X.oof[run, q]; o2, r2 = o[m] + noise * o[m].std() * rng.normal(size=o[m].shape), r[m] + noise * max(r[m].std(), 1e-3) * rng.normal(size=m.sum()); Q[q] = dict(epoch=1, score=0, held=dict(idx=idx[m].tolist(), out=r5(o2), r=r5(r2)), dev=None)
            D[f'v2_{ds}_T_{run}_{a}{b}.json'] = dict(dataset=ds, run=run, pair=[a, b], seed=0, smoke=True, patience=3, log=[dict(loss=1.), dict(loss=.3)], hoc=hoc + ([T.t[m][0]] if leak and (run, a, b) == ('N2D', 1, 3) else []), q=Q)
    put(f'{folder}/v2_{ds}_thay.zip', D)


def fix(O, y, share, rng):
    """Sửa một phần (share > 0) bài đang sai thành đúng, hoặc làm hỏng (share < 0) bài đang đúng."""
    p = O.argmax(1); O = np.eye(3)[p] * 2.; ix = np.flatnonzero((p != y) if share > 0 else (p == y)); ix = rng.choice(ix, int(abs(share) * len(ix)), replace=False); O[ix] = np.eye(3)[y[ix] if share > 0 else (y[ix] + 1) % 3] * 2.; return O


_C = {}


def const(ds, X):
    if ds not in _C: _C[ds] = V.control(ds, X), V2.groups(ds), V2.control_seeds(ds)
    return _C[ds]


def fake_students(ds, X, folder, mem, base=None, bug=None):
    """Học trò giả = N0 thật + phần sửa đúng cài sẵn. base: phần sửa cài cho 3 baseline (None = không có đợt B)."""
    T, rng, D, (C, fo, sd) = X.T, np.random.default_rng(11), {}, const(ds, X); soft = json.load(open(f'{TMP}/soft/soft_{ds}.json', encoding='utf-8')); idx = np.array([e['idx'] for e in T.ex]); truth = {}
    dev = dict(idx=[e['idx'] for e in X.V.ex], out=r5(X.dev['N0', '3L'][0][0]), r=[0.] * X.V.n)
    def d_(run, k, O, seed, log, hoc, dv=dev, **kw):
        m = T.fold == k; return dict(dataset=ds, run=run, fold=k, seed=seed, smoke=True, patience=3, log=log, hoc=hoc, q={'3L': dict(epoch=1, score=0, held=dict(idx=idx[m].tolist(), out=r5(O[m]), r=[0.] * int(m.sum())), dev=dv)}, **kw)
    for kd, sh in (('mem', mem), ('deu', 0)):
        for j in range(3):
            O = fix(C[j], T.y, sh, rng) if sh else C[(j + 1) % 3]; truth.setdefault(kd, []).append(f1_score(T.y, O.argmax(1), average='macro') * 100)
            for k in range(5): D[f'v2_{ds}_S_{kd}_{k}_v{j}.json'] = d_(f'S_{kd}', k, O, sd[k][j] + (bug == 'seed'), [dict(loss=1.5, excess=1.), dict(loss=.9, excess=.4)], sorted(set(T.t[T.fold != k])), ma='sai' if bug == 'ma' else soft['fold'][str(k)]['ma'])
    truth['cung'] = [f1_score(T.y, o.argmax(1), average='macro') * 100 for o in C]; put(f'{folder}/v2_{ds}_tro.zip', D)
    if base is not None:
        D = {}
        for i, (b, f) in enumerate((('sitpcl', f'sitpcl_dump/sitpcl_dump_{LG[ds]}_seed42.json'), ('stbase', f'stbase_dump/stbase_dump_{LG[ds]}_seed42.json'), ('lrkf', f'scd_dump/scd_dump_{dict(zscsd="zh_LRKFv1", stance="en_LRKFunified")[ds]}_seed1234_p3.json'))):
            P = np.array([v['P'] for v in json.load(open(f'{L.ROOT}/results/{f}', encoding='utf-8'))['dev']], float); P = P * 0 if bug == 'k0' and b == 'lrkf' else P; O = fix(C[i], T.y, base, rng) if base else C[i]; truth[b] = [f1_score(T.y, O.argmax(1), average='macro') * 100]
            for k in range(5): D[f'v2_{ds}_B_{b}_{k}.json'] = d_(b, k, O, 1, [dict(loss=1.), dict(loss=.4)], sorted(t for t in fo if fo[t] != k or (bug == 'ro' and b == 'sitpcl' and k == 2 and fo[t] == 2 and t not in set(T.t))), dict(idx=list(range(len(P))), out=r5(P), r=None))
        put(f'{folder}/v2_{ds}_baseline.zip', D)
    return truth


def run(script, *a):
    r = subprocess.run([sys.executable, '-X', 'utf8', f'{HERE}/{script}', '--thu', *a], capture_output=True, text=True, encoding='utf-8', env=dict(os.environ, PYTHONWARNINGS='ignore')); return r.returncode, r.stdout + r.stderr


def levels():
    """Hàm tiêu chí với số cài tay."""
    v = lambda c, w=.3: np.r_[c, np.linspace(c - w, c + w, 2000)]; K = [(d, b) for d in V.DS for b in V.BASE]; E = lambda *c, w=.3: dict(zip(K, (v(x, w) for x in c))); M = lambda a, b: dict(zscsd=v(a), stance=v(b))
    yield 'K1 MẠNH', V.k1(E(1.5, 2, 1, 1, 3, 1.2)) == 'MẠNH'; yield 'K1 ĐẠT MỤC TIÊU (một CI chạm 0)', V.k1({**E(1.5, 2, 1, 1, 3, 1.2), K[0]: v(1.5, 2)}) == 'ĐẠT MỤC TIÊU'
    yield 'K1 NHỈNH HƠN (một so sánh 0.99)', V.k1(E(1.5, 2, .99, 1, 3, 1.2)) == 'NHỈNH HƠN'; yield 'K1 MỘT BỘ', V.k1(E(1.5, -.1, 2, 1, 3, 1.2)) == 'MỘT BỘ'; yield 'K1 KHÔNG ĐẠT (cả 2 bộ đều có so sánh âm)', V.k1(E(1.5, -.1, 2, 1, 3, -1)) == 'KHÔNG ĐẠT'
    yield 'cổng A qua, K2 đạt', V.k2(M(.5, 2), M(-.2, .5)) == (True, True); yield 'cổng A qua, K2 trượt vì TB < 1', V.k2(M(.5, 1.2), M(1, 1)) == (True, False); yield 'cổng A qua, K2 trượt vì không hơn làm mượt đều', V.k2(M(1, 2), M(-1, .5)) == (True, False); yield 'cổng A không qua', V.k2(M(-.1, 4), M(1, 1)) == (False, False)
    p = V.holm(E(0, .1, .2, 5, 5, 5)); yield 'Holm: 3 hiệu lớn p = 6·2/2001, hiệu 0 không có ý nghĩa', abs(p['stance', 'lrkf'] - 12 / 2001) < 1e-9 and p['zscsd', 'sitpcl'] > .5


if __name__ == '__main__':
    kq = list(levels()); pool = cf.ThreadPoolExecutor(6); X = dict(pool.map(lambda d: (d, ladder(d)), V.DS)); S = {}
    for ds in V.DS: fake_teachers(ds, X[ds], f'{TMP}/thay'); fake_teachers(ds, X[ds], f'{TMP}/thay_ro', leak=True)
    f = [pool.submit(run, 'v2_soft.py', f'--bo={ds}', f'--dump={TMP}/thay', f'--ra={TMP}/soft') for ds in V.DS] + [pool.submit(run, 'v2_soft.py', f'--bo={ds}', f'--dump={TMP}/thay_ro', f'--ra={TMP}/soft_ro') for ds in V.DS]; R = [x.result() for x in f]
    kq.append(('nhãn mềm: 10/10 phần qua phép thử rò rỉ', all(c == 0 for c, _ in R[:2]) and sum(o.count('QUA (') for _, o in R[:2]) == 10)); kq.append(('mạng thầy học nhầm 1 chủ đề của phần bị bỏ -> bị từ chối ở cả 2 bộ', all(c != 0 and 'RÒ RỈ: N2D_13' in o for c, o in R[2:]) and not os.path.exists(f'{TMP}/soft_ro')))
    if not all(v for _, v in kq): print('\n'.join(o[-1500:] for _, o in R))
    CASE = dict(tot=dict(mem=.12, base=0), hai=dict(mem=-.05, base=0), ma=dict(mem=.12, bug='ma'), seed=dict(mem=.12, bug='seed'), k0=dict(mem=.12, base=0, bug='k0'), ro=dict(mem=.12, base=0, bug='ro'), hon=dict(mem=.12, base=.3))
    for c, kw in CASE.items(): S[c] = {ds: fake_students(ds, X[ds], f'{TMP}/{c}', **kw) for ds in V.DS}
    R = dict(zip(CASE, pool.map(lambda c: run('v2_local.py', f'--dump={TMP}/{c}', f'--soft={TMP}/soft'), CASE))); o = {c: v[1] for c, v in R.items()}
    num = lambda s: float(s.replace('+', '')); got = re.findall(r'nhãn mềm − nhãn cứng: ZS-CSD (\S+) .*?Stanceosaurus (\S+) ', o['tot'])[0]; exp = [np.mean(S['tot'][d]['mem']) - np.mean(S['tot'][d]['cung']) for d in V.DS]; kb = [num(x) for x in re.findall(r'^  \S+ / .*?([+-]\d+\.\d\d) \[', o['tot'], re.M)]; eb = [np.mean(S['tot'][d]['mem']) - S['tot'][d][b][0] for d in V.DS for b in V.BASE]
    kq += [('cài học trò tốt hơn -> cổng A qua, K2 ĐẠT, K1 MẠNH', R['tot'][0] == 0 and 'CỔNG A: QUA' in o['tot'] and 'có ích: ĐẠT' in o['tot'] and 'KẾT LUẬN K1: MẠNH' in o['tot']),
           (f'hiệu in ra khớp sklearn tính riêng: nhãn mềm − nhãn cứng {got} ; 6 so sánh với baseline', all(abs(num(a) - b) < .006 for a, b in zip(got, exp)) and len(kb) == 6 and all(abs(a - b) < .006 for a, b in zip(kb, eb))),
           ('cài học trò kém hơn -> DỪNG ở cổng A, không chấm baseline dù có file', R['hai'][0] == 0 and 'KHÔNG QUA' in o['hai'] and 'KẾT LUẬN K1' not in o['hai'] and 'ĐỢT B — ' not in o['hai']), ('cài baseline mạnh hơn -> K1 KHÔNG ĐẠT', 'KẾT LUẬN K1: KHÔNG ĐẠT' in o['hon']),
           ('học bằng nhãn mềm khác file đã kiểm -> từ chối', R['ma'][0] != 0 and 'nhãn mềm khác' in o['ma']), ('seed không khớp đối chứng -> từ chối', R['seed'][0] != 0 and 'không khớp đối chứng' in o['seed']), ('baseline học cách phát biểu khác của chủ đề đang chấm -> từ chối', R['ro'][0] != 0 and 'RÒ RỈ: SITPCL phần 2' in o['ro']),
           ('LRKF trượt K0 -> không in điểm ngoài mẫu của nó, chưa kết luận K1', R['k0'][0] == 0 and 'TRƯỢT K0' in o['k0'] and 'KẾT LUẬN K1' not in o['k0'] and not re.search(r'^  LRKF', o['k0'], re.M))]
    print(o['tot'] + '\n' + '\n'.join(f'  {"ĐÚNG" if v else "SAI "}  {n}' for n, v in kq)); [print(f'--- {c}\n{o[c][-900:]}') for c in CASE if not all(v for _, v in kq)]; sys.exit(not all(v for _, v in kq))
