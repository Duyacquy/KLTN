# -*- coding: utf-8 -*-
"""Kiểm tools/g4_local.py bằng DỮ LIỆU GIẢ, viết và chạy trước khi mở kết quả G4 thật. KHÔNG đọc g4_*_cau.zip thật.
  python -X utf8 tools/g4_test.py <thư mục tạm>"""
import concurrent.futures as cf, contextlib, copy, io, json, os, re, subprocess, sys, zipfile
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
TMP = os.path.abspath(sys.argv[1]).replace('\\', '/'); sys.argv = sys.argv[:1]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import g4_local as G                                              # noqa: E402
L = G.L; kq = []; S = {(d, p): L.Split(d, p) for d in G.DS for p in ('train', 'dev')}; ND = {}
with contextlib.redirect_stdout(io.StringIO()):
    for (d, p), s in S.items(): ND[d, p] = [n for n in L.D.build_nodes(s.ex, p).values()]


def sinh(ds, sp, k, rng, phe, lt, cap, ct):
    """Đầu ra giả: phe / lt = độ mạnh của tín hiệu thật trong điểm; cap = độ mạnh ở cặp câu"""
    s = S[ds, 'train' if sp == 'held' else 'dev']; N = [n for n in ND[ds, 'train' if sp == 'held' else 'dev'] if sp == 'dev' or s.fold[s.pos[n['idx'][0]]] == k]; o = np.zeros((len(N), 3)); y = np.array([2 if n['y'] is None else n['y'] for n in N])
    g = phe * np.where(y == 0, 1, np.where(y == 1, -1, 0)) + rng.normal(size=len(N)); e = lt * np.where(y < 2, 1, -1) + rng.normal(size=len(N)); o[:, 0], o[:, 1], o[:, 2] = g / 2, -g / 2, -e + .6; C = []; by = {}
    for n in N: by.setdefault(n['target'], []).append(n) if n['y'] in (0, 1) else None
    for n in N:
        if n['y'] in (0, 1) and len(by[n['target']]) > 1: a = by[n['target']][ct.integers(len(by[n['target']]))]; q = int(a['y'] == n['y']); C.append([n['idx'][0], a['idx'][0], q, cap * (2 * q - 1) + rng.normal(), 0., 0.])
    return dict(idx=[list(n['idx']) for n in N], y=[n['y'] for n in N], chu_de=o.tolist(), chu_de_dao=(-o).tolist(), cap=C, cha=[])


def lam(ten, zs, st, sua=lambda D: None, smoke=True):
    """zs, st: {(nhánh, tập): (phe, lt, cặp)} -> ghi 2 zip giả"""
    os.makedirs(f'{TMP}/{ten}', exist_ok=True); X = {}
    for ds, M in (('zscsd', zs), ('stance', st)):
        T = S[ds, 'train']; D = {}
        for a in G.ARMS:
            for i, c in enumerate(G.CHAY):
                k = -1 if c[0] == 'd' else int(c[0]); mk = lambda sp: sinh(ds, sp, k, np.random.default_rng([i, sp == 'dev', 3]), *M[a, sp], np.random.default_rng(5)); D[a, c] = dict(dataset=ds, arm=a, fold=k, seed=7 + i, smoke=smoke, sap=False, hoc=sorted(set(T.t[T.fold != k])), out={**({'held': mk('held')} if k >= 0 else {}), 'dev': mk('dev')})
        if ds == 'zscsd': sua(D)
        X[ds] = D
        with zipfile.ZipFile(f'{TMP}/{ten}/g4_{ds}_cau.zip', 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as z: [z.writestr(f'g4_{ds}_{a}_{c}.json', json.dumps(v)) for (a, c), v in D.items()]
    return X


def tay(X):
    """Tính lại bằng sklearn thuần, không dùng hàm nào của script chấm"""
    r = {}
    for ds, D in X.items():
        for sp, runs in (('held', [[f'{k}_v{v}' for k in range(5)] for v in range(3)]), ('dev', [[c] for c in G.CHAY[15:]])):
            y0 = {e['idx']: e['y'] for e in S[ds, 'train' if sp == 'held' else 'dev'].ex}
            for a in G.ARMS:
                F, H, C = [], [], []
                for ban in runs:
                    yy, pp, w, h, cw, cc = [], [], [], [], [], []
                    for c in ban:
                        o = D[a, c]['out'][sp]; q = [(y0[i], v) for g, v in zip(o['idx'], o['chu_de']) for i in g]; y = np.array([x[0] for x in q]); v = np.array([x[1] for x in q]); yy += y.tolist(); pp += v.argmax(1).tolist(); m = y < 2; w.append(m.sum()); h.append(100 * roc_auc_score(y[m] == 0, (v[:, 0] - v[:, 1])[m])); cw.append(len(o['cap'])); cc.append(100 * roc_auc_score([x[2] for x in o['cap']], [x[3] - x[4] for x in o['cap']]))
                    F.append(100 * f1_score(yy, pp, average='macro')); H.append(np.average(h, weights=w)); C.append(np.average(cc, weights=cw))
                r[ds, sp, a] = np.mean(F), np.mean(H), np.mean(C)
    return r


def run(ten, *a): r = subprocess.run([sys.executable, '-X', 'utf8', f'{HERE}/g4_local.py', f'--dump={TMP}/{ten}', *a], capture_output=True, text=True, encoding='utf-8', env=dict(os.environ, PYTHONWARNINGS='ignore')); return r.returncode, r.stdout + r.stderr
def M(phe=(0., 0.), lt=(.5, .5), cap=(0., .8)): return {(a, sp): (phe[i], lt[i], cap[i]) for i, a in enumerate(G.ARMS) for sp in ('held', 'dev')}
def ro(D): D['cau', '2_v1']['hoc'].append(next(t for t, f in zip(S['zscsd', 'train'].t, S['zscsd', 'train'].fold) if f == 2))
def nhan(D): o = D['goc', '0_v0']['out']['held']; i = next(i for i, y in enumerate(o['y']) if y == 0); o['y'][i] = 1
yeu, manh = M((.6, .6)), M((0., .5)); ST = M((.6, .6)); STx = M((.6, .1))
CA = {'ca_ba': (manh, ST, None, 'KẾT LUẬN: ĐẠT CẢ BA'), 'hai_stance': (manh, STx, None, 'KẾT LUẬN: CHỈ ĐẠT T1'), 'khong_gi_70': (M(), ST, None, 'KẾT LUẬN: TRƯỢT T1, cặp câu lạ >= 70'), 'khong_gi_50': (M(cap=(0., 0.)), ST, None, 'KẾT LUẬN: TRƯỢT T1, cặp câu lạ < 60'), 'khong_gi_65': (M(cap=(0., .27)), ST, None, 'KẾT LUẬN: TRƯỢT T1, cặp câu lạ ở giữa'),
      'ro_ri': (manh, ST, ro, 'RÒ RỈ'), 'thieu': (manh, ST, lambda D: D.pop(('cau', '4_v2')), 'THIẾU 1/36'), 'seed': (manh, ST, lambda D: D['cau', '1_v0'].update(seed=99), 'hai nhánh khác seed'), 'sap': (manh, ST, lambda D: D['goc', '3_v0'].update(sap=True), 'mạng bị sập'), 'nhan': (manh, ST, nhan, 'khác nhãn thật')}
if __name__ == '__main__':
    X = {n: lam(n, z, s, f or (lambda D: None)) for n, (z, s, f, _) in CA.items()}
    with cf.ThreadPoolExecutor(5) as pool: R = dict(zip(CA, pool.map(lambda n: run(n, '--thu'), CA))); that = pool.submit(run, 'ca_ba').result()
    for n, (z, s, f, chu) in CA.items():
        c, o = R[n]; ok = chu in o and (c != 0) == (f is not None); so = ''
        if f is None:
            r = tay(X[n]); b = [float(x) for x in re.findall(r'^    (?:Macro-F1|AUC "phe nào\?"|AUC cặp câu lạ: cùng phe\?) +([\d.]+) +[\d.]+', o, re.M)], [float(x) for x in re.findall(r'^    (?:Macro-F1|AUC "phe nào\?"|AUC cặp câu lạ: cùng phe\?) +[\d.]+ +([\d.]+)', o, re.M)]
            g = [[r[d, sp, a][q] for d in G.DS for sp in ('held', 'dev') for q in range(3)] for a in G.ARMS]; e = np.abs(np.array(b) - np.array(g)).max() if np.shape(b) == np.shape(g) else 9; ok &= e < .006; so = f'(lệch tối đa so với sklearn {e:.4f})'
        kq.append((f'{n}: {chu} {so}', ok)); None if ok else print(o[-1800:])
    kq.append(('file giả không được chấm như thật', that[0] and 'chạy thử lẫn với file thật' in that[1])); b = dict(phe_giu_can_duoi=1., phe_dev=1., F1_giu_can_duoi=1., F1_dev=1., st_giu=0., st_dev=0., cap=65.)
    for sua, m in (({}, 'ĐẠT CẢ BA'), ({'st_dev': -.5}, 'ĐẠT CẢ BA'), ({'st_dev': -.51}, 'CHỈ ĐẠT T1'), ({'F1_dev': 0.}, 'CHỈ ĐẠT T1'), ({'phe_dev': -.1}, 'TRƯỢT T1, cặp câu lạ ở giữa'), ({'phe_giu_can_duoi': 0., 'cap': 70.}, 'TRƯỢT T1, cặp câu lạ >= 70'), ({'phe_giu_can_duoi': -1, 'cap': 59.99}, 'TRƯỢT T1, cặp câu lạ < 60'), ({'phe_giu_can_duoi': -1, 'cap': 60.}, 'TRƯỢT T1, cặp câu lạ ở giữa')): kq.append((f'kết luận {sua} -> {m}', G.ket_luan({**b, **sua})[3] == m))
    print('\n'.join(f'  {"ĐÚNG" if v else "SAI "}  {n}' for n, v in kq) + f'\n{sum(bool(v) for _, v in kq)}/{len(kq)} đúng'); print(R['ca_ba'][1][-2600:]); sys.exit(not all(v for _, v in kq))
