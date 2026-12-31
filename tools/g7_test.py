# -*- coding: utf-8 -*-
"""Kiểm tools/g7_local.py bằng DỮ LIỆU GIẢ, viết và chạy TRƯỚC khi có kết quả G7 thật. KHÔNG đọc g7_*_huong.zip thật.   py -X utf8 tools/g7_test.py <thư mục tạm>
Gồm: (1) nhét điểm của bộ đếm chữ vào file giả rồi so với đường tính CŨ (tools/g6_loi/13_chot.py), hai đường viết riêng; (2) đếm tay số chủ đề đúng hướng; (3) file hỏng phải bị chặn; (4) mọi nhánh kết luận."""
import concurrent.futures as cf, contextlib, io, json, os, re, subprocess, sys, zipfile
import numpy as np
TMP = os.path.abspath(sys.argv[1]).replace('\\', '/'); sys.argv = sys.argv[:1]; HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/'); sys.path.insert(0, HERE); os.chdir(HERE + '/..')
import g7_local as G                                              # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer       # noqa: E402
from sklearn.linear_model import LogisticRegression               # noqa: E402
L = G.L; SP = {(d, p): L.Split(d, p) for d in G.DS for p in ('train', 'dev')}; ND = {}; kq = []
with contextlib.redirect_stdout(io.StringIO()):
    for (d, p), s in SP.items(): ND[d, p] = list(L.D.build_nodes(s.ex, p).values())


def dem_chu(ds):
    """{(nhánh, phần): (điểm thô train, điểm thô dev)} của bộ đếm chữ, học trên 4 phần còn lại"""
    T, V = SP[ds, 'train'], SP[ds, 'dev']; c = lambda S: [e['sents'][-1] for e in S.ex]; v = TfidfVectorizer(analyzer='char' if ds == 'zscsd' else 'word', ngram_range=(1, 3) if ds == 'zscsd' else (1, 2), sublinear_tf=True, min_df=5).fit(c(T)); a, b = v.transform(c(T)), v.transform(c(V)); R = {}
    for arm in G.ARMS:
        z = (T.y == 0) ^ ((G.lat(T, G.PHU_DINH[ds]) < 0) & (arm == 'cung_chieu'))
        for k in range(5): h = (T.fold != k) & (T.y < 2); m = LogisticRegression(C=1, solver='liblinear').fit(a[h], z[h]); R[arm, k] = m.decision_function(a), m.decision_function(b)
    return R


def cay(ds, luc):
    """Điểm giả: luc = {(nhánh, tập): độ mạnh của tín hiệu thật}"""
    R = {}
    for arm in G.ARMS:
        for k in range(5):
            r = []
            for p in ('train', 'dev'): S = SP[ds, p]; q = np.where(S.y == 0, 1., -1.) * (S.y < 2) * (G.lat(S, G.PHU_DINH[ds]) if arm == 'cung_chieu' else 1.); r.append(luc[arm, p] * q + np.random.default_rng([k, p == 'dev', arm == 'nhu_cu']).normal(size=S.n) * .7)
            R[arm, k] = tuple(r)
    return R


def ghi(ten, X, sua=None):
    os.makedirs(f'{TMP}/{ten}', exist_ok=True)
    for ds, R in X.items():
        T, V = SP[ds, 'train'], SP[ds, 'dev']; F = {}
        for a in G.ARMS:
            for k, v in G.CHAY:
                g = np.random.default_rng([k, v, a == 'nhu_cu']); o = {}
                for sp, p, S, raw in (('held', 'train', T, R[a, k][0]), ('dev', 'dev', V, R[a, k][1])):
                    N = [n for n in ND[ds, p] if sp == 'dev' or S.fold[S.pos[n['idx'][0]]] == k]; b = np.array([raw[S.pos[n['idx'][0]]] for n in N]) * (1 + v) + .3 * v; o[sp] = dict(idx=[list(n['idx']) for n in N], y=[n['y'] for n in N], diem=[g.normal(size=len(N)).tolist(), b.tolist()])
                F[f'{a}_{k}_v{v}'] = dict(dataset=ds, arm=a, fold=k, seed=1, smoke=True, epochs=2, phu_dinh=G.PHU_DINH[ds], hoc=sorted(set(T.t[T.fold != k])), sap=False, out=o)
        if sua and ds == 'zscsd': sua(F)
        with zipfile.ZipFile(f'{TMP}/{ten}/g7_{ds}_huong.zip', 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as z: [z.writestr(f'g7_{ds}_{n}.json', json.dumps(d)) for n, d in F.items()]


def run(ten, *a): r = subprocess.run([sys.executable, '-X', 'utf8', f'{HERE}/g7_local.py', f'--dump={TMP}/{ten}', *a], capture_output=True, text=True, encoding='utf-8', env=dict(os.environ, PYTHONWARNINGS='ignore')); return r.returncode, r.stdout + r.stderr


def duong_cu(ds, R):
    """Đưa đúng điểm đó qua code của 13_chot.py (không dùng hàm nào của g7_local). Chỉ thay hai thứ: nguồn hướng, và nhóm = thành phần liên thông."""
    ma = f'''
import sys, json, numpy as np
sys.argv = ['x', '{ds}']; exec(open('tools/g6_loi/13_chot.py', encoding='utf-8').read().split("print(f'### {{L.NAME[ds]}} (Macro-F1")[0])
z_ = np.load(r'{TMP}/cu_{ds}.npz'); PD = dict(zscsd=r'不|没|反对|反感|讨厌|排斥|禁止|取消|消除|无用', stance=r'\\b(?:not|fake|false|suspended|banned|refuses|stops)\\b')[ds]
def nhom(S):
    cha = list(range(S.nu))
    def f(a):
        while cha[a] != a: a = cha[a]
        return a
    for a, b in zip(S.U, S.V):
        if b >= 0: cha[f(a)] = f(b)
    return np.unique([f(a) for a in S.U], return_inverse=True)[1]
gT, gD = nhom(T), nhom(D); d = lambda v: v / v.std()
for arm in ('cung_chieu', 'nhu_cu'):
    a = np.zeros(T.n); b = np.zeros(D.n)
    for k in range(5): h = T.fold == k; a[h] = d(L.center(z_[f'{{arm}}_{{k}}_0'][h], T.t[h])); b += d(L.center(z_[f'{{arm}}_{{k}}_1'], D.t))
    if arm == 'cung_chieu': a, b = a * sgn(T, PD), b * sgn(D, PD)
    a, b = d(a), d(b); n = [sum(v[(S.t == t) & (S.y == 0)].mean() > v[(S.t == t) & (S.y == 1)].mean() for t in set(S.t) if ((S.t == t) & (S.y == 0)).sum() > 1 and ((S.t == t) & (S.y == 1)).sum() > 1) for S, v in ((T, a), (D, b))]
    p, q, _ = chay(a, b, 'sh'); print('@@' + json.dumps(dict(arm=arm, n=[int(x) for x in n], F=[float(np.mean([macro(T.y, x) for x in p])), float(np.mean([macro(D.y, x) for x in q])), float(np.mean([macro(y2, np.r_[x, w]) for x, w in zip(p, q)]))])))
'''
    np.savez(f'{TMP}/cu_{ds}.npz', **{f'{a}_{k}_{i}': v[i] for (a, k), v in R.items() for i in (0, 1)}); r = subprocess.run([sys.executable, '-X', 'utf8', '-'], input=ma, capture_output=True, text=True, encoding='utf-8', env=dict(os.environ, PYTHONWARNINGS='ignore', PYTHONIOENCODING='utf-8'))
    x = [json.loads(l[2:]) for l in r.stdout.split('\n') if l.startswith('@@')]; assert len(x) == 2, r.stderr[-1500:]; return {d['arm']: d for d in x}


def ro(F): F['cung_chieu_2_v1']['hoc'].append(next(t for t, f in zip(SP['zscsd', 'train'].t, SP['zscsd', 'train'].fold) if f == 2))
def nhan(F): o = F['nhu_cu_0_v0']['out']['held']; i = next(i for i, y in enumerate(o['y']) if y == 0 and len(o['idx'][i]) == 1); o['y'][i] = 1
CA = {'dem_chu': (None, 0, 'KẾT LUẬN'), 'manh': (None, 0, 'KẾT LUẬN: ĐẠT CẢ BA'), 'khong_gi': (None, 0, 'KẾT LUẬN: TRƯỢT C1'), 'ro_ri': (ro, 1, 'RÒ RỈ'), 'thieu': (lambda F: F.pop('nhu_cu_4_v2'), 1, 'THIẾU'), 'sap': (lambda F: F['nhu_cu_3_v0'].update(sap=True), 1, 'bị sập'), 'nhan': (nhan, 1, 'khác nhãn thật'), 'ds': (lambda F: F['cung_chieu_1_v1'].update(phu_dinh='x'), 1, 'khác bản đóng băng')}
if __name__ == '__main__':
    M = lambda a, b: {(x, p): v for x, v in zip(G.ARMS, (a, b)) for p in ('train', 'dev')}; X = {'dem_chu': {d: dem_chu(d) for d in G.DS}, 'manh': {d: cay(d, M(.4, 0.)) for d in G.DS}, 'khong_gi': {'zscsd': cay('zscsd', M(0., 0.))}}
    for n, (f, _, _) in CA.items(): ghi(n, X.get(n, {'zscsd': X['manh']['zscsd']}), f)
    with cf.ThreadPoolExecutor(4) as pool: cu = {d: pool.submit(duong_cu, d, X['dem_chu'][d]) for d in G.DS}; R = {n: pool.submit(run, n, '--thu') for n in CA}; that = pool.submit(run, 'manh'); R = {n: r.result() for n, r in R.items()}; cu = {d: r.result() for d, r in cu.items()}; that = that.result()
    for n, (_, loi, chu) in CA.items(): c, o = R[n]; ok = chu in o and bool(c) == bool(loi); kq.append((f'{n}: {chu}', ok)); None if ok else print(n, o[-1500:])
    khoi = dict(zip(G.DS, R['dem_chu'][1].split('#####')[1:]))
    for d in G.DS:
        for a in G.ARMS:
            m = re.search(rf'{a} +epoch 2 +train (\d+)/\d+ .*?dev (\d+)/', khoi[d]); f = re.search(rf'hướng {a} +train ([\d.]+).*?dev ([\d.]+).*?gộp ([\d.]+)', khoi[d]); q = cu[d][a]; e = max(abs(float(x) - y) for x, y in zip(f.groups(), q['F'])); kq.append((f"đường cũ, {d} {a}: đúng hướng {q['n']} và {[int(x) for x in m.groups()]}; Macro-F1 lệch tối đa {e:.4f}", [int(x) for x in m.groups()] == q['n'] and e < .0051))
    kq.append(('file giả không được chấm như thật', that[0] != 0 and 'chạy thử lẫn với file thật' in that[1])); b = dict(a=88, b=70, n=134, gop=2., gop_duoi=.1, dev=1.)
    for s, st, m in (({}, None, 'ĐẠT C1 và C2 ->'), ({}, dict(gop=0.), 'ĐẠT CẢ BA'), ({}, dict(gop=-.01), 'TRƯỢT C3'), ({'a': 87}, None, 'TRƯỢT C1'), ({'b': 88}, None, 'TRƯỢT C1'), ({'gop_duoi': 0.}, None, 'TRƯỢT C2'), ({'dev': .99}, None, 'TRƯỢT C2')): kq.append((f'kết luận {s} {st} -> {m}', m in G.ket_luan({**b, **s}, st)[3]))
    print('\n'.join(f'  {"ĐÚNG" if v else "SAI "}  {n}' for n, v in kq) + f'\n{sum(bool(v) for _, v in kq)}/{len(kq)} đúng'); print(R['dem_chu'][1]); print(R['manh'][1][-900:]); sys.exit(not all(v for _, v in kq))
