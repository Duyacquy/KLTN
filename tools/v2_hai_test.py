# -*- coding: utf-8 -*-
"""Chạy thử script chấm thế hệ hai bằng DỮ LIỆU GIẢ, trước khi có kết quả GPU (docs/G2_THE_HE_HAI_THIET_KE.txt mục 7). Khoảng 1 phút. File giả ghi smoke = True, nằm ngoài repo.
  python -X utf8 tools/v2_hai_test.py <thư mục tạm>"""
import concurrent.futures as cf, copy, json, os, re, subprocess, sys, zipfile
import numpy as np
from sklearn.metrics import f1_score
TMP = os.path.abspath(sys.argv[1]).replace('\\', '/'); sys.argv = sys.argv[:1]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import v2_hai as H                                                # noqa: E402
L, V2 = H.L, H.V2; ds = 'zscsd'; T = L.Split(ds, 'train'); fo, sd, cn = V2.groups(ds), V2.control_seeds(ds), H.cach_noi(ds); idx = np.array([e['idx'] for e in T.ex]); kq = []
MA = {k: v['ma'] for k, v in json.load(open(f'{L.ROOT}/results/g2_v2_soft/soft_{ds}.json', encoding='utf-8'))['fold'].items()}; M = V2.read([f'{L.ROOT}/results/g2_v2_dump', L.ROOT], f'v2_{ds}_S_', False); G1 = [H.outs(T, [V2.pick(M, f'mem_{k}_v{j}', lambda *_: None) for k in range(5)]) for j in range(3)]


def fake(ten, share, sua=lambda D: None, smoke=True):
    """Thế hệ hai giả = thế hệ một thật, sửa đúng (share > 0) hoặc làm hỏng (share < 0) một phần bài. -> hiệu đúng, tính bằng sklearn"""
    rng, D, h = np.random.default_rng(4), {}, []
    for j, O in enumerate(G1):
        O = O.copy(); p = O.argmax(1)
        if share: ix = np.flatnonzero((p != T.y) if share > 0 else (p == T.y)); ix = rng.choice(ix, int(abs(share) * len(ix)), replace=False); O[ix] = np.eye(3)[T.y[ix] if share > 0 else (T.y[ix] + 1) % 3] * 3.
        h.append(100 * (f1_score(T.y, O.argmax(1), average='macro') - f1_score(T.y, p, average='macro')))
        for k in range(5):
            m = T.fold == k; hoc = set(T.t[~m]); cach = {t: [list(v) for v in sorted(cn[t])] for t in sorted(hoc) if t in cn}
            D[f'{k}_v{j}'] = dict(dataset=ds, run='S_hai', fold=k, seed=sd[k][j], smoke=smoke, patience=3, ma=MA[str(k)], log=[dict(loss=1.5, excess=.9), dict(loss=.9, excess=.3)], cach=cach, hoc=sorted(hoc | {u for v in cach.values() for u, _ in v}), q={'3L': dict(epoch=2, score=0, held=dict(idx=idx[m].tolist(), out=O[m].tolist(), r=[0.] * int(m.sum())))})
    sua(D); d = f'{TMP}/{ten}'; os.makedirs(d, exist_ok=True)
    with zipfile.ZipFile(f'{d}/v2_{ds}_hai.zip', 'w', zipfile.ZIP_DEFLATED) as z: [z.writestr(f'v2_{ds}_H2_{n}.json', json.dumps(v)) for n, v in D.items()]
    return float(np.mean(h))


def run(ten, *a): r = subprocess.run([sys.executable, '-X', 'utf8', f'{HERE}/v2_hai.py', f'--dump={TMP}/{ten}', *(a or ('--thu',))], capture_output=True, text=True, encoding='utf-8', env=dict(os.environ, PYTHONWARNINGS='ignore')); return r.returncode, r.stdout + r.stderr


def sap(D, lai): D['2_v1_lai'] = copy.deepcopy(D['2_v1']); D['2_v1_lai']['seed'] += 100; D['2_v1']['log'] = [dict(loss=1.5, excess=.9), dict(loss=1.5, excess=.88)]; D['2_v1']['q']['3L']['held']['out'] = [[9., 0., 0.]] * len(D['2_v1']['q']['3L']['held']['idx']); None if lai else D.pop('2_v1_lai')
def lo(D): t = next(t for t in fo if fo[t] == 3 and t not in set(T.t)); D['3_v0']['hoc'].append(t)          # học nhầm CÁCH PHÁT BIỂU KHÁC của một chủ đề đang chấm
def cach(D): t = next(iter(D['1_v0']['cach'])); D['1_v0']['cach'][t][0][1] ^= True                          # sai chiều của một cách phát biểu
CA = {'tot': (.03, None, 0, 'QUA BƯỚC 1'), 'nhu_cu': (0, None, 0, 'DỪNG'), 'hong': (-.03, None, 0, 'DỪNG'), 'sap_lai': (.03, lambda D: sap(D, True), 0, 'QUA BƯỚC 1'), 'sap_thieu': (.03, lambda D: sap(D, False), 1, 'KeyError'),
      'seed': (.03, lambda D: D['0_v2'].update(seed=5), 1, 'không khớp đối chứng'), 'ro_ri': (.03, lo, 1, 'RÒ RỈ'), 'cach': (.03, cach, 1, 'danh sách cách phát biểu không khớp'), 'thieu': (.03, lambda D: D.pop('4_v2'), 1, 'THIẾU 1/15')}
exp = {n: fake(n, s, f or (lambda D: None)) for n, (s, f, _, _) in CA.items()}; exp['ma'] = fake('ma', .03, lambda D: D['0_v0'].update(ma='sai'), smoke=False)
with cf.ThreadPoolExecutor(4) as pool: R = dict(zip(CA, pool.map(run, CA)))
for n, (s, f, rc, chu) in CA.items():
    c, o = R[n]; ok = (c != 0) == bool(rc) and chu in o; so = ''
    if not rc: v = float(re.search(r'ở ZS-CSD ([+-][\d.]+)', o).group(1)); ok &= abs(v - exp[n]) < .006; so = f'in {v:+.2f}, đúng {exp[n]:+.2f}'
    kq.append((f'{n}: {chu} {so}', ok)); None if ok else print(o[-1500:])
r = subprocess.run([sys.executable, '-X', 'utf8', f'{HERE}/v2_hai.py', f'--dump={TMP}/ma'], capture_output=True, text=True, encoding='utf-8'); kq.append(('ma: từ chối nhãn mềm khác', r.returncode and 'nhãn mềm khác với thế hệ một' in r.stderr))
r = subprocess.run([sys.executable, '-X', 'utf8', f'{HERE}/v2_hai.py', f'--dump={TMP}/tot'], capture_output=True, text=True, encoding='utf-8'); kq.append(('file chạy thử không được chấm như thật', r.returncode and 'file chạy thử lẫn với file thật' in r.stderr))
for d, m in (({'zscsd': -.1}, 'KHÔNG ĐẠT'), ({'zscsd': 0.}, 'KHÔNG ĐẠT'), ({'zscsd': .01}, 'QUA BƯỚC 1'), ({'zscsd': .5, 'stance': 1.5}, 'ĐẠT'), ({'zscsd': .5, 'stance': 1.49}, 'NHỈNH HƠN'), ({'zscsd': 3, 'stance': 0.}, 'KHÔNG ĐẠT'), ({'zscsd': 3, 'stance': -.1}, 'KHÔNG ĐẠT')): kq.append((f'kết luận {d} -> {m}', H.ket_luan(d) == m))
print('\n'.join(f'  {"ĐÚNG" if v else "SAI "}  {n}' for n, v in kq) + f'\n{sum(bool(v) for _, v in kq)}/{len(kq)} đúng'); print(R['tot'][1]); sys.exit(not all(v for _, v in kq))
