# -*- coding: utf-8 -*-
"""CHẤM HỌC TRÒ THẾ HỆ HAI theo tiêu chí chốt trước (docs/G2_THE_HE_HAI_THIET_KE.txt mục 5). CPU, dưới 1 phút. Chấm trên TRAIN NGOÀI MẪU. KHÔNG đọc file dự đoán test nào.
  python -X utf8 tools/v2_hai.py       cần v2_zscsd_hai.zip (bước 1) và v2_zscsd_tro.zip (thế hệ một) trong results/g2_v2_dump/ hoặc thư mục gốc repo
  --dump=...  thư mục chứa file thế hệ hai      --thu  nhận file chạy thử: chỉ kiểm code, không phải kết quả

ĐIỂM THIẾT KẾ CHƯA GHI RÕ — CHỐT 2026-12-30, TRƯỚC KHI CHẠY GPU:
  (1) Quyết định bằng argmax. Một bản = dự đoán của 5 phần gộp lại; Macro-F1 trên toàn bộ bài, TB 3 bản rồi mới trừ. So với ngưỡng bằng số chưa làm tròn.
  (2) Bước 1 qua khi hiệu ở ZS > 0 (đúng 0 là không qua). Không qua -> KHÔNG ĐẠT, không chạy Stance.
  (3) Lần bị sập (phần loss vượt entropy ở epoch cuối > 90% epoch đầu): dùng bản chạy lại "_lai".
  (4) Dự đoán luôn dùng cách phát biểu gốc của chủ đề, như thế hệ một. Từ chối chấm nếu sai seed, sai nhãn mềm, sai danh sách cách phát biểu, hoặc đã học chủ đề của phần đang chấm."""
import collections, json, os, re, sys, warnings
import numpy as np
A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2_local as V                                              # noqa: E402
from common import L, Boot, macro, fmt                            # noqa: E402
warnings.filterwarnings('ignore', category=FutureWarning); V2 = V.V2; BAN = V.BAN; lo = V.lo
PHU = re.compile(r'反对|反感|讨厌|厌恶|排斥|不好|不应|不喜欢|不愿|质疑|没什么|抵制|不该|不支持|拒绝|不要|不用')      # chủ đề dạng phủ định, chỉ để báo kèm


def cach_noi(ds):
    """Tính lại độc lập với notebook: {chủ đề đang giữ: {(cách khác, ngược chiều?)}}."""
    F = L.M.load_split(ds, 'train'); g = L.M.topic_groups(F); keep = {e['target'] for e in L.M.pick_phrasing(F)}; Y = collections.defaultdict(dict); out = {}; [Y[e['target']].__setitem__(e['sents'], e['y']) for e in F]
    for t in keep:
        for u in Y:
            if u == t or g[u] != g[t]: continue
            c = set(Y[t]) & set(Y[u]); d = [Y[t][s] != Y[u][s] for s in c if Y[t][s] < 2 and Y[u][s] < 2]
            if len(c) >= .5 * min(len(Y[t]), len(Y[u])) and d: out.setdefault(t, set()).add((u, bool(np.mean(d) > .5)))
    return out


def outs(T, R):
    """Đầu ra 3 lớp ngoài mẫu của 5 phần."""
    O = np.full((T.n, 3), np.nan)
    for d in R:
        h = d['q']['3L']['held']; m = [i in T.pos for i in h['idx']]; O[[T.pos[i] for i in h['idx'] if i in T.pos]] = np.array(h['out'], float)[m]
    assert np.isfinite(O).all(); return O


def load(ds, folders, thu):
    """-> (T, đầu ra 3 bản thế hệ hai, đầu ra 3 bản thế hệ một); đã qua mọi phép kiểm"""
    D = V2.read(folders, f'v2_{ds}_H2_', thu); thieu = [f'{k}_v{j}' for j in BAN for k in range(5) if f'{k}_v{j}' not in D]
    if thieu: raise SystemExit(f'THIẾU {len(thieu)}/15 học trò thế hệ hai ({ds}): {thieu[:6]}. Chưa chấm.')
    fo, sd, soft, cn = V2.groups(ds), V2.control_seeds(ds), json.load(open(f'{L.ROOT}/results/g2_v2_soft/soft_{ds}.json', encoding='utf-8')), cach_noi(ds); full = L.Split(ds, 'train')
    T = L.Split(ds, 'train', {i for k in range(5) for i in D[f'{k}_v0']['q']['3L']['held']['idx']}) if thu else full; M = V2.read([f'{L.ROOT}/results/g2_v2_dump', L.ROOT], f'v2_{ds}_S_', False); hai, mot = [], []
    for j in BAN:
        R = [V2.pick(D, f'{k}_v{j}') for k in range(5)]
        for k, d in enumerate(R):
            n = f'thế hệ hai {k}_v{j}'; assert d['run'] == 'S_hai' and d['dataset'] == ds, f'{n}: sai loại file'; assert d['seed'] in (sd[k][j], sd[k][j] + 100), f'{n}: seed {d["seed"]} không khớp đối chứng {sd[k][j]}'
            assert thu or d['ma'] == soft['fold'][str(k)]['ma'], f'{n}: học bằng nhãn mềm khác với thế hệ một'
            hoc = {t for t in d['hoc'] if t in set(T.t)}; assert {t: {(u, b) for u, b in v} for t, v in d['cach'].items()} == {t: cn[t] for t in hoc if t in cn}, f'{n}: danh sách cách phát biểu không khớp'
        V.gather(T, R, fo, f'thế hệ hai bản {j}'); hai.append(outs(T, R)); mot.append(outs(full, [V2.pick(M, f'mem_{k}_v{j}', lambda *_: None) for k in range(5)])[[full.pos[e['idx']] for e in T.ex]])
    return T, hai, mot


def ket_luan(d):
    """d = {bộ: hiệu F1 (điểm)}. Tiêu chí mục 5; chưa có Stance thì chỉ kết luận bước 1."""
    if not d['zscsd'] > 0: return 'KHÔNG ĐẠT'
    if 'stance' not in d: return 'QUA BƯỚC 1'
    return 'KHÔNG ĐẠT' if not d['stance'] > 0 else 'ĐẠT' if (d['zscsd'] + d['stance']) / 2 >= 1 else 'NHỈNH HƠN'


def report(ds, T, hai, mot):
    B = Boot(T.y, T.t); mean = lambda f, O: np.mean([f(o) for o in O], 0); F = {n: mean(lambda o: B.f1(o.argmax(1)), O) for n, O in (('hai', hai), ('một', mot))}; d = F['hai'] - F['một']; P = {'học trò thế hệ hai': [o.argmax(1) for o in hai], 'học trò thế hệ một': [o.argmax(1) for o in mot]}
    print(f'\n### {L.NAME[ds]}: train ngoài mẫu, {T.n} bài, {len(set(T.t))} chủ đề, TB 3 bản'); V.table(P, T, {'học trò thế hệ hai': F['hai'], 'học trò thế hệ một': F['một']}, 'học trò thế hệ hai', 'thế hệ hai')
    print('  từng bản, hai trừ một: ' + ', '.join(f'{macro(a, T.y) - macro(b, T.y):+.2f}' for a, b in zip(*P.values()))); print('  Báo kèm, không quyết định gì:')
    fa = T.y < 2; e = lambda o: np.logaddexp(o[:, 0], o[:, 1]) - o[:, 2]; g = lambda o: o[:, 0] - o[:, 1]
    for n, m, y, f in (('AUC "có lập trường?"', np.ones(T.n, bool), fa, e), ('AUC "phe nào?"', fa, T.y == 0, g)): a = L.FoldAUC(y[m], T.t[m], T.fold[m]); x, z = mean(lambda o: a(f(o)[m]), hai), mean(lambda o: a(f(o)[m]), mot); print(f'    {n:<24}{z[0]:.1f} -> {x[0]:.1f}   {fmt(x - z)[0]}')
    if ds == 'zscsd':
        q = np.array([bool(PHU.search(t)) for t in T.t])
        for n, m in (('chủ đề dạng thuận', ~q), ('chủ đề dạng phủ định', q)):
            if m.any(): b = Boot(T.y[m], T.t[m]); x, z = (mean(lambda o: b.f1(o[m].argmax(1)), O) for O in (hai, mot)); print(f'    F1, {n:<22}{z[0]:.2f} -> {x[0]:.2f}   {fmt(x - z)[0]}   ({m.sum()} bài)')
    return d


def main():
    opt = {a.split('=')[0]: a.split('=', 1)[-1] for a in A}; assert set(opt) <= {'--dump', '--thu'}, f'tham số lạ: {A}'; thu = '--thu' in opt; fd = [opt['--dump']] if '--dump' in opt else [f'{L.ROOT}/results/g2_v2_dump', L.ROOT]
    if thu: print('*** CHẠY THỬ: số dưới đây KHÔNG phải kết quả ***')
    if V2.read(fd, 'v2_stance_H2_', thu): raise SystemExit('Có file thế hệ hai của Stance nhưng phần kiểm cho Stance chưa viết (chỉ viết khi qua bước 1).')
    d = report('zscsd', *load('zscsd', fd, thu)); m = ket_luan({'zscsd': d[0]}); bar = '#' * 110
    print(f'\n{bar}\nBƯỚC 1: thế hệ hai trừ thế hệ một ở ZS-CSD {fmt(d)[0]}\n{m}: ' + ('được viết notebook Stance (bước 2), sau khi duyệt.' if m == 'QUA BƯỚC 1' else 'DỪNG. Giữ học trò thế hệ một, không chạy Stance. Viết: "đã thử, không giúp".')
          + (' Hiệu này ' + ('có' if lo(d) > 0 else 'CHƯA có') + ' ý nghĩa thống kê.' if d[0] > 0 else '') + f'\n{bar}')


if __name__ == '__main__': main()
