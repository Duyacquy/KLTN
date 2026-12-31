# -*- coding: utf-8 -*-
"""CHẤM G4 "mỗi câu là một chủ đề" theo tiêu chí chốt trước (docs/G4_CAU_LAM_CHU_DE.txt mục 4 và 7). CPU, dưới 1 phút. Chỉ TRAIN NGOÀI MẪU và DEV, không có số test.
  python -X utf8 tools/g4_local.py       cần g4_zscsd_cau.zip và g4_stance_cau.zip ở thư mục gốc repo
  --dump=...  thư mục khác chứa 2 file zip        --thu  nhận file giả (smoke = True): chỉ kiểm code, không phải kết quả"""
import contextlib, io, json, os, re, sys, warnings, zipfile
import numpy as np
A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), 'g2_pretest'), os.path.dirname(os.path.abspath(__file__))]
from common import L, Boot, fmt                                   # noqa: E402
warnings.filterwarnings('ignore', category=FutureWarning); ARMS, DS = ('goc', 'cau'), ('zscsd', 'stance'); lo = lambda d: np.percentile(d[1:], 2.5)
PHU = re.compile(r'反对|反感|讨厌|厌恶|排斥|不好|不应|不喜欢|不愿|质疑|没什么|抵制|不该|不支持|拒绝|不要|不用')      # chủ đề dạng phủ định, chỉ để báo kèm
CHAY = [f'{k}_v{v}' for v in range(3) for k in range(5)] + [f'day_du_s{s}' for s in (42, 1234, 2025)]


def nhan_nut(S, sp):
    """Nhãn dùng để học của từng bài (bài trùng chữ mà nhãn khác nhau: lấy đa số, hoà thì None). Chỉ để kiểm file; điểm luôn tính với nhãn thật của từng bài."""
    with contextlib.redirect_stdout(io.StringIO()): return {i: n['y'] for n in L.D.build_nodes(S.ex, sp).values() for i in n['idx']}


def load(ds, fd, thu):
    """{(nhánh, lần chạy): nội dung file}, đã qua mọi phép kiểm"""
    z = zipfile.ZipFile(f'{fd}/g4_{ds}_cau.zip'); ten = z.namelist(); thieu = [f'{a}_{c}' for a in ARMS for c in CHAY if f'g4_{ds}_{a}_{c}.json' not in ten]
    if thieu: raise SystemExit(f'THIẾU {len(thieu)}/36 mạng ({ds}): {thieu[:5]}. Chưa chấm.')
    D = {(a, c): json.loads(z.read(f'g4_{ds}_{a}_{c}.json')) for a in ARMS for c in CHAY}; T, V = L.Split(ds, 'train'), L.Split(ds, 'dev'); td = set(T.t); NH = {'held': nhan_nut(T, 'train'), 'dev': nhan_nut(V, 'dev')}
    for (a, c), d in D.items():
        n = f'{ds} {a}_{c}'; k = -1 if c[0] == 'd' else int(c[0]); assert (d['dataset'], d['arm'], d['fold']) == (ds, a, k), f'{n}: sai loại file'; assert bool(d['smoke']) == thu, f'{n}: file chạy thử lẫn với file thật'
        assert not d['sap'], f'{n}: mạng bị sập'; assert d['seed'] == D['goc', c]['seed'], f'{n}: hai nhánh khác seed'; giu = {t for t, f in zip(T.t, T.fold) if f == k}
        assert not set(d['hoc']) & giu, f'{n}: RÒ RỈ, đã học chủ đề của phần đang chấm'; assert set(d['hoc']) == td - giu, f'{n}: tập chủ đề được học không đúng'; assert set(d['out']) == ({'held', 'dev'} if k >= 0 else {'dev'}), f'{n}: sai các tập được chấm'
        for sp, S in (('held', T), ('dev', V)):
            if sp in d['out']:
                o = d['out'][sp]; ix = [i for g in o['idx'] for i in g]; can = {e['idx'] for e, f in zip(S.ex, S.fold if sp == 'held' else np.zeros(S.n)) if sp == 'dev' or f == k}
                assert len(ix) == len(set(ix)) and set(ix) == can, f'{n}: thiếu hoặc thừa bài ở {sp}'; assert all(NH[sp][i] == y for g, y in zip(o['idx'], o['y']) for i in g), f'{n}: nhãn trong file khác nhãn thật'; assert np.isfinite(np.array(o['chu_de'], float)).all()
    return T, V, D


def dau_ra(S, ds_, sp, cot='chu_de'):
    """Đầu ra 3 lớp theo từng bài đăng, gộp các file của một bản"""
    O = np.full((S.n, 3), np.nan)
    for d in ds_:
        for g, o in zip(d['out'][sp]['idx'], d['out'][sp][cot]): O[[S.pos[i] for i in g]] = o
    assert np.isfinite(O).all(); return O


def cham(S, P, Q):
    """P: {nhánh: [đầu ra từng bản]}, Q: phần của từng bài (dev: 0 hết). -> {thước đo: {nhánh: vector bootstrap TB các bản}}"""
    B = Boot(S.y, S.t); m = S.y < 2; ph, lt = L.FoldAUC(S.y[m] == 0, S.t[m], Q[m]), L.FoldAUC(m, S.t, Q); tb = lambda f, O: np.mean([f(o) for o in O], 0)
    return dict(F1={a: tb(lambda o: B.f1(o.argmax(1)), O) for a, O in P.items()}, phe={a: tb(lambda o: ph((o[:, 0] - o[:, 1])[m]), O) for a, O in P.items()}, LT={a: tb(lambda o: lt(np.logaddexp(o[:, 0], o[:, 1]) - o[:, 2]), O) for a, O in P.items()})


def cap_la(S, D, runs, sp):
    """AUC 'hai câu cùng phe?' trên cây chưa thấy: {nhánh: vector bootstrap TB các bản}"""
    R, y = {}, nhan_nut(S, 'train' if sp == 'held' else 'dev')
    for a in ARMS:
        R[a] = []
        for ban in runs:
            r = [x + [D[a, c]['fold'] if sp == 'held' else 0] for c in ban for x in D[a, c]['out'][sp]['cap']]; same = np.array([x[2] for x in r]); i = [S.pos[x[0]] for x in r]; j = [S.pos[x[1]] for x in r]
            assert all((y[x[0]] == y[x[1]]) == bool(x[2]) and y[x[0]] in (0, 1) for x in r) and (S.t[i] == S.t[j]).all(); R[a].append(L.FoldAUC(same == 1, S.t[i], np.array([x[-1] for x in r]))(np.array([x[3] - x[4] for x in r])))
    return {a: np.mean(v, 0) for a, v in R.items()}


def ket_luan(h):
    """h: hiệu cau − goc. Tiêu chí mục 4 + 7. -> (T1, T2, T3, nhánh kết luận)"""
    T1 = h['phe_giu_can_duoi'] > 0 and h['phe_dev'] > 0; T2 = h['F1_giu_can_duoi'] > 0 and h['F1_dev'] > 0; T3 = h['st_giu'] >= -.5 and h['st_dev'] >= -.5
    if T1: return T1, T2, T3, 'ĐẠT CẢ BA' if T2 and T3 else 'CHỈ ĐẠT T1'
    return T1, T2, T3, 'TRƯỢT T1, cặp câu lạ >= 70' if h['cap'] >= 70 else 'TRƯỢT T1, cặp câu lạ < 60' if h['cap'] < 60 else 'TRƯỢT T1, cặp câu lạ ở giữa'


NOI = {'ĐẠT CẢ BA': 'viết thiết kế giải pháp hoàn chỉnh, so với 3 baseline và học trò của Giải pháp 2 trên DEV.', 'CHỈ ĐẠT T1': 'cơ chế đúng nhưng chưa đủ lợi: xem lại cách dùng, CHƯA gọi là giải pháp.', 'TRƯỢT T1, cặp câu lạ >= 70': 'học được đồng ý / phản đối giữa hai câu nhưng không chuyển sang chủ đề: thử lấy phe ở bài gốc rồi truyền theo quan hệ.',
       'TRƯỢT T1, cặp câu lạ < 60': 'PLM cỡ này không học được cả quan hệ câu - câu: BỎ hướng này.', 'TRƯỢT T1, cặp câu lạ ở giữa': 'không kết luận được hỏng ở đâu.'}


def main():
    opt = {a.split('=')[0]: a.split('=', 1)[-1] for a in A}; assert set(opt) <= {'--dump', '--thu'}, f'tham số lạ: {A}'; thu = '--thu' in opt; fd = opt.get('--dump', L.ROOT); K = {}
    if thu: print('*** CHẠY THỬ BẰNG DỮ LIỆU GIẢ: số dưới đây KHÔNG phải kết quả ***')
    for ds in DS:
        T, V, D = load(ds, fd, thu); giu, dv = [[f'{k}_v{v}' for k in range(5)] for v in range(3)], [[c] for c in CHAY[15:]]; print(f'\n{"=" * 118}\n{L.NAME[ds]}: 36/36 mạng hợp lệ\n{"=" * 118}')
        for sp, S, runs, Q, ten in (('held', T, giu, T.fold, f'CHỦ ĐỀ GIỮ LẠI ({T.n} bài, {len(set(T.t))} chủ đề, TB 3 bản)'), ('dev', V, dv, np.zeros(V.n, int), f'DEV, mạng học toàn bộ train ({V.n} bài, {len(set(V.t))} chủ đề, TB 3 seed)')):
            P = {a: [dau_ra(S, [D[a, c] for c in r], sp) for r in runs] for a in ARMS}; R = cham(S, P, Q); R['cap'] = cap_la(S, D, runs, sp); K[ds, sp] = R; print(f'\n  {ten}\n    {"":<34}{"goc":>8}{"cau":>8}    cau − goc')
            for n, q in (('Macro-F1', 'F1'), ('AUC "phe nào?"', 'phe'), ('AUC "có lập trường?"', 'LT'), ('AUC cặp câu lạ: cùng phe?', 'cap')): print(f'    {n:<34}{R[q]["goc"][0]:>8.2f}{R[q]["cau"][0]:>8.2f}    {fmt(R[q]["cau"] - R[q]["goc"])[0]}')
            print('    F1 từng bản, cau − goc: ' + ', '.join(f'{Boot(S.y, S.t).f1(b.argmax(1))[0] - Boot(S.y, S.t).f1(a.argmax(1))[0]:+.2f}' for a, b in zip(P['goc'], P['cau'])) + '   | số bài đoán ủng hộ / phản đối / trung lập: ' + ', '.join(a + ' ' + '/'.join(f'{100 * np.mean([np.mean(o.argmax(1) == c) for o in P[a]]):.0f}%' for c in range(3)) for a in ARMS) + ' (thật ' + '/'.join(f'{100 * np.mean(S.y == c):.0f}%' for c in range(3)) + ')')
            f = {a: 100 * np.mean([np.mean(np.sign(o[:, 0] - o[:, 1]) != np.sign(q[:, 0] - q[:, 1])) for o, q in zip(P[a], [dau_ra(S, [D[a, c] for c in r], sp, 'chu_de_dao') for r in runs])]) for a in ARMS}; print(f'    Thêm "反对：" / "It is not true that:" trước chủ đề thì đổi phe ở: goc {f["goc"]:.0f}% số bài, cau {f["cau"]:.0f}%')
            if ds == 'zscsd':
                g = np.array([bool(PHU.search(t)) for t in S.t])
                for n, m in (('thuận', ~g), ('phủ định', g)): X = {a: np.mean([Boot(S.y[m], S.t[m]).f1(o[m].argmax(1)) for o in P[a]], 0) for a in ARMS}; print(f'    F1, chủ đề dạng {n:<18}{X["goc"][0]:>8.2f}{X["cau"][0]:>8.2f}    {fmt(X["cau"] - X["goc"])[0]}')
    d = lambda ds, sp, q: K[ds, sp][q]['cau'] - K[ds, sp][q]['goc']; h = dict(phe_giu_can_duoi=lo(d('zscsd', 'held', 'phe')), phe_dev=d('zscsd', 'dev', 'phe')[0], F1_giu_can_duoi=lo(d('zscsd', 'held', 'F1')), F1_dev=d('zscsd', 'dev', 'F1')[0], st_giu=d('stance', 'held', 'F1')[0], st_dev=d('stance', 'dev', 'F1')[0], cap=K['zscsd', 'held']['cap']['cau'][0])
    T1, T2, T3, kl = ket_luan(h); o = lambda b: 'ĐẠT  ' if b else 'TRƯỢT'; bar = '#' * 118
    print(f'\n{bar}\nTIÊU CHÍ (docs/G4_CAU_LAM_CHU_DE.txt mục 4 và 7), hiệu = cau − goc\n{bar}\nT1 đọc được phe ở chủ đề lạ (ZS)   {o(T1)}   giữ lại {fmt(d("zscsd", "held", "phe"))[0]}, dev {h["phe_dev"]:+.2f}\nT2 có lợi thật (F1, ZS)            {o(T2)}   giữ lại {fmt(d("zscsd", "held", "F1"))[0]}, dev {h["F1_dev"]:+.2f}\nT3 không hại Stance (F1 >= -0.5)   {o(T3)}   giữ lại {h["st_giu"]:+.2f}, dev {h["st_dev"]:+.2f}\nCặp câu lạ (ZS, giữ lại, cau)      {h["cap"]:.1f}\nKẾT LUẬN: {kl} -> {NOI[kl]}\n{bar}')


if __name__ == '__main__': main()
