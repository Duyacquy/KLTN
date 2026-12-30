# -*- coding: utf-8 -*-
"""BẢNG CHÍNH CỦA GIẢI PHÁP 2 theo cách chia gốc: học trò nhãn mềm so với 3 baseline, tiêu chí K1 (docs/G2_VONG2_THIET_KE.txt mục 12, chốt 2026-12-30 trước khi có điểm nào của vòng 2). CPU, dưới 1 phút.
  python -X utf8 tools/v2_chinh.py             bảng trên DEV, chỉ báo kèm. Không đọc dự đoán test của học trò
  python -X utf8 tools/v2_chinh.py --mo-test   MỞ TEST, đúng một lần. Ghi results/g2_v2_test_output.txt
Từ chối mở test nếu: đã có file kết quả; thiếu học trò của A3; hoặc không qua cổng A (tools/v2_local.py). Cổng A được tính lại ngay tại đây từ file gốc.
  --thu --g2=... --dump=... --soft=... --ra=...   chỉ để tools/v2_test.py chạy với dữ liệu giả

Học trò: 3 seed S_mem của vòng 1, học toàn bộ train, epoch chọn trên dev; dự đoán nằm trong g2_<ds>_V1V2.zip. Baseline: 3 seed đã có, LRKF patience 3.
Macro-F1 trên toàn bộ bài, TB 3 seed rồi mới trừ. CI 95% bootstrap theo chủ đề, 2000 lần."""
import contextlib, datetime, glob, io, json, os, sys, zipfile
import numpy as np
A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2_local as V                                              # noqa: E402
from common import L, Boot, fmt                                   # noqa: E402
V2, G, DS, S3 = V.V2, V.G, V.DS, (42, 1234, 2025); KD = dict(mem='học trò, nhãn mềm (PHƯƠNG PHÁP)', cung='nhãn cứng (N0)', deu='làm mượt đều')
FILE = {ds: dict(sitpcl=f'sitpcl_dump/sitpcl_dump_{l}_seed{{}}.json', stbase=f'stbase_dump/stbase_dump_{l}_seed{{}}.json', lrkf=f'scd_dump/scd_dump_{v}_seed{{}}_p3.json') for ds, l, v in (('zscsd', 'zh', 'zh_LRKFv1'), ('stance', 'en', 'en_LRKFunified'))}


class Tap:
    """Một tập theo cách chia gốc: mọi bài, đúng thứ tự file."""
    def __init__(self, ds, sp):
        ex = L.M.load_split(ds, sp); self.y, self.t, self.n = np.array([e['y'] for e in ex]), np.array([e['target'] for e in ex]), len(ex)


def baselines(ds, sp, T):
    out = {}
    for b, pat in FILE[ds].items():
        out[b] = []
        for s in S3:
            d = json.load(open(f'{L.ROOT}/results/{pat.format(s)}', encoding='utf-8')); r = d[sp]; assert d['seed'] == s and (b != 'lrkf' or d['patience'] == 3), f'{b} seed {s}: sai seed hoặc patience'
            assert len(r) == T.n and all(int(x['label']) == y and str(x['target']) == t for x, y, t in zip(r, T.y, T.t)), f'{b} seed {s}: lệch bài hoặc nhãn với dữ liệu gốc'; out[b].append(np.array([x['P'] for x in r], float).argmax(1))
    return out


def students(folders, ds, sp, T, thu):
    """{kiểu: [dự đoán của 3 seed]}. Với test: kiểm đủ bài ở MỌI file rồi mới trả về, để lỗi định dạng không làm lộ điểm nào."""
    D, out = G.load(folders, ds, thu), {}
    for k in KD:
        out[k] = []
        for s in S3:
            n = f'S_{k}_s{s}'; d = G.pick(D, n); n = n if d is D[n] else n + '_lai'; assert d['seed'] == s + 100 * n.endswith('_lai'); e = d['dev'][d['epoch'] - 1] if sp == 'dev' else read_test(folders, ds, n, d, thu)
            assert sorted(e['idx']) == list(range(T.n)), f'{n} {sp}: thiếu hoặc thừa bài'; o = np.array(e['out'], float); assert o.shape == (T.n, 3) and np.isfinite(o).all(); p = np.empty(T.n, int); p[e['idx']] = o.argmax(1); out[k].append(p)
    return out


def read_test(folders, ds, n, d, thu):
    """Chỗ DUY NHẤT trong repo đọc file g2_test_*."""
    H = [json.loads(zipfile.ZipFile(z).read(f)) for z in sorted({os.path.abspath(q) for fd in folders for q in glob.glob(f'{fd}/g2_{ds}_*.zip')}) for f in zipfile.ZipFile(z).namelist() if f == f'g2_test_{ds}_{n}.json']
    assert H and all(h == H[0] for h in H), f'{n}: thiếu file test hoặc hai bản khác nhau'; h = H[0]; assert (h['dataset'], h['run'], h['seed'], h['epoch'], bool(h['smoke'])) == (ds, d['run'], d['seed'], d['epoch'], thu), f'{n}: file test không khớp lần huấn luyện'; return h['test']


def bang(ds, sp, T, S, R):
    """In bảng -> {baseline: véc tơ học trò − baseline}"""
    B = Boot(T.y, T.t); rows = {**{KD['mem']: S['mem']}, **{V.BASE[b]: R[b] for b in R}, **{KD[k]: S[k] for k in ('cung', 'deu')}}; F = {n: np.mean([B.f1(p) for p in v], 0) for n, v in rows.items()}
    print(f'\n{"=" * 110}\n{L.NAME[ds]} — {sp.upper()} ({T.n} bài, {len(set(T.t))} chủ đề), TB 3 seed\n{"=" * 110}'); V.table(rows, T, F, KD['mem'], 'học trò')
    print('  từng seed (42, 1234, 2025): ' + ' | '.join(f'{n.split(",")[0]} ' + ', '.join(f'{V.macro(p, T.y):.2f}' for p in v) for n, v in rows.items())); return {b: F[KD['mem']] - F[V.BASE[b]] for b in R}


def cong_a(fd, soft_dir, thu):
    """Tính lại cổng A và K2 từ file gốc. -> (qua cổng A, đạt K2) hoặc None nếu thiếu học trò."""
    mc, md = {}, {}
    for ds in DS:
        D = V2.read(fd, f'v2_{ds}_', thu); miss = [n for kd in ('mem', 'deu') for k in range(5) for j in V.BAN if (n := f'S_{kd}_{k}_v{j}') not in D]
        if miss: print(f'  {L.NAME[ds]}: thiếu {len(miss)}/30 học trò của A3'); return None
        soft = json.load(open(f'{soft_dir}/soft_{ds}.json', encoding='utf-8')); assert bool(soft['smoke']) == thu
        X = L.Ladder(ds, L.load_dumps(f'{L.ROOT}/results/bt_dump_sua', ds, False), False); mc[ds], md[ds] = V.stage_a(ds, D, soft, X, thu)[3:5]
    return V.conclude_a(mc, md)


def main():
    opt = {a.split('=')[0]: a.split('=', 1)[-1] for a in A}; assert set(opt) <= {'--mo-test', '--thu', '--g2', '--dump', '--soft', '--ra'}, f'tham số lạ: {A}'; thu, R = '--thu' in opt, L.ROOT
    assert thu or not set(opt) & {'--g2', '--dump', '--soft', '--ra'}, 'đổi thư mục chỉ dùng khi --thu'; assert not thu or {'--g2', '--dump', '--soft', '--ra'} <= set(opt), '--thu phải chỉ rõ cả 4 thư mục'; g2 = [opt['--g2']] if '--g2' in opt else [f'{R}/results/g2_dump', R]; ra = opt.get('--ra', f'{R}/results') + '/g2_v2_test_output.txt'
    if '--mo-test' in opt:
        if os.path.exists(ra): sys.exit(f'TỪ CHỐI: test đã mở, kết quả ở {ra}. Chỉ mở một lần.')
        a = cong_a([opt['--dump']] if '--dump' in opt else [f'{R}/results/g2_v2_dump', R], opt.get('--soft', f'{R}/results/g2_v2_soft'), thu)
        if a is None or not a[0]: sys.exit('TỪ CHỐI: ' + ('chưa có đủ kết quả A3' if a is None else 'không qua cổng A nên DỪNG') + ', không mở test.')
    if thu: print('*** CHẠY THỬ: số dưới đây KHÔNG phải kết quả ***')
    for ds in DS: T = Tap(ds, 'dev'); bang(ds, 'dev', T, students(g2, ds, 'dev', T, thu), baselines(ds, 'dev', T))
    print('\nDEV chỉ báo kèm: epoch chọn trên chính dev và dev đã dùng nhiều lần. K1 chấm trên TEST.')
    if '--mo-test' not in opt: return
    TT = {ds: Tap(ds, 'test') for ds in DS}; BT = {ds: baselines(ds, 'test', TT[ds]) for ds in DS}                       # mọi thứ khác phải chạy được trước khi mở
    with open(ra, 'x', encoding='utf-8') as f: f.write(f'MỞ TEST {datetime.datetime.now():%Y-%m-%d %H:%M}. Nếu dưới dòng này không có gì thì script đã dừng giữa chừng: xem lỗi trước, đừng xoá file để chạy lại.\n')
    ST = {ds: students(g2, ds, 'test', TT[ds], thu) for ds in DS}; o = io.StringIO()
    with contextlib.redirect_stdout(o):
        E = {(ds, b): v for ds in DS for b, v in bang(ds, 'test', TT[ds], ST[ds], BT[ds]).items()}; V.conclude_b(E)
        print(f'\nCỔNG A: qua. K2: {"đạt" if a[1] else "TRƯỢT, phải ghi kèm"}.\nPHẢI GHI KÈM: thiết kế sau khi đã thấy test (Giải pháp 1 mở test 2026-12-28; điểm test của 3 baseline đã biết từ trước).')
    with open(ra, 'a', encoding='utf-8') as f: f.write(o.getvalue())
    print(o.getvalue() + f'\nđã ghi {ra}')


if __name__ == '__main__':
    main()
