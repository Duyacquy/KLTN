# -*- coding: utf-8 -*-
"""VÒNG 2, BƯỚC A2: NHÃN MỀM KHÔNG RÒ RỈ cho học trò (docs/G2_VONG2_THIET_KE.txt mục 1). CPU, khoảng 1 phút. Không đọc dev, test.
  python -X utf8 tools/v2_soft.py             cần v2_<ds>_thay*.zip (bước A1) trong results/g2_v2_dump/ hoặc thư mục gốc repo
  --dump=... --ra=...   thư mục khác          --thu   nhận file chạy thử: chỉ kiểm code          --bo=zscsd|stance   chỉ làm một bộ

Học trò chấm trên phần k chỉ học nhãn mềm của 4 phần khác k. Nhãn mềm của phần j trong số đó:
  6 mạng     cặp bỏ ra {j, k}: học 3 phần còn lại
  bộ ghép    + phiếu + ngưỡng, y hệt vòng 1 (common.council_oof), học trên 3 phần khác j, k; điểm đầu vào của 3 phần đó cũng từ các mạng không thấy k
Ghi results/g2_v2_soft/soft_<ds>.json. CHỈ ghi khi cả 5 phần qua phép thử rò rỉ:
  (a) thay toàn bộ nhãn phần k bằng nhãn bịa   (b) thay mọi mạng có thấy phần k bằng số rác   -> nhãn mềm dành cho phần k phải giống hệt từng bit
  (c) phép thử có nhạy không: đổi nhãn một phần khác thì nhãn mềm PHẢI đổi, và nhãn mềm của vòng 1 PHẢI trượt phép (a)."""
import base64, glob, hashlib, json, os, sys, warnings, zipfile
import numpy as np
A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'g2_pretest'))
from common import L, Boot, View, council_oof                    # noqa: E402
warnings.filterwarnings('ignore', category=FutureWarning)
DS, RUNQ, SAP = ('zscsd', 'stance'), {'N0': ['3L'], 'N1E': ['E'], 'N3E': ['E'], 'N1D': ['O'], 'N2D': ['O', 'R'], 'N3D': ['O', 'R']}, .9
PAIRS = [(a, b) for a in range(5) for b in range(a + 1, 5)]; CTL = 'v2_{}_T_'
ent = lambda P: -(P * np.log(np.clip(P, 1e-12, 1))).sum(1).mean(); sha_ex = lambda ex: hashlib.sha256('\n'.join(f"{e['idx']}\t{e['target']}" for e in ex).encode()).hexdigest()


def read(folders, pre, thu):
    """{tên: dict} của mọi file <pre>*.json trong các zip v2_*. Hai bản cùng tên phải giống hệt nhau."""
    out = {}
    for z in sorted({os.path.abspath(f) for d in folders for f in glob.glob(f'{d}/v2_*.zip')}):
        with zipfile.ZipFile(z) as f:
            for n in f.namelist():
                if n.startswith(pre) and n.endswith('.json'):
                    d = json.loads(f.read(n)); k = n[len(pre):-5]; assert bool(d['smoke']) == thu, f'{z}:{n}: file chạy thử lẫn với file thật'
                    assert pre.startswith(f"v2_{d['dataset']}_") and d['patience'] == 3 and (k not in out or out[k] == d), f'{z}:{n}: sai bộ, sai patience hoặc hai bản khác nhau'; out[k] = d
    return out


def pick(D, k, note=print):
    """Lần chạy k, thay bằng bản chạy lại nếu bị sập (loss vượt mức thấp nhất ở epoch cuối > 90% epoch đầu; nhãn cứng: mức thấp nhất = 0)."""
    v = [e.get('excess', e['loss']) for e in D[k]['log']]
    if v[-1] > SAP * v[0]:
        note(f'  [SẬP] {k} (seed {D[k]["seed"]}): {v[0]:.2f} -> {v[-1]:.2f}; ' + ('dùng bản chạy lại' if k + '_lai' in D else 'THIẾU bản chạy lại')); return D[k + '_lai']
    return D[k]


def groups(ds):
    """{chủ đề train (mọi cách phát biểu): phần}: mọi cách phát biểu của một nhóm thuộc cùng một phần."""
    ex = L.M.load_split(ds, 'train'); g = L.M.topic_groups(ex); f = L.M.make_folds(L.M.pick_phrasing(ex)); gf = {g[t]: k for t, k in f.items()}; return {t: gf[g[t]] for t in g}


def teachers(ds, T, D, thu):
    """{(run, câu hỏi, cặp): (đầu ra, r)}, mảng dài T.n, chỉ có số ở 2 phần bị bỏ. Kiểm: chủ đề đã học đúng là 3 phần kia, bài dự đoán đúng là 2 phần bị bỏ."""
    fo, out = groups(ds), {}
    for a, b in PAIRS:
        need = np.isin(T.fold, (a, b))
        for run in RUNQ:
            d = pick(D, f'{run}_{a}{b}'); assert d['run'] == run and d['pair'] == [a, b]; hoc = {fo[t] for t in d['hoc']}
            assert not hoc & {a, b}, f'RÒ RỈ: {run}_{a}{b} đã học chủ đề của phần bị bỏ'; assert thu or set(d['hoc']) == set(T.t[~need]), f'{run}_{a}{b}: tập học không đúng 3 phần còn lại'
            for q in RUNQ[run]:
                h = d['q'][q]['held']; ix = np.array([T.pos[i] for i in h['idx']]); assert len(set(ix)) == len(ix) == need.sum() and need[ix].all(), f'{run}_{a}{b}: thiếu hoặc thừa bài'
                o = np.full((T.n, len(h['out'][0])), np.nan); r = np.full(T.n, np.nan); o[ix] = np.array(h['out'], float); r[ix] = h['r']; assert np.isfinite(o[ix]).all(); out[run, q, (a, b)] = o, r
                if q == 'R': continue
                v = np.logaddexp(o[:, 0], o[:, 1]) - o[:, 2] if q == '3L' else o[:, 0]            # bộ ghép chia điểm cho độ lệch chuẩn: 60 mạng thật của bậc thang cao nhất 6.1
                for g in (a, b):
                    w = v[T.fold == g]
                    if not np.abs(w).max() < 50 * w.std(): raise SystemExit(f'DỪNG: mạng {run}_{a}{b} (seed {d["seed"]}) cho điểm gần như hằng số ở phần {g}: coi như hỏng, cần huấn luyện lại mạng này.')
    return out


def nested(S, y, N, k):
    """Nhãn mềm dành cho học trò chấm phần k: mảng (số bài khác phần k, 3). S = Split chỉ gồm các bài khác phần k; y = nhãn của các bài đó; N = teachers()."""
    src = {}
    for run in RUNQ:
        for q in RUNQ[run]:
            v = [N[run, q, tuple(sorted((j, k)))] for j in range(5) if j != k]; m = [S.fold == j for j in range(5) if j != k]
            src[run, q] = tuple(sum(np.where(mm if z[i].ndim == 1 else mm[:, None], np.nan_to_num(z[i][S.full]), 0) for z, mm in zip(v, m)) for i in (0, 1))
    return council_oof(View(S, src, np.unique(S.fold, return_inverse=True)[1]), y, S.fold)[1]


def eps_of(H, Q):
    """Mức làm mượt đều có CÙNG entropy TB với 0.5·nhãn thật + 0.5·nhãn mềm (y hệt nbgen/g2_soft.py)."""
    goal = ent(.5 * H + .5 * Q); lo, hi = 0., 1.
    for _ in range(60):
        e = (lo + hi) / 2; lo, hi = (e, hi) if ent((1 - e) * H + e / 3) < goal else (lo, e)
    return e, goal


def sub(ds, T, k):
    S = L.Split(ds, 'train', {e['idx'] for e, f in zip(T.ex, T.fold) if f != k}); S.full = np.array([T.pos[e['idx']] for e in S.ex]); assert not (S.fold == k).any(); return S


def leak_test(T, S, N, k, Q, X):
    """Trả danh sách lỗi (rỗng = qua). Nhãn đưa vào nested() luôn cắt từ véc tơ nhãn của TOÀN BỘ train, để lỗi cắt sai cũng lộ ra."""
    rng = np.random.default_rng(100 + k); m = T.fold == k; bad = []; y2 = T.y.copy(); y2[m] = rng.integers(0, 3, m.sum()); assert (y2 != T.y).any()
    if not np.array_equal(nested(S, y2[S.full], N, k), Q): bad.append('(a) đổi nhãn phần k làm nhãn mềm đổi')
    N2 = {key: v if k in key[2] else (rng.normal(size=v[0].shape), rng.normal(size=v[1].shape)) for key, v in N.items()}
    if not np.array_equal(nested(S, T.y[S.full], N2, k), Q): bad.append('(b) mạng có thấy phần k ảnh hưởng tới nhãn mềm')
    y3 = T.y.copy(); j = (k + 1) % 5; y3[T.fold == j] = rng.permutation(y3[T.fold == j]); d = np.abs(nested(S, y3[S.full], N, k) - Q).max()
    if not d > 1e-3: bad.append('(c) đổi nhãn phần khác mà nhãn mềm không đổi: phép thử không nhạy')
    F = X.T; V = View(F, X.oof, F.fold); mk = F.fold == k; y4 = F.y.copy(); y4[mk] = rng.integers(0, 3, mk.sum())      # đối chứng âm, luôn chạy trên toàn bộ train: cách của vòng 1 phải bị phép (a) bắt được
    o = np.abs(council_oof(V, y4, F.fold)[1] - council_oof(V, F.y, F.fold)[1])[~mk].max()
    if not o > 1e-3: bad.append('(c) nhãn mềm vòng 1 đáng lẽ phải trượt phép thử')
    return bad, d, o


def make(ds, folders, ra, thu):
    D = read(folders, CTL.format(ds), thu); miss = [f'{r}_{a}{b}' for a, b in PAIRS for r in RUNQ if f'{r}_{a}{b}' not in D]; print(f'\n### {L.NAME[ds]}')
    if miss: print(f'  THIẾU {len(miss)}/60 mạng thầy: {miss[:8]}{"…" if len(miss) > 8 else ""}'); return None
    full = L.Split(ds, 'train'); T = L.Split(ds, 'train', {i for a, b in PAIRS for i in D[f'N0_{a}{b}']['q']['3L']['held']['idx']}) if thu else full; N = teachers(ds, T, D, thu); fold, B = {}, Boot(T.y, T.t)
    X = L.Ladder(ds, L.load_dumps(f'{L.ROOT}/results/bt_dump_sua', ds, False), False); Q1 = council_oof(View(full, X.oof, full.fold), full.y, full.fold)[1][[full.pos[e['idx']] for e in T.ex]]; nl = lambda P, y: -np.log(np.clip(P[np.arange(len(y)), y], 1e-6, 1)).mean()
    seeds = control_seeds(ds); print(f'  {"phần giữ lại":<14}{"bài học":>8}{"NLL nhãn mềm":>14}{"(vòng 1)":>10}{"Macro-F1 thầy":>15}{"eps":>7}   phép thử rò rỉ')
    for k in range(5):
        S = sub(ds, T, k); Q = nested(S, T.y[S.full], N, k); y = S.y; bad, d, o = leak_test(T, S, N, k, Q, X)
        print(f'  {k:<14}{S.n:>8}{nl(Q, y):>14.3f}{nl(Q1[S.full], y):>10.3f}{Boot(y, S.t).f1(Q.argmax(1))[0]:>15.2f}{eps_of(np.eye(3)[y], Q)[0]:>7.3f}   ' + ('TRƯỢT: ' + '; '.join(bad) if bad else f'QUA (đổi nhãn phần khác: lệch tới {d:.2f}; cách vòng 1 bị bắt: lệch tới {o:.2f})'))
        if bad: raise SystemExit('DỪNG: nhãn mềm chưa sạch, không ghi file.')
        e, goal = eps_of(np.eye(3)[y], Q); q = np.round(Q[:, :2] * 65535).astype('<u2'); b64 = lambda a: base64.b64encode(a.tobytes()).decode()
        fold[str(k)] = dict(n=S.n, eps=round(e, 6), entropy=round(goal, 6), idx=b64(np.array([v['idx'] for v in S.ex], '<u2')), b64=b64(q)); fold[str(k)]['ma'] = hashlib.sha256((fold[str(k)]['idx'] + fold[str(k)]['b64']).encode()).hexdigest()[:16]
    os.makedirs(ra, exist_ok=True); out = dict(dataset=ds, smoke=thu, n=full.n, sha=sha_ex(full.ex), seeds=seeds, fold=fold); json.dump(out, open(f'{ra}/soft_{ds}.json', 'w', encoding='utf-8', newline='\n'))
    print(f'  đã ghi {ra}/soft_{ds}.json'); return out


def control_seeds(ds):
    """seeds[phần][bản] = seed của lần N0 nhãn cứng làm đối chứng (bản 0: bậc thang đã sửa; bản 1, 2: vòng 1)."""
    import g2_local as G
    A0 = L.load_dumps(f'{L.ROOT}/results/bt_dump_sua', ds, False); D = G.load([f'{L.ROOT}/results/g2_dump', L.ROOT], ds, False)
    return [[A0['N0', k]['seed']] + [G.pick(D, f'N0_{k}_v{j}')['seed'] for j in (1, 2)] for k in range(5)]


if __name__ == '__main__':
    opt = {a.split('=')[0]: a.split('=', 1)[-1] for a in A}; assert set(opt) <= {'--dump', '--ra', '--thu', '--bo'}, f'tham số lạ: {A}'; bo = [opt['--bo']] if '--bo' in opt else DS
    f = [opt['--dump']] if '--dump' in opt else [f'{L.ROOT}/results/g2_v2_dump', L.ROOT]
    ok = [make(ds, f, opt.get('--ra', f'{L.ROOT}/results/g2_v2_soft'), '--thu' in opt) for ds in bo]
    print('\nĐã xong ' + ' và '.join(L.NAME[b] for b in bo) + '. Khi đủ cả 2 bộ: node tools/nbgen/make_v2.js tro' if all(ok) else '\nChưa đủ file.')
