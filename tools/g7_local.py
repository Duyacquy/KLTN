# -*- coding: utf-8 -*-
"""CHẤM G7 "khen hay chê sự việc gốc" theo tiêu chí chốt trước (docs/G7_DINH_HUONG_THEO_PHE.txt mục 4). CPU, dưới 1 phút. Chỉ TRAIN NGOÀI MẪU và DEV, KHÔNG đọc test.
  py -X utf8 tools/g7_local.py          cần g7_zscsd_huong.zip (và g7_stance_huong.zip nếu đã chạy) ở thư mục gốc repo
  --dump=...  thư mục khác chứa file zip        --thu  nhận file giả (smoke = True): chỉ kiểm code, không phải kết quả

Cách ghép vào học trò (y hệt phép thử tools/g6_loi/13_chot.py, dòng "+ phe, cả hai"):
  phe    : leo đồi trên đồ thị người, trọng số cạnh từ P(khác phe) của hai mạng N2D, N3D đã có
  hướng  : mỗi nhóm người có trả lời qua lại (thành phần liên thông) cộng điểm có dấu của cả phe, từ học trò và từ mạng G7
  trung lập: vẫn do học trò quyết định.  Trọng số 3 nguồn: hồi quy logistic trên 4 phần train ngoài mẫu, chấm phần còn lại; dev dùng trọng số học trên cả train ngoài mẫu."""
import json, os, re, sys, zipfile
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
A = sys.argv[1:]; sys.argv = sys.argv[:1]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, 'g5_pretest'))
from chung import L, Boot, fmt, macro, ngoai_mau, sm, vong1         # noqa: E402
from common import links, sig                                       # noqa: E402
ARMS, DS = ('cung_chieu', 'nhu_cu'), ('zscsd', 'stance'); CHAY = [(k, v) for v in range(3) for k in range(5)]; CONG = 88
PHU_DINH = dict(zscsd=r'不|没|反对|反感|讨厌|排斥|禁止|取消|消除|无用', stance=r'\b(?:not|fake|false|suspended|banned|refuses|stops)\b')      # đóng băng, phải trùng với notebook
RONG = dict(PHU_DINH, zscsd=PHU_DINH['zscsd'] + '|厌恶|质疑|抵制|拒绝|关停|打掉')                                                       # chỉ để báo độ nhạy, không phải tiêu chí
lat = lambda S, rx: np.array([-1. if len(re.findall(rx, t, re.I)) % 2 else 1. for t in S.t]); chuan = lambda v: v / max(v.std(), 1e-9)


# ------------------------------------------------ nạp và kiểm file ------------------------------------------------
def load(ds, fd, thu, T, V):
    """{(nhánh, phần, lượt): nội dung}, đã qua mọi phép kiểm"""
    z = zipfile.ZipFile(f'{fd}/g7_{ds}_huong.zip'); ten = set(z.namelist()); D = {}; td = set(T.t)
    for a in ARMS:
        for k, v in CHAY:
            n = f'{a}_{k}_v{v}'; c = [json.loads(z.read(f)) for f in (f'g7_{ds}_{n}.json', f'g7_{ds}_{n}_lai.json') if f in ten]; tot = [d for d in c if not d['sap']]
            if not c: raise SystemExit(f'THIẾU mạng {ds} {n}. Chưa chấm.')
            if not tot: raise SystemExit(f'{ds} {n}: mạng bị sập cả hai lần. Chưa chấm.')
            D[a, k, v] = tot[0]
    for (a, k, v), d in D.items():
        n = f'{ds} {a}_{k}_v{v}'; giu = {t for t, f in zip(T.t, T.fold) if f == k}
        assert (d['dataset'], d['arm'], d['fold']) == (ds, a, k), f'{n}: sai loại file'; assert bool(d['smoke']) == thu, f'{n}: file chạy thử lẫn với file thật'; assert d['phu_dinh'] == PHU_DINH[ds], f'{n}: danh sách chữ phủ định khác bản đóng băng'
        assert not set(d['hoc']) & (giu | set(V.t)), f'{n}: RÒ RỈ, đã học chủ đề đang chấm'; assert set(d['hoc']) <= td
        for sp, S in (('held', T), ('dev', V)):
            o = d['out'][sp]; ix = [i for g in o['idx'] for i in g]; can = {e['idx'] for i, e in enumerate(S.ex) if sp == 'dev' or S.fold[i] == k}
            assert len(ix) == len(set(ix)) and set(ix) == can, f'{n}: thiếu hoặc thừa bài ở {sp}'; assert len(o['diem']) == d['epochs'] and np.isfinite(np.array(o['diem'], float)).all()
            assert all(y is None or len(g) > 1 or S.y[S.pos[g[0]]] == y for g, y in zip(o['idx'], o['y'])), f'{n}: nhãn trong file khác nhãn thật'
    return D


def gom(ds, D, a, ep, T, V, rx=None, luot=(0, 1, 2)):
    """Điểm ỦNG HỘ CHỦ ĐỀ của nhánh a: trừ TB chủ đề, chia độ lệch chuẩn từng mạng (không dùng nhãn), TB các mạng, lật theo tên chủ đề. -> (train ngoài mẫu, dev)"""
    R = []
    for sp, S in (('held', T), ('dev', V)):
        o = np.zeros(S.n); c = np.zeros(S.n)
        for (b, k, v), d in D.items():
            if b == a and v in luot:
                i = np.array([S.pos[x] for g in d['out'][sp]['idx'] for x in g]); q = np.array([y for g, y in zip(d['out'][sp]['idx'], d['out'][sp]['diem'][ep]) for _ in g], float); o[i] += chuan(L.center(q, S.t[i])); c[i] += 1
        assert (c == c[0]).all() and c[0] > 0; R.append(chuan(o * (lat(S, rx or PHU_DINH[ds]) if a == 'cung_chieu' else 1.)))
    return R


# ------------------------------------------------ phe, hướng, ghép ------------------------------------------------
def phe_goc(S, r):
    """Điểm xuất phát: đi từ gốc, khác người nhân (1 - 2 P(khác phe)), rồi kéo về TB theo người 3 lần"""
    par, same = links(S); s = np.where(same, 1., 1 - 2 * r); c = np.ones(S.n)
    for i in np.argsort([len(e['sents']) for e in S.ex], kind='stable'):
        if par[i] >= 0: c[i] = s[i] * c[par[i]]
    for _ in range(3):
        u = np.bincount(S.U, np.sign(c) * np.sqrt(np.abs(c)), minlength=S.nu) / np.maximum(np.bincount(S.U, minlength=S.nu), 1); c = .5 * c + .5 * u[S.U]
    return c


def chia_phe(S, r, nh=16):
    """-> (phe ±1 của từng bài, nhóm liên thông của từng bài). Leo đồi 16 điểm xuất phát, lấy nghiệm có tổng trọng số cạnh lớn nhất ở từng chủ đề."""
    G = L.graph(S, r, np.ones(S.n, bool)); n, e = S.nu, len(G['w']); a, b, w = G['src'][:e], G['dst'][:e], G['w']; M = coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    g = np.random.default_rng(0); x = np.where(g.random((n, nh)) < .5, 1., -1.); x[:, 0] = np.sign(np.bincount(S.U, phe_goc(S, r), minlength=n) + 1e-9)
    for _ in range(60): f = M @ x; ch = (f * x < 0) & (g.random(x.shape) < .5); x = np.where(ch, -x, x)
    ut = np.zeros(n, int); ut[S.U] = S.ti; f = M @ x; tot = np.stack([np.bincount(ut, f[:, j] * x[:, j], minlength=S.ti.max() + 1) for j in range(nh)], 1)
    return x[S.U, tot.argmax(1)[S.ti]], np.unique(connected_components(M, False)[1][S.U], return_inverse=True)[1]


W = lambda o: 1 - sm(o)[:, 2]; nghieng = lambda o: chuan(o[:, 0] - o[:, 1])
def huong(c, g, w, s): z = np.bincount(g, w * c * s) / np.sqrt(np.bincount(g, (w * c) ** 2) + 1e-6); return c * z[g]
def quyet(o, d): return np.where(o.argmax(1) == 2, 2, np.where(d >= 0, 0, 1))


def ghep(T, V, st, sdv, cT, cV, hT, hV):
    """-> ([dự đoán train ngoài mẫu] × 3 seed, [dự đoán dev] × 3 seed)"""
    f = lambda o, cg, h: np.stack([nghieng(o), huong(*cg, W(o), nghieng(o)), huong(*cg, W(o), h)], 1); X, Z = [f(o, cT, hT) for o in st], [f(o, cV, hV) for o in sdv]; C = T.y < 2
    hoc = lambda m: LogisticRegression(C=1., fit_intercept=False).fit(np.concatenate([x[m & C] for x in X]), np.concatenate([T.y[m & C] == 0] * len(X))); M = [hoc(T.fold != k) for k in range(5)]; P = []
    for o, x in zip(st, X):
        d = np.zeros(T.n)
        for k in range(5): d[T.fold == k] = M[k].decision_function(x[T.fold == k])
        P.append(quyet(o, d))
    m = hoc(np.ones(T.n, bool)); return P, [quyet(o, m.decision_function(x)) for o, x in zip(sdv, Z)]


def cham_huong(S, v):
    h = L.M.topic_hits(v, S.ex); m = S.y < 2; a = [roc_auc_score(S.y[q] == 0, v[q]) for j in range(S.ti.max() + 1) for q in [m & (S.ti == j)] if len(set(S.y[q])) == 2]; return sum(h.values()), len(h), 100 * np.mean(a)


# ------------------------------------------------ chấm ------------------------------------------------
def cham(ds, fd, thu):
    T, V = L.Split(ds, 'train'), L.Split(ds, 'dev'); D = load(ds, fd, thu, T, V); X = L.Ladder(ds, L.load_dumps(os.path.join(HERE, '..', 'results/bt_dump_sua'), ds, False), False)
    assert [e['idx'] for e in X.T.ex] == [e['idx'] for e in T.ex] and [e['idx'] for e in X.V.ex] == [e['idx'] for e in V.ex]; rT = sig((X.oof['N2D', 'R'][1] + X.oof['N3D', 'R'][1]) / 2); rV = sig(np.mean([a[1] for b in ('N2D', 'N3D') for a in X.dev[b, 'R']], 0))
    st, sdv = ngoai_mau(ds, T), [E[b] for b, E in vong1(ds, V)['mem']]; cT, cV = chia_phe(T, rT), chia_phe(V, rV); ne = D[ARMS[0], 0, 0]['epochs']
    print(f'\n##### {L.NAME[ds]}: số chủ đề ĐÚNG HƯỚNG với phe thật'); H = {}
    for a in ARMS:
        for ep in range(ne):
            h = gom(ds, D, a, ep, T, V); x, y = cham_huong(T, h[0]), cham_huong(V, h[1]); H[a] = h, x[0] + y[0], x[1] + y[1]
            le = [sum(cham_huong(S, q)[0] for S, q in zip((T, V), gom(ds, D, a, ep, T, V, luot=(v,)))) for v in range(3)] if ep == ne - 1 else ''
            print(f'  {a:11s} epoch {ep + 1}   train {x[0]}/{x[1]} (AUC {x[2]:.1f})   dev {y[0]}/{y[1]} (AUC {y[2]:.1f})   gộp {x[0] + y[0]}/{x[1] + y[1]}' + (f'   <- dùng để kết luận. Từng seed riêng: {le}' if le else ''))
    h = gom(ds, D, 'cung_chieu', ne - 1, T, V, RONG[ds]); hs = [np.mean([nghieng(o) for o in q], 0) for q in (st, sdv)]; print(f'  (báo kèm) danh sách chữ phủ định rộng hơn: gộp {cham_huong(T, h[0])[0] + cham_huong(V, h[1])[0]}    học trò hiện tại: gộp {cham_huong(T, hs[0])[0] + cham_huong(V, hs[1])[0]}')
    y2, t2 = np.r_[T.y, V.y], np.r_[T.t, V.t]; BT, BV, B2 = Boot(T.y, T.t), Boot(V.y, V.t), Boot(y2, t2); tb = lambda B, P: np.mean([B.f1(p) for p in P], 0); g0 = [o.argmax(1) for o in st], [o.argmax(1) for o in sdv]
    ba = lambda P, Q: (tb(BT, P), tb(BV, Q), tb(B2, [np.r_[p, q] for p, q in zip(P, Q)])); r0 = ba(*g0); kq = {}
    print(f'  Macro-F1, 3 seed của học trò; hiệu so với học trò, CI 95% theo chủ đề\n  {"học trò":26s} ' + ' | '.join(f'{m} {x[0]:.2f}' for m, x in zip(('train', 'dev', 'gộp'), r0)))
    for a in ARMS: r = ba(*ghep(T, V, st, sdv, cT, cV, *H[a][0])); kq[a] = [x - y for x, y in zip(r, r0)]; print(f'  {"+ phe + hướng " + a:26s} ' + ' | '.join(f'{m} {x[0]:.2f} {fmt(d)[0]}' for m, x, d in zip(('train', 'dev', 'gộp'), r, kq[a])))
    d = kq['cung_chieu']; return dict(a=H['cung_chieu'][1], b=H['nhu_cu'][1], n=H['nhu_cu'][2], gop=d[2][0], gop_duoi=np.percentile(d[2][1:], 2.5), dev=d[1][0])


def ket_luan(zs, st=None):
    c1 = zs['a'] >= CONG and zs['a'] > zs['b']; c2 = zs['gop'] > 0 and zs['gop_duoi'] > 0 and zs['dev'] >= 1; c3 = None if st is None else st['gop'] >= 0
    if not c1: return c1, c2, c3, 'TRƯỢT C1 -> dừng hướng này, không chạy Stanceosaurus'
    if not c2: return c1, c2, c3, 'ĐẠT C1, TRƯỢT C2 -> PLM đọc được khen/chê nhưng ghép vào học trò chưa tăng chắc chắn'
    if c3 is None: return c1, c2, c3, 'ĐẠT C1 và C2 -> chạy notebook Stanceosaurus để chấm C3'
    return c1, c2, c3, 'ĐẠT CẢ BA -> đáng gộp vào một mạng học trò' if c3 else 'ĐẠT C1 và C2, TRƯỢT C3'


if __name__ == '__main__':
    fd = next((x[7:] for x in A if x.startswith('--dump=')), os.path.join(HERE, '..')); thu = '--thu' in A; co = [d for d in DS if os.path.exists(f'{fd}/g7_{d}_huong.zip')]
    if 'zscsd' not in co: raise SystemExit('Chưa có g7_zscsd_huong.zip')
    R = {d: cham(d, fd, thu) for d in co}; z = R['zscsd']; assert z['n'] == 134; c1, c2, c3, m = ket_luan(z, R.get('stance')); o = lambda c: 'chưa chấm' if c is None else 'ĐẠT' if c else 'TRƯỢT'
    print(f"\nC1 (ZS-CSD, đúng hướng >= {CONG}/134 và hơn nhãn như cũ): {z['a']} so với {z['b']}  {o(c1)}\nC2 (ZS-CSD, gộp tăng với CI > 0, dev >= +1): gộp {z['gop']:+.2f}, cận dưới {z['gop_duoi']:+.2f}, dev {z['dev']:+.2f}  {o(c2)}")
    print('C3 (Stanceosaurus, gộp không giảm): ' + (f"{R['stance']['gop']:+.2f}  " if 'stance' in R else '') + o(c3) + f'\nKẾT LUẬN: {m}')
