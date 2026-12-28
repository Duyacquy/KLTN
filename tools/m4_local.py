# -*- coding: utf-8 -*-
"""PHÂN TÍCH M4 — cổng G0, H1, H2, HM3, C1, C2 (docs/M4_THIET_KE.txt mục 6-7). Chạy từ gốc repo, CPU, dưới 1 phút.
  python -X utf8 tools/m4_local.py              cổng G0 + H1 + H2 + pipeline trên DEV. KHÔNG đọc file nào của test.
  python -X utf8 tools/m4_local.py --hm3        giải mã mềm với bằng chứng của chính LRKF, trên TEST (không dính M4, không cần m4_dump).
  python -X utf8 tools/m4_local.py --mo-test    C1 + C2 trên TEST. Tự tính lại G0; ZS trượt thì từ chối mở.
  --thu        chạy thử đường mở test nhưng lấy DEV đóng vai test (kiểm code, không phải kết quả).
  --dump=...   thư mục chứa m4_dump_*.json, m4_test_*.json (mặc định results/m4_dump).
Cần: results/m4_dump/, results/scd_dump/*_p3.json, results/m2_dump/.

NHỮNG ĐIỂM THIẾT KẾ CHƯA GHI RÕ — CHỐT 2026-12-27, TRƯỚC KHI M4 CHẠY LẦN ĐẦU:
  (1) H1 chọn MỘT biến thể cho cả 2 dataset: tổng số chủ đề đúng hướng ZS + Stance (train ngoài mẫu + dev). 'phe' phải nhiều hơn hẳn;
      bằng nhau -> 'bai'. In kèm McNemar để biết khác biệt có chắc không (không phải điều kiện).
  (2) G0 Stance: cách phát biểu bốc ngẫu nhiên cho 123 chủ đề chấm được (thiết kế ghi 124). Giữ ngưỡng 108 (87.1% của 123 cũng làm tròn lên 108).
  (3) C1 ZS: ngưỡng là số chủ đề nhỏ nhất có p < 0.05 (nhị thức một phía); đúng 29 nếu test có 45 chủ đề chấm được.
      "LRKF TB seed" = TB bằng chứng pF − pA của các seed, đúng như mốc B2.
  (4) Bằng chứng chia độ lệch chuẩn trên MỌI bài dev (không dùng nhãn), cho cả hệ 'LRKF' lẫn 'LRKF + M4'; test dùng độ lệch chuẩn của dev.
      Với hệ chỉ có LRKF, phép chia này chỉ đổi thang của a.
  (5) a, c, k: 1 bộ cho mỗi (dataset, hệ), chọn theo TB Macro-F1 dev qua các seed LRKF; hoà thì lấy bộ đứng trước trong lưới.
"""
import collections
import glob
import json
import os
import sys
import numpy as np
from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(HERE, 'nbgen'), os.path.join(HERE, 'm4_pretest')]
import m4_data as M                      # noqa: E402
from lib import polarity                 # noqa: E402
from m1_hc_test import Boot, fmt         # noqa: E402

ARG = sys.argv[1:]
THU, HM3, OPEN = '--thu' in ARG, '--hm3' in ARG, '--mo-test' in ARG
DUMP = next((a[7:] for a in ARG if a.startswith('--dump=')), os.path.join(ROOT, 'results', 'm4_dump'))
assert all(a in ('--thu', '--hm3', '--mo-test') or a.startswith('--dump=') for a in ARG), f'tham số lạ: {ARG}'
DS = ('zscsd', 'stance'); NAME = dict(zscsd='ZS-CSD', stance='Stanceosaurus')
LRKF = dict(zscsd=('zh_LRKFv1', (1234, 2025)), stance=('en_LRKFunified', (42, 1234, 2025)))
GATE = dict(zscsd=88, stance=108); N_GATE = dict(zscsd=134, stance=123)
GRID = [(a, c, k) for a in (.1, .25, .5, 1.) for c in (0, .5, 1.) for k in (.5, 1, 100)]
J = lambda f: json.load(open(f, encoding='utf-8'))


# ------------------------------------------------ nạp dữ liệu ------------------------------------------------
class Data:
    """Bài + LRKF + đồ thị người dùng (cạnh M2) của 1 dataset. Phần test chỉ được nạp khi gọi split('test')."""
    def __init__(self, ds):
        self.ds, self.sp = ds, {}
        self.train = M.pick_phrasing(M.load_split(ds, 'train'))

    def split(self, sp):
        if sp in self.sp:
            return self.sp[sp]
        if sp == 'test' and THU:
            self.sp['test'] = self.split('dev'); return self.sp['test']
        ds = self.ds; ex = M.load_split(ds, sp); base, seeds = LRKF[ds]; P = {}
        for s in seeds:
            d = J(f'{ROOT}/results/scd_dump/scd_dump_{base}_seed{s}_p3.json'); assert d['patience'] == 3 and d['seed'] == s
            N = d[sp]; assert len(N) == len(ex) and all(v['label'] == e['y'] and v['target'] == e['target'] for v, e in zip(N, ex)), 'lệch thứ tự mẫu'
            P[s] = np.array([v['P'] for v in N], float)
        uid = {}; U = np.array([uid.setdefault((v['target'], v['user']), len(uid)) for v in N])
        m = J(f'{ROOT}/results/m2_dump/m2_dump_{ds}.json')
        pm = np.mean([m['prob'][f"{m['best_variant']}|{s}"][sp] for s in m['seeds']], 0); E = collections.Counter()
        for r, p in zip(m['meta'][sp], pm):
            v = N[r['idx']]; a = int(U[r['idx']]); b = uid.setdefault((v['target'], v['parent_user']), len(uid)); q = min(max(p, .02), .98)
            if a != b:
                E[(min(a, b), max(a, b))] += .5 * np.log((1 - q) / q)
        e, n = np.array(list(E)), len(E)
        g = dict(U=U, nu=len(uid), w=np.array(list(E.values())), e=e, src=np.r_[e[:, 0], e[:, 1]], dst=np.r_[e[:, 1], e[:, 0]], rev=np.r_[np.arange(n) + n, np.arange(n)])
        self.sp[sp] = dict(ex=ex, P=P, y=np.array([x['y'] for x in ex]), tg=np.array([x['target'] for x in ex]), g=g)
        return self.sp[sp]

    def m4(self, variant, sp):
        """Điểm M4: 'train' = ngoài mẫu; dev/test = TB 5 mô hình. None nếu chưa có dump."""
        real = 'dev' if sp == 'test' and THU else sp
        f = os.path.join(DUMP, f"m4_{'test' if real == 'test' else 'dump'}_{self.ds}_{variant}.json")
        if not os.path.exists(f):
            return None
        d = J(f); assert d['dataset'] == self.ds and d['variant'] == variant and not d['smoke'], f
        ex = self.train if real == 'train' else self.split(real)['ex']; r = d[real]
        assert r['idx'] == [x['idx'] for x in ex] and ('y' not in r or r['y'] == [x['y'] for x in ex]), f'{f}: khác thứ tự mẫu'
        if real == 'train':
            assert d['folds'] == M.make_folds(self.train), f'{f}: khác cách chia chéo'
            return np.array(r['g'])
        assert len(r['g']) == M.N_FOLDS
        return np.mean(r['g'], 0)

    def base(self, key, sp):
        f = os.path.join(ROOT, 'results', 'm4_dump', f'm4_base_{self.ds}.json')
        if not os.path.exists(f):
            return None
        ex = self.train if sp == 'train' else self.split(sp)['ex']; r = J(f)[sp]; g = dict(zip(r['idx'], r[key]))
        return np.array([g.get(x['idx'], 0.) for x in ex])      # bài trung lập không được chấm, không ảnh hưởng thước đo (a)


# ------------------------------------------------ giải mã mềm ------------------------------------------------
def bp(h, c, G, it=40):
    if c == 0:
        return h
    m0 = len(G['w']); t = np.tanh(np.clip(c * np.r_[G['w'], G['w']], -3, 3)); m = np.zeros(2 * m0)
    for _ in range(it):
        H = h + np.bincount(G['dst'], m, minlength=G['nu'])
        m = .5 * m + .5 * np.arctanh(np.clip(t * np.tanh(H[G['src']] - m[G['rev']]), -.9999, .9999))
    return h + np.bincount(G['dst'], m, minlength=G['nu'])


def lrkf_ev(P):
    return np.clip(np.log(np.clip(P[:, 0], 1e-4, 1) / np.clip(P[:, 1], 1e-4, 1)), -4, 4)


def decode(P, ev, G, par):
    a, c, k = par; H = bp(np.bincount(G['U'], a * (1 - P[:, 2]) * ev, minlength=G['nu']), c, G)[G['U']]
    return np.where(P.argmax(1) == 2, 2, np.where(a * ev + k * H >= 0, 0, 1))


def macro(pred, y):
    K = np.zeros((3, 3)); np.add.at(K, (y, pred), 1); tp = np.diag(K)
    return 100 * (2 * tp / np.maximum(K.sum(0) + K.sum(1), 1)).mean()


def right(pred, y):
    m = (y < 2) & (pred < 2); return 100 * (pred[m] == y[m]).mean()


def evidence(D, sp, s, g_dev, g_sp):
    """z(LRKF) [+ z(M4)], độ lệch chuẩn đo trên dev."""
    ev = lrkf_ev(D.split(sp)['P'][s]) / lrkf_ev(D.split('dev')['P'][s]).std()
    return ev if g_dev is None else ev + g_sp / g_dev.std()


def fit_params(D, g_dev):
    """-> (bộ a,c,k chọn trên cả dev ; dự đoán dev chọn chéo 5 phần theo chủ đề, từng seed)."""
    X = D.split('dev'); seeds = list(X['P']); y = X['y']
    pred = {p: [decode(X['P'][s], evidence(D, 'dev', s, g_dev, g_dev), X['g'], p) for s in seeds] for p in GRID}
    best = max(GRID, key=lambda p: np.mean([macro(q, y) for q in pred[p]]))
    ts = np.unique(X['tg']); f = {t: i % 5 for i, t in enumerate(np.random.default_rng(0).permutation(ts))}; fo = np.array([f[t] for t in X['tg']])
    cv = [np.zeros(len(y), int) for _ in seeds]
    for k in range(5):
        a = fo != k; b = max(GRID, key=lambda p: np.mean([macro(q[a], y[a]) for q in pred[p]]))
        for i in range(len(seeds)):
            cv[i][~a] = pred[b][i][~a]
    return best, cv


def report(title, systems, X):
    """systems: {tên: [dự đoán từng seed]}; dòng đầu là LRKF. In Macro-F1, % đúng hướng, Δ so với LRKF. -> {tên: bootstrap TB seed}"""
    boot = Boot(X['y'], X['tg']); B = {k: np.mean([boot.f1(p) for p in v], 0) for k, v in systems.items()}; ref = next(iter(B))
    print(f'  {title}')
    for k, v in systems.items():
        print(f"    {k:<26} Macro-F1 {B[k][0]:.2f} | đúng hướng {np.mean([right(p, X['y']) for p in v]):.1f}%" + ('' if k == ref else f' | Δ so với LRKF {fmt(B[k] - B[ref])[0]}'))
    return B


# ------------------------------------------------ thước đo hướng ------------------------------------------------
def rate(h):
    if not h:
        return '—'
    k, n = sum(h.values()), len(h); c = binomtest(k, n).proportion_ci(.95, 'wilson')
    return f'{k}/{n} = {100 * k / n:.1f}% [{100 * c.low:.0f}, {100 * c.high:.0f}]'


def op_hits(ex):
    r = collections.defaultdict(list)
    for e in ex:
        if e['depth'] == 0 and e['y'] < 2:
            r[e['target']].append(e['y'] == 0)
    return {t: v[0] for t, v in r.items() if len(v) == 1}


def curve(parts, sizes=(1, 3, 5, 10, 20), rep=20):
    rng = np.random.default_rng(0); out = []
    for m in sizes:
        r = [g[rng.permutation(a)[:m]].mean() > g[rng.permutation(b)[:m]].mean() for g, ex in parts for a, b in M.camps(ex).values() for _ in range(rep)]
        out.append(f'{m}: {100 * np.mean(r):.1f}%')
    return ' | '.join(out)


def partition(X):
    """Phe M2 (chia phổ + tinh chỉnh từng người, như 1_dump_signal.py) -> dấu phe và mã cụm của từng bài."""
    G = X['g']; adj = collections.defaultdict(dict)
    for (a, b), w in zip(G['e'], G['w']):
        adj[a][b] = adj[b][a] = w
    s, comp, c = np.zeros(G['nu'], int), np.full(G['nu'], -1), 0
    for u0 in range(G['nu']):
        if comp[u0] >= 0 or not adj[u0]:
            continue
        C, st = [], [u0]; comp[u0] = c
        while st:
            u = st.pop(); C.append(u)
            for v in adj[u]:
                if comp[v] < 0:
                    comp[v] = c; st.append(v)
        ix = {u: i for i, u in enumerate(C)}; W = np.zeros((len(C),) * 2)
        for u in C:
            for v, w in adj[u].items():
                W[ix[u], ix[v]] = w
        x = np.where(np.linalg.eigh(W)[1][:, -1] >= 0, 1, -1)
        for _ in range(50):
            ch = False
            for i in range(len(C)):
                h = W[i] @ x
                if h and np.sign(h) != x[i]:
                    x[i] = np.sign(h); ch = True
            if not ch:
                break
        s[C] = x; c += 1
    return s[G['U']], comp[G['U']]


def camp_hits(ev, X):
    """Thước đo (b): % CỤM định hướng đúng với phe M2, trọng số 1 − pN. Chỉ cụm có ≥ 3 bài F/A và phe M2 lệch hẳn về một hướng."""
    s, c = partition(X); y = X['y']; d = np.where(y == 0, 1, np.where(y == 1, -1, 0)); w = 1 - np.mean(list(X['P'].values()), 0)[:, 2]; h = {}
    for k in np.unique(c[c >= 0]):
        m = np.where((c == k) & (s != 0))[0]; o = np.sign((d[m] * s[m]).sum()); a, b = m[s[m] > 0], m[s[m] < 0]
        if (d[m] != 0).sum() < 3 or o == 0:
            continue
        df = (np.average(ev[a], weights=w[a] + 1e-9) if len(a) else 0) - (np.average(ev[b], weights=w[b] + 1e-9) if len(b) else 0)
        h[int(k)] = bool(np.sign(df) == o)
    return h


# ------------------------------------------------ các bước ------------------------------------------------
def phase_gate(D):
    """Chỉ train ngoài mẫu + dev. -> (biến thể được chọn hoặc None, {dataset: qua G0?})"""
    H, ready = {}, True
    for ds in DS:
        d = D[ds]; dev = d.split('dev')['ex']; X = d.split('dev'); print(f'\n### {NAME[ds]} — % CHỦ ĐỀ đúng hướng, phe THẬT (thước đo a)')
        print(f"  {'':<34}{'train ngoài mẫu':<27}{'dev':<27}gộp" + ('  | gộp: dạng thuận / phủ định' if ds == 'zscsd' else ''))
        rows = [('B1 tác giả bài gốc = ủng hộ', op_hits(d.train), op_hits(dev)), ('B2 LRKF, TB các seed', {}, M.topic_hits(np.mean([p[:, 0] - p[:, 1] for p in X['P'].values()], 0), dev))]
        for key, nm in (('dien_khuyet', 'B3 điền khuyết zero-shot'), ('dong_cung', 'B4 PLM đông cứng + tuyến tính')):
            if d.base(key, 'dev') is not None:
                rows.append((nm, M.topic_hits(d.base(key, 'train'), d.train), M.topic_hits(d.base(key, 'dev'), dev)))
        for v in ('bai', 'phe'):
            gt, gd = d.m4(v, 'train'), d.m4(v, 'dev')
            if gt is None:
                ready = False; continue
            a, b = M.topic_hits(gt, d.train), M.topic_hits(gd, dev); H[(ds, v)] = {**a, **b}; rows.append((f"M4 '{v}'", a, b))
        for nm, a, b in rows:
            u = {**a, **b}; pol = ''; H.setdefault((ds, nm[:2]), u)
            if ds == 'zscsd' and a:
                pol = '  | ' + ' / '.join(f'{sum(q)}/{len(q)}' for q in ([x for t, x in u.items() if polarity(t, ds) == s] for s in (1, -1)))
            print(f'  {nm:<34}{rate(a):<27}{rate(b):<27}{rate(u) if a else "—"}{pol}')
    if not ready:
        print(f'\nCHƯA ĐỦ m4_dump_<dataset>_<bai|phe>.json trong {DUMP} -> chưa xét H1, G0. (Chạy 2 notebook ở notebooks/12_m4/ trước.)')
        return None, {}
    for ds in DS:
        assert len(H[(ds, 'phe')]) == N_GATE[ds], (ds, len(H[(ds, 'phe')]))
    tot = {v: sum(sum(H[(ds, v)].values()) for ds in DS) for v in ('bai', 'phe')}
    b01 = sum(H[(ds, 'phe')][t] and not H[(ds, 'bai')][t] for ds in DS for t in H[(ds, 'phe')]); b10 = sum(H[(ds, 'bai')][t] and not H[(ds, 'phe')][t] for ds in DS for t in H[(ds, 'phe')])
    use = 'phe' if tot['phe'] > tot['bai'] else 'bai'; p = binomtest(b01, b01 + b10).pvalue if b01 + b10 else 1.
    print(f"\nH1 (đọc cả phe giúp): 'phe' {tot['phe']} vs 'bai' {tot['bai']} chủ đề đúng (2 dataset gộp); chỉ 'phe' đúng {b01}, chỉ 'bai' đúng {b10}, McNemar p = {p:.3f}"
          f" -> {'ĐẠT' if use == 'phe' else 'KHÔNG ĐẠT'}; dùng '{use}' cho mọi bước sau.")
    print('H2 (đúng hướng theo số bài mỗi phe, 20 lần bốc):')
    for ds in DS:
        print(f"  {NAME[ds]:<14}{curve([(D[ds].m4(use, 'train'), D[ds].train), (D[ds].m4(use, 'dev'), D[ds].split('dev')['ex'])])}")
    ok = {}
    print(f"CỔNG G0 (biến thể '{use}'):")
    for ds in DS:
        k = sum(H[(ds, use)].values()); ok[ds] = k >= GATE[ds]; print(f"  {NAME[ds]:<14}{k}/{N_GATE[ds]}, cần ≥ {GATE[ds]} -> {'QUA' if ok[ds] else 'TRƯỢT'}")
    print(f"So từng chủ đề với mốc không cần huấn luyện hướng (McNemar, để biết huấn luyện có thêm gì; không phải tiêu chí):")
    for ds in DS:
        for b in ('B3', 'B4'):
            if (ds, b) in H:
                x, z = H[(ds, use)], H[(ds, b)]; n1, n0 = sum(x[t] and not z[t] for t in x), sum(z[t] and not x[t] for t in x)
                print(f"  {NAME[ds]:<14}M4 {sum(x.values())} vs {b} {sum(z.values())}: chỉ M4 đúng {n1}, chỉ {b} đúng {n0}, p = {binomtest(n1, n1 + n0).pvalue if n1 + n0 else 1.:.3f}")
    print('\nTRÊN DEV (để hiểu, không phải tiêu chí):')
    for ds in DS:
        d = D[ds]; X = d.split('dev'); g = d.m4(use, 'dev'); el = np.mean([evidence(d, 'dev', s, None, None) for s in X['P']], 0); print(f'  {NAME[ds]}: % CỤM đúng hướng, phe M2 (thước đo b)')
        for nm, e in (('LRKF', el), ('M4', g), ('LRKF + M4', el + g / g.std())):
            print(f'    {nm:<26} {rate(camp_hits(e, X))}')
        report('giải mã mềm, a/c/k chọn chéo 5 phần:', {'LRKF': [p.argmax(1) for p in X['P'].values()], 'mềm, LRKF': fit_params(d, None)[1], 'mềm, LRKF + M4': fit_params(d, g)[1]}, X)
    if not ok['zscsd']:
        print('\nKẾT LUẬN: ZS TRƯỢT G0 -> DỪNG M4 ở dữ liệu hiện có, KHÔNG mở test (thiết kế mục 7). Vòng 2 (mục 9) cần quyết định riêng.')
    else:
        print('\nKẾT LUẬN: ZS QUA G0' + ('' if ok['stance'] else ' (Stance trượt: vẫn mở test, C2 quyết định có giữ không)') + ' -> được mở test 1 lần: python -X utf8 tools/m4_local.py --mo-test')
    return use, ok


def test_systems(d, g_dev=None, g_test=None):
    """Tham số chọn trên cả dev -> dự đoán test từng seed LRKF."""
    par = fit_params(d, g_dev)[0]; X = d.split('test')
    return par, [decode(X['P'][s], evidence(d, 'test', s, g_dev, g_test), X['g'], par) for s in X['P']]


def phase_hm3(D):
    print('\n### HM3 — giải mã mềm, bằng chứng = LRKF (không có M4), TEST' + (' [THỬ: dev đóng vai test]' if THU else ''))
    for ds in ('stance', 'zscsd'):
        d = D[ds]; X = d.split('test'); par, pred = test_systems(d); B = report(f'{NAME[ds]}, (a, c, k) = {par} chọn trên dev, TB {len(pred)} seed LRKF', {'LRKF': [p.argmax(1) for p in X['P'].values()], 'mềm, LRKF': pred}, X)
        lo = fmt(B['mềm, LRKF'] - B['LRKF'])[1]
        print(f"    -> HM3 {'ĐẠT' if lo > 0 else 'TRƯỢT'} (cần cận dưới CI > 0)" if ds == 'stance' else '    -> ZS báo kèm, không phải tiêu chí')


def phase_test(D, use):
    print(f"\n### MỞ TEST — biến thể '{use}'" + (' [THỬ: dev đóng vai test]' if THU else '')); c1, c2 = {}, {}
    for ds in DS:
        d = D[ds]; X = d.split('test'); gd, gt = d.m4(use, 'dev'), d.m4(use, 'test'); assert gt is not None, f'thiếu m4_test_{ds}_{use}.json'
        h, hl = M.topic_hits(gt, X['ex']), M.topic_hits(np.mean([p[:, 0] - p[:, 1] for p in X['P'].values()], 0), X['ex']); k, n, kl = sum(h.values()), len(h), sum(hl.values())
        print(f'\n  {NAME[ds]} — C1, thước đo (a): M4 {rate(h)} | LRKF TB seed {rate(hl)}')
        if ds == 'zscsd':
            need = next(q for q in range(n + 1) if binomtest(q, n, .5, alternative='greater').pvalue < .05); c1[ds] = k >= need and k > kl
            print(f"    cần ≥ {need}/{n} VÀ > LRKF -> {'ĐẠT' if c1[ds] else 'TRƯỢT'} (p một phía = {binomtest(k, n, .5, alternative='greater').pvalue:.3f}; trượt không chứng minh M4 vô dụng, xem lực ở mục 7)")
        else:
            c1[ds] = k >= kl; print(f"    cần ≥ LRKF -> {'ĐẠT' if c1[ds] else 'TRƯỢT'}")
        p0, a0 = test_systems(d); p1, a1 = test_systems(d, gd, gt)
        B = report(f'C2, pipeline; (a, c, k): LRKF {p0}, LRKF + M4 {p1}', {'LRKF': [p.argmax(1) for p in X['P'].values()], 'mềm, LRKF': a0, 'mềm, LRKF + M4': a1}, X)
        dl = B['mềm, LRKF + M4'] - B['mềm, LRKF']; txt, lo = fmt(dl); c2[ds] = dl[0] >= 0 and lo > -1
        print(f"    C2: Δ so với 'mềm, LRKF' = {txt} -> {'GIỮ' if c2[ds] else 'KHÔNG GIỮ'}{' và được viết CẢI THIỆN' if lo > 0 else ''}")
    ok1, ok2 = all(c1.values()), all(c2.values())
    print('\nKẾT LUẬN (bảng quyết định mục 7): ' + ('GIỮ M4; bước tiếp: pipeline đầy đủ + ablation M2 / M3 mềm / M4.' if ok1 and ok2 else
          'C1 ZS trượt -> không kết luận về M4, M4 không vào phương pháp chính; báo kèm lực thống kê.' if not c1['zscsd'] else
          'C2 không giữ được ở cả 2 dataset -> M4 không vào phương pháp chính (một phương pháp chung); báo ở ablation.' if not ok2 else
          'C1 Stance trượt -> M4 không vào phương pháp chính; báo ở ablation.'))


if __name__ == '__main__':
    print(f'M4 — phân tích local. Dump: {os.path.relpath(DUMP, ROOT) if DUMP.startswith(ROOT) else DUMP}. Seed LRKF: ZS {LRKF["zscsd"][1]}, Stance {LRKF["stance"][1]} (patience 3).')
    D = {ds: Data(ds) for ds in DS}
    if HM3:
        phase_hm3(D)
    else:
        use, ok = phase_gate(D)
        if OPEN:
            if use is None or not (ok['zscsd'] or THU):
                sys.exit('\nTỪ CHỐI MỞ TEST: chưa có G0 hoặc ZS trượt G0.')
            phase_test(D, use)
