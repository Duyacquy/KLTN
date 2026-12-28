# -*- coding: utf-8 -*-
"""CHẤM BẬC THANG N0 - N5 theo tiêu chí chốt trước (docs/BAC_THANG_THIET_KE.txt mục 6). CPU, dưới 1 phút. KHÔNG đọc file bt_test_* nào.
  python -X utf8 tools/bt_local.py              cả 2 dataset; thiếu notebook nào thì chỉ chấm những bậc đủ file
  --dump=...   thư mục chứa bt_*.zip hoặc bt_*.json (mặc định results/bt_dump)
  --thu        nhận file chạy thử (SMOKE) — chỉ kiểm code, không phải kết quả
Cần: results/bt_dump/, results/gp_dump/cloze_{train,dev}_*.json (điền khuyết của PLM chưa huấn luyện, tools/gp_cloze.py).

NHỮNG ĐIỂM THIẾT KẾ CHƯA GHI RÕ — CHỐT 2026-12-27, TRƯỚC KHI CHẠY TRÊN GPU:
  (1) AUC trên tập ngoài mẫu tính TRONG từng phần rồi lấy TB theo số bài (mỗi phần một mô hình, thang điểm khác nhau).
      Bootstrap bốc chủ đề trong từng phần. Macro-F1 gộp mọi phần vì là nhãn, không phải điểm.
  (2) N0 quyết định bằng argmax của softmax 3 lớp, đúng như kiểu cũ. N1 - N5: trung lập nếu p < τ. τ (và a, c, k của N5): MỘT bộ cho mỗi
      (dataset, bậc), chọn theo TB Macro-F1 dev của 5 mô hình; hoà thì lấy bộ đứng trước trong lưới. Lưới y hệt tools/gp_dev.py.
      N0 cũng được chọn τ trên dev ở dòng "N0 + τ" để biết phần tăng có phải chỉ nhờ τ không (báo kèm, không phải tiêu chí).
  (3) Hướng ở N1 - N3 = dấu của điểm thô. Trừ TB chủ đề chỉ bắt đầu từ N4.
  (4) Dấu của cổng ρ ở N0, N1 chọn trên dev cho TỪNG mô hình (có lợi nhất cho N0, N1).
  (5) N4: độ lệch chuẩn của mỗi nguồn cũng lấy từ các phần ngoài mẫu khác, như trọng số. Sau khi trộn, chia độ lệch chuẩn của chính phần đang chấm
      (không dùng nhãn) để thang của a trong N5 như nhau.
  (6) B1, B2, B3 "rõ ở cả 2 bộ". Đối chứng dung lượng của B1: 5 cặp N0 (i, i+1), TB xác suất; so TB AUC trên dev.
  (7) B4: McNemar chính xác, HAI phía. Chủ đề chấm được: mỗi phe ít nhất 2 bài.
  (8) Số dev của N1 - N5 chọn chéo 5 phần theo chủ đề trên dev (như tools/gp_dev.py), để so được với 46.27 / 58.80.
"""
import collections
import contextlib
import glob
import io
import json
import os
import sys
import zipfile
import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE).replace('\\', '/')
sys.path[:0] = [HERE, os.path.join(HERE, 'nbgen')]
_argv = sys.argv; sys.argv = _argv[:1]
from m4_local import bp                                          # noqa: E402
from m1_hc_test import Boot, fmt                                 # noqa: E402
sys.argv = _argv
import m4_data as M                                              # noqa: E402
import bt_data as D                                              # noqa: E402

DS = ('zscsd', 'stance'); NAME = dict(zscsd='ZS-CSD', stance='Stanceosaurus'); K5 = range(M.N_FOLDS)
V0 = dict(zscsd=38.7, stance=54.3); EOR = dict(zscsd=46.27, stance=58.80)
NEED = {'N0': ['N0'], 'N1': ['N1E', 'N1D'], 'N2': ['N1E', 'N2D'], 'N3': ['N3E', 'N3D'], 'N4': ['N3E', 'N3D'], 'N5': ['N3E', 'N3D']}
TAU = [.3, .35, .4, .45, .5, .55, .6, .65, .7]
S0, S1 = [(1., 0, 0)], [(a, c, k) for a in (.1, .25, .5, 1.) for c in (.5, 1.) for k in (1, 100)]
J = lambda f: json.load(open(f, encoding='utf-8'))
sig = lambda v: 1 / (1 + np.exp(-np.clip(v, -30, 30)))


# ------------------------------------------------ nạp file ------------------------------------------------
def load_dumps(folder, ds, thu):
    """{(run, phần): dict}. Chỉ mở file bt_<ds>_*; tên bt_test_* bị bỏ qua ngay từ tên."""
    ok = lambda n: os.path.basename(n).startswith(f'bt_{ds}_') and n.endswith('.json'); out = {}

    def add(d, src):
        assert bool(d['smoke']) == thu, f'{src}: file chạy thử lẫn với file thật'
        assert d['patience'] == 3 and d['dataset'] == ds
        key = (d['run'], d['fold']); assert key not in out or out[key] == d, f'{src}: hai bản khác nhau của {key}'
        out[key] = d
    for f in sorted(glob.glob(f'{folder}/**/*.json', recursive=True)):
        if ok(f):
            add(J(f), f)
    for f in sorted(glob.glob(f'{folder}/**/*.zip', recursive=True)):
        with zipfile.ZipFile(f) as z:
            for n in z.namelist():
                if ok(n):
                    add(json.loads(z.read(n)), f + ':' + n)
    return out


class Split:
    """Một tập bài (train hoặc dev) với nhãn, người dùng, nhãn quan hệ, điểm điền khuyết."""
    def __init__(self, ds, sp, keep=None):
        ex = M.load_split(ds, sp); ex = D.add_names(M.pick_phrasing(ex) if sp == 'train' else ex, sp, ds)
        fold = M.make_folds(ex) if sp == 'train' else None; cz = J(f'{ROOT}/results/gp_dump/cloze_{sp}_{ds}.json'); z = np.array(cz['dien_khuyet'], float)
        zi = dict(zip(cz.get('idx', range(len(z))), z)); assert all(e['idx'] in zi for e in ex)
        if keep is not None:
            ex = [e for e in ex if e['idx'] in keep]
        self.ex, self.n = ex, len(ex); self.pos = {e['idx']: i for i, e in enumerate(ex)}
        self.y = np.array([e['y'] for e in ex]); self.t = np.array([e['target'] for e in ex]); self.cz = np.array([zi[e['idx']] for e in ex])
        self.fold = np.array([fold[e['target']] for e in ex]) if fold else None
        with contextlib.redirect_stdout(io.StringIO()):
            nodes = D.build_nodes(ex, sp)
        self.rel = np.full(self.n, -1)                     # 1 khác phe, 0 cùng phe, -1 không có nhãn; bài trùng nút chỉ tính 1 lần
        for nd in nodes.values():
            if nd['pair'] is not None:
                self.rel[self.pos[nd['idx'][0]]] = nd['pair']
        uid = {}; self.U = np.array([uid.setdefault((e['target'], e['names'][-1]), len(uid)) for e in ex])
        self.V = np.array([uid.setdefault((e['target'], e['names'][-2]), len(uid)) if len(e['sents']) > 1 else -1 for e in ex]); self.nu = len(uid)
        self.ti = np.unique(self.t, return_inverse=True)[1]


def center(v, t):
    k = np.unique(t, return_inverse=True)[1]; v = np.asarray(v, float); return v - (np.bincount(k, v) / np.bincount(k))[k]


# ------------------------------------------------ giải mã ------------------------------------------------
def graph(S, pr, on):
    """Cạnh có dấu giữa hai người khác nhau trả lời nhau; pr = P(khác phe). on = các bài thuộc phần đang chấm."""
    E = collections.Counter()
    for i in np.flatnonzero(on & (S.V >= 0)):
        a, b = int(S.U[i]), int(S.V[i])
        if a != b:
            q = min(max(pr[i], .02), .98); E[(min(a, b), max(a, b))] += .5 * np.log((1 - q) / q)
    e = np.array(list(E), int).reshape(-1, 2); n = len(e)
    return dict(nu=S.nu, w=np.array(list(E.values()), float), src=np.r_[e[:, 0], e[:, 1]], dst=np.r_[e[:, 1], e[:, 0]], rev=np.r_[np.arange(n) + n, np.arange(n)])


def decode(p, ev, U, G, par):
    a, c, k, t = par; H = bp(np.bincount(U, a * p * ev, minlength=G['nu']), c, G)[U] if k else 0
    return np.where(p < t, 2, np.where(a * ev + k * H >= 0, 0, 1))


def macro(p, y):
    K = np.zeros((3, 3)); np.add.at(K, (y, p), 1); return 100 * (2 * np.diag(K) / np.maximum(K.sum(0) + K.sum(1), 1)).mean()


def choose(dev, y, U, grid):
    """dev = [(p, ev, G)] của từng mô hình -> (bộ tham số tốt nhất, {bộ: [dự đoán từng mô hình]})"""
    P = {(a, c, k, t): [] for a, c, k in grid for t in TAU}
    for a, c, k in grid:
        for p, ev, G in dev:
            H = bp(np.bincount(U, a * p * ev, minlength=G['nu']), c, G)[U] if k else 0; s = np.where(a * ev + k * H >= 0, 0, 1)
            for t in TAU:
                P[(a, c, k, t)].append(np.where(p < t, 2, s))
    return max(P, key=lambda h: np.mean([macro(v, y) for v in P[h]])), P


def cross_dev(P, y, t):
    """Dự đoán dev chọn chéo 5 phần theo chủ đề, y hệt gp_dev.run."""
    ts = np.unique(t); f = {q: i % 5 for i, q in enumerate(np.random.default_rng(0).permutation(ts))}; fo = np.array([f[q] for q in t]); n = len(next(iter(P.values())))
    out = [np.zeros(len(y), int) for _ in range(n)]
    for q in range(5):
        A = fo != q; b = max(P, key=lambda h: np.mean([macro(v[A], y[A]) for v in P[h]]))
        for i in range(n):
            out[i][~A] = P[b][i][~A]
    return out


# ------------------------------------------------ thước đo ------------------------------------------------
class FoldAUC:
    """AUC trong từng phần rồi TB theo số bài; bootstrap bốc chủ đề trong từng phần. Hai hệ dùng CÙNG các lần bốc -> trừ được cho nhau."""
    def __init__(self, y, t, fold):
        self.ix = [np.flatnonzero(fold == k) for k in np.unique(fold)]; self.ix = [i for i in self.ix if 0 < y[i].mean() < 1]
        self.B = [Boot(np.where(y[i] == 1, 0, 2), t[i], seed=k) for k, i in enumerate(self.ix)]; self.w = np.array([len(i) for i in self.ix], float)

    def __call__(self, s):
        if not self.B:                                     # không phần nào có đủ hai loại nhãn (chỉ gặp khi chạy thử)
            return np.full(2001, np.nan)
        with np.errstate(all='ignore'):
            A = np.stack([b.auc(s[i]) for b, i in zip(self.B, self.ix)])
        w = self.w[:, None] * np.isfinite(A); return (np.nan_to_num(A) * w).sum(0) / w.sum(0)


def plain_auc(y, s):
    return 100 * roc_auc_score(y, s) if 0 < np.mean(y) < 1 else 50.


def contradiction(pred, S):
    """Trong các cặp bài của CÙNG một người ở cùng chủ đề, cả hai được đoán có lập trường: % đoán ngược nhau."""
    n = np.zeros((S.nu, 2)); m = pred < 2; np.add.at(n, (S.U[m], pred[m]), 1); s = n.sum(1); tot = (s * (s - 1) / 2).sum()
    return 100 * (n[:, 0] * n[:, 1]).sum() / tot if tot else float('nan')


def right(pred, S):
    m = (S.y < 2) & (pred < 2); return 100 * (pred == S.y)[m].mean() if m.any() else float('nan')


# ------------------------------------------------ một dataset ------------------------------------------------
class Ladder:
    def __init__(self, ds, d, thu):
        self.ds, self.d = ds, d; runs = {r for r, _ in d}
        self.full = {r for r in runs if all((r, k) in d for k in K5)}; self.part = sorted(runs - self.full)
        self.R = [n for n, q in NEED.items() if set(q) <= self.full]
        if not self.R:
            return
        r0 = NEED[self.R[0]][0]; q0 = lambda r, k: next(iter(d[r, k]['q'].values()))
        kt, kd = ({i for k in K5 for i in q0(r0, k)['held']['idx']}, set(q0(r0, 0)['dev']['idx'])) if thu else (None, None)
        self.T, self.V = Split(ds, 'train', kt), Split(ds, 'dev', kd)
        self.oof, self.dev = {}, {}
        for r in self.full:
            for q in d[r, 0]['q']:
                O, Rl, seen = None, np.full(self.T.n, np.nan), np.zeros(self.T.n, int); dv = []
                for k in K5:
                    h = d[r, k]['q'][q]['held']; ix = np.array([self.T.pos[i] for i in h['idx']]); o = np.array(h['out'], float)
                    assert (self.T.fold[ix] == k).all(), f'{r} phần {k}: có bài không thuộc phần này -> lệch cách chia'
                    O = np.full((self.T.n, o.shape[1]), np.nan) if O is None else O; O[ix] = o; Rl[ix] = h['r']; seen[ix] += 1
                    v = d[r, k]['q'][q]['dev']; assert sorted(v['idx']) == sorted(self.V.pos); jx = np.argsort([self.V.pos[i] for i in v['idx']]); dv.append((np.array(v['out'], float)[jx], np.array(v['r'], float)[jx]))
                assert (seen == 1).all(), f'{r}: thiếu hoặc trùng bài ngoài mẫu'
                self.oof[r, q], self.dev[r, q] = (O, Rl), dv
        self.build()

    # ---- điểm từng bậc: (p có lập trường, hướng) trên ngoài mẫu và dev ----
    def build(self):
        T, V = self.T, self.V; self.pred, self.devp, self.par, self.g, self.dg = {}, {}, {}, {}, {}
        G0 = dict(nu=1); al = np.ones(V.n, bool)

        def soft(o):
            e = np.exp(o - o.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
        for n in self.R:
            if n == 'N0':
                O = self.oof['N0', '3L'][0]; self.pred[n] = O.argmax(1); self.devp[n] = [o.argmax(1) for o, _ in self.dev['N0', '3L']]; self.g[n] = O[:, 0] - O[:, 1]
                P = soft(O); self.p0 = 1 - P[:, 2]; dv = [(1 - soft(o)[:, 2], o[:, 0] - o[:, 1], G0) for o, _ in self.dev['N0', '3L']]; self.d0 = [a for a, _, _ in dv]
                b, Pd = choose(dv, V.y, V.U, S0); self.pred['N0 + τ'] = np.where(self.p0 < b[3], 2, np.where(self.g[n] >= 0, 0, 1)); self.devp['N0 + τ'] = cross_dev(Pd, V.y, V.t); self.par['N0 + τ'] = b
                continue
            e, q = NEED[n]; p = sig(self.oof[e, 'E'][0][:, 0]); dp = [sig(o[:, 0]) for o, _ in self.dev[e, 'E']]; g = self.oof[q, 'O'][0][:, 0]; dgv = [o[:, 0] for o, _ in self.dev[q, 'O']]
            if n in ('N4', 'N5'):
                g, dgv = self.mix(g, dgv)
            self.g[n], self.dg[n] = g, dgv; grid = S1 if n == 'N5' else S0
            if n == 'N5':
                pr = sig(self.oof[q, 'R'][1]); Gh = graph(T, pr, np.ones(T.n, bool)); Gd = [graph(V, sig(r), al) for _, r in self.dev[q, 'R']]       # chủ đề khác nhau không chung người -> một đồ thị là đủ
            else:
                Gh, Gd = G0, [G0] * 5
            b, Pd = choose(list(zip(dp, dgv, Gd)), V.y, V.U, grid); self.par[n] = b; self.pred[n] = decode(p, g, T.U, Gh, b); self.devp[n] = cross_dev(Pd, V.y, V.t)

    def mix(self, g, dgv):
        """o' = w1·(o − TB chủ đề)/sd1 + w2·(điền khuyết − TB chủ đề)/sd2. Phần k: w, sd học từ 4 phần kia; dev: từ cả 5 phần."""
        T, V = self.T, self.V; X = np.stack([center(g, T.t), center(T.cz, T.t)], 1); out = np.zeros(T.n); self.W = []

        def fit(m):
            sd = X[m].std(0); Z = X / sd; D_ = []
            for q in np.unique(T.t[m]):
                a, b = (np.flatnonzero((T.t == q) & (T.y == c)) for c in (0, 1))
                if min(len(a), len(b)) > 1:
                    D_.append(Z[a].mean(0) - Z[b].mean(0))
            D_ = np.stack(D_); lr = LogisticRegression(C=1., fit_intercept=False).fit(np.r_[D_, -D_], np.r_[np.ones(len(D_)), np.zeros(len(D_))])
            return np.maximum(lr.coef_[0], 0), sd
        z = lambda v: v / (v.std() or 1.)
        for k in K5:
            w, sd = fit(T.fold != k); m = T.fold == k; out[m] = z((X[m] / sd) @ w); self.W.append(w)
        w, sd = fit(np.ones(T.n, bool)); self.W.append(w)
        return out, [z(np.stack([center(o, V.t), center(V.cz, V.t)], 1) / sd @ w) for o in dgv]

    # ---- quan hệ ----
    def relation(self, n):
        """-> (điểm 'khác phe' ngoài mẫu, [điểm dev từng mô hình]). N0, N1: cổng ρ, dấu chọn trên dev cho từng mô hình."""
        run, q = {'N0': ('N0', '3L'), 'N1': ('N1D', 'O'), 'N2': ('N2D', 'R'), 'N3': ('N3D', 'R')}[n]; r = self.oof[run, q][1].copy(); dv = [v for _, v in self.dev[run, q]]
        if n in ('N0', 'N1'):
            m = self.V.rel >= 0
            for k in K5:
                if plain_auc(self.V.rel[m], dv[k][m]) < 50:
                    r[self.T.fold == k] *= -1; dv[k] = -dv[k]
        return r, dv


def judge(ds, L):
    """In bảng + trả về {tiêu chí: (đạt?, câu)}"""
    T, V = L.T, L.V; m = T.rel >= 0; mv = V.rel >= 0; A = FoldAUC((T.y < 2).astype(int), T.t, T.fold); AR = FoldAUC(T.rel[m], T.t[m], T.fold[m]); B = Boot(T.y, T.t); C = {}
    F = {n: B.f1(L.pred[n]) for n in L.pred}; pe = {}; rl = {}; pd_ = {}
    if 'N0' in L.R:
        pe['N0'], pd_['N0'] = L.p0, L.d0
    for n in ('N1', 'N3'):
        if n in L.R:
            r = NEED[n][0]; pe[n] = L.oof[r, 'E'][0][:, 0]; pd_[n] = [o[:, 0] for o, _ in L.dev[r, 'E']]
    AE = {n: A(v) for n, v in pe.items()}; AQ = {}; RD = {}
    for n in ('N0', 'N1', 'N2', 'N3'):
        if n in L.R:
            r, dv = L.relation(n); rl[n] = r; AQ[n] = AR(r[m]); RD[n] = np.mean([plain_auc(V.rel[mv], v[mv]) for v in dv])
    ED = {n: np.mean([plain_auc((V.y < 2).astype(int), v) for v in vs]) for n, vs in pd_.items()}
    hit = {n: M.topic_hits(L.g[n], T.ex) for n in L.R}; nh = len(next(iter(hit.values()))); MD = {n: np.mean([macro(p, V.y) for p in v]) for n, v in L.devp.items()}
    print(f'\n{"=" * 118}\n{NAME[ds]}: {T.n} bài train ngoài mẫu / {len(set(T.t))} chủ đề (tập chấm chính), {V.n} bài dev / {len(set(V.t))} chủ đề' + (f'   | CHƯA ĐỦ 5 PHẦN: {L.part}' if L.part else '') + f'\n{"=" * 118}')
    print(f'{"":<8}|{"TRAIN NGOÀI MẪU":^78}|{"DEV (TB 5 mô hình)":^28}\n{"bậc":<8}|{"Macro-F1":>9}{"AUC có LT":>11}{"AUC quan hệ":>13}{"chủ đề đúng":>14}{"bài đúng hướng":>16}{"tự mâu thuẫn":>14} |{"Macro-F1":>9}{"có LT":>8}{"quan hệ":>9}')
    src = {'N2': 'N1', 'N4': 'N3', 'N5': 'N3'}; fx = lambda d, n, w: f'{(d[n][0] if np.ndim(d[n]) else d[n]):>{w}.2f}' if n in d else ' ' * (w - 1) + '-'
    for n in L.pred:
        b = n[:2]; e = src.get(b, b); r_ = 'N3' if b in ('N4', 'N5') else b
        print(f'{n:<8}|{F[n][0]:>9.2f}{fx(AE, e, 11)}{fx(AQ, r_, 13)}{sum(hit[b].values()):>9}/{nh:<4}{right(L.pred[n], T):>15.1f}%{contradiction(L.pred[n], T):>13.1f}% |{MD[n]:>9.2f}{fx(ED, e, 8)}{fx(RD, r_, 9)}')
    n2 = np.zeros((T.nu, 2)); q = T.y < 2; np.add.at(n2, (T.U[q], T.y[q]), 1); s = n2.sum(1); print(f'  mốc: nhãn thật tự mâu thuẫn {100 * (n2[:, 0] * n2[:, 1]).sum() / max((s * (s - 1) / 2).sum(), 1):.1f}% | cặp có nhãn quan hệ {m.sum()} ngoài mẫu, {mv.sum()} dev | tham số chọn trên dev (a, c, k, τ): ' + ', '.join(f'{n} {v}' for n, v in L.par.items()))
    if 'N4' in L.R:
        print('  N4: trọng số (huấn luyện, kiến thức sẵn) phần 0-4 rồi cả 5 phần: ' + ' '.join(f'({w[0]:.2f}, {w[1]:.2f})' for w in L.W))
    has = lambda *a: all(n in L.R for n in a); print()
    if has('N0'):
        C['V0'] = (MD['N0'] >= V0[ds], f'N0 dev {MD["N0"]:.2f}, cần ≥ {V0[ds]}')
    if has('N0', 'N1'):
        s, lo = fmt(AE['N1'] - AE['N0']); cap = np.mean([plain_auc((V.y < 2).astype(int), (L.d0[i] + L.d0[(i + 1) % 5]) / 2) for i in K5])
        C['B1'] = (lo > 0 and ED['N1'] > cap, f'AUC có lập trường N1 − N0 = {s}; đối chứng dung lượng (TB 2 mô hình N0) dev {cap:.2f}, N1 dev {ED["N1"]:.2f}')
    if has('N1', 'N2'):
        s, lo = fmt(AQ['N2'] - AQ['N1']); C['B2'] = (lo > 0, f'AUC quan hệ N2 − N1 = {s}')
    if has('N2', 'N3'):
        s, lo = fmt(AQ['N3'] - AQ['N2']); C['B3'] = (lo > 0, f'AUC quan hệ N3 − N2 = {s}   (báo kèm: AUC có lập trường {fmt(AE["N3"] - AE["N1"])[0]})')
        cut = {int(i): c for k in K5 for i, c in L.d['N3E', k]['cut']['held'].items()}; u = m & (np.array([cut[e['idx']] for e in T.ex]) == 0)
        if 20 < u.sum() < m.sum():
            Q = FoldAUC(T.rel[u], T.t[u], T.fold[u]); C['B3'] = (C['B3'][0], C['B3'][1] + f'\n        chỉ {u.sum()}/{m.sum()} cặp không bị cắt: {fmt(Q(rl["N3"][u]) - Q(rl["N2"][u]))[0]}')
    if has('N4'):
        a, b = hit['N4'], hit['N3']; w, l = sum(a[t] and not b[t] for t in a), sum(b[t] and not a[t] for t in a); p = binomtest(w, w + l).pvalue if w + l else 1.; d = w - l
        C['B4'] = ((d > 0 and p < .05) if ds == 'zscsd' else d >= -3, f'chủ đề đúng hướng N4 {sum(a.values())}/{nh}, N3 {sum(b.values())}/{nh}; đổi thành đúng {w}, thành sai {l}, McNemar p = {p:.3f}')
    if has('N5'):
        x = F['N5'] - F['N4']; C['B5'] = ((x[0] > 0, np.percentile(x[1:], 97.5) < 0), f'Macro-F1 N5 − N4 = {fmt(x)[0]}')
        C['HỆ CUỐI'] = (MD['N5'] >= EOR[ds], f'dev N5 {MD["N5"]:.2f}, hệ 3 PLM hiện có {EOR[ds]}')
    if has('N0', 'N5'):
        x = F['N5'] - F['N0']; s, lo = fmt(x); C['CHÍNH'] = ((lo > 0, x[0] > 0), f'Macro-F1 N5 − N0 = {s}   (báo kèm: N5 − (N0 + τ) = {fmt(F["N5"] - F["N0 + τ"])[0]})')
    return C


def verdict(R):
    """R = {ds: {tiêu chí: ...}}. Kết luận theo mục 6, chỉ khi đủ cả 2 dataset."""
    print(f'\n{"#" * 118}\nTIÊU CHÍ (docs/BAC_THANG_THIET_KE.txt mục 6)\n{"#" * 118}'); st = {}
    for k in ('V0', 'B1', 'B2', 'B3', 'B4', 'B5', 'CHÍNH', 'HỆ CUỐI'):
        got = {ds: R[ds][k] for ds in DS if ds in R and k in R[ds]}
        if len(got) < 2:
            st[k] = 'CHƯA ĐỦ FILE của cả 2 bộ'
        elif k == 'B5':
            v = [g[0] for g in got.values()]; st[k] = 'ĐẠT' if all(a for a, _ in v) and not any(b for _, b in v) else 'TRƯỢT'
        elif k == 'CHÍNH':
            a, b = (g[0] for g in got.values()); st[k] = 'MẠNH' if a[0] and b[0] else 'VỪA' if (a[0] and b[1]) or (b[0] and a[1]) else 'KHÔNG ĐẠT'
        elif k == 'HỆ CUỐI':
            st[k] = 'N5 của bậc thang (2 PLM)' if any(g[0] for g in got.values()) else 'hệ E - O - R 3 PLM (N5 kém ở cả 2 bộ)'
        else:
            v = {ds: g[0] for ds, g in got.items()}; st[k] = 'ĐẠT' if all(v.values()) else 'TRƯỢT' if not any(v.values()) else 'CHỈ ĐẠT Ở ' + next(NAME[ds] for ds in v if v[ds])
        print(f'\n{k}: {st[k]}'); [print(f'   {NAME[ds]:<14}{g[1]}') for ds, g in got.items()]
    if st['V0'] in ('TRƯỢT',) or st['V0'].startswith('CHỈ'):
        print('\n>>> V0 KHÔNG ĐẠT: N0 là mốc quá yếu. Theo thiết kế: DỪNG, không diễn giải các bậc.')
    if st['B2'] == st['B3'] == 'TRƯỢT':
        print('\n>>> B2 và B3 đều trượt, trái với M2 đã có -> kiểm lỗi code trước khi kết luận.')
    return st


def main():
    arg = sys.argv[1:]; thu = '--thu' in arg; folder = next((a[7:] for a in arg if a.startswith('--dump=')), f'{ROOT}/results/bt_dump')
    assert all(a == '--thu' or a.startswith('--dump=') for a in arg), f'tham số lạ: {arg}'
    if thu:
        print('*** CHẠY THỬ: số dưới đây KHÔNG phải kết quả ***')
    R = {}
    for ds in DS:
        d = load_dumps(folder, ds, thu); L = Ladder(ds, d, thu)
        if not L.R:
            print(f'{NAME[ds]}: chưa có bậc nào đủ 5 phần trong {folder} ' + (f'(đang có: {sorted(d)})' if d else '')); continue
        R[ds] = judge(ds, L)
    if R:
        verdict(R)


if __name__ == '__main__':
    main()
