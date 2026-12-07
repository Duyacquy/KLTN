# -*- coding: utf-8 -*-
"""Thử biến thể SCD trên máy local từ file scd_dump_*.json (xuất bởi cell SCD trên Kaggle). CPU, vài giây.
Chạy: python -X utf8 tools/scd_local.py results/scd_dump/scd_dump_zh_LRKFv1_seed1234.json
Mọi siêu tham số chọn trên DEV; nhãn test chỉ để đo.
"""
import collections
import itertools
import json
import sys

import numpy as np
from sklearn.metrics import f1_score

D = json.load(open(sys.argv[1], encoding='utf-8'))
TR, DEV, TEST = D['train'], D['dev'], D['test']
LN = ['Favor', 'Against', 'Neutral']


def f1(y, p):
    return 100 * f1_score(y, p, labels=[0, 1, 2], average='macro', zero_division=0)


# ---------------- thống kê TRAIN ----------------
def train_stats(tr):
    rep = rep_n = 0
    for x in tr:
        if x['parent'] < 0 or x['label'] == 2:
            continue
        pl = tr[x['parent']]['label']
        if pl == 2 or x['parent_user'] == x['user']:
            continue
        rep += int(pl == x['label']); rep_n += 1
    U = collections.defaultdict(list)
    for x in tr:
        if x['label'] < 2:
            U[(x['target'], x['user'])].append(x['label'])
    cons = sum(max(L.count(0), L.count(1)) for L in U.values() if len(L) > 1)
    cons_n = sum(len(L) for L in U.values() if len(L) > 1)
    c = (cons + 1) / (cons_n + 2)
    p_rep = (rep + 1) / (rep_n + 2)
    return c, p_rep


C_USER, P_REP = train_stats(TR)
J_ORIG = float(np.arctanh(np.clip(2 * P_REP - 1, -0.95, 0.95)))
print(f"[train] c(user giữ chiều) = {C_USER:.3f} | p(trả lời người khác cùng chiều) = {P_REP:.3f} | J = {J_ORIG:+.3f} (dump: {D['J']:+.3f})")


def prep(S):
    P = np.array([x['P'] for x in S])
    y = np.array([x['label'] for x in S])
    E = None
    if 'nli_stance' in S[0]:
        st = np.array([x['nli_stance'] for x in S]); cl = np.array([x['nli_claim'] for x in S])
        E = {'stance': st, 'claim': cl, 'mean': (st + cl) / 2}
    groups = collections.defaultdict(list)
    for i, x in enumerate(S):
        groups[x['target']].append(i)
    return dict(S=S, P=P, y=y, E=E, groups=groups)


SD, ST = prep(DEV), prep(TEST)


# ================= (A) SCD GỐC (y hệt scd_cell.py) =================
def scd_orig(Z, gamma=0.0, kappa=0.0, mu=0.0, nli='stance'):
    S, P = Z['S'], Z['P']
    pred = P.argmax(1).copy()
    d = P[:, 0] - P[:, 1]
    if mu and Z['E'] is not None:
        d = d + mu * Z['E'][nli]
    for t, idx in Z['groups'].items():
        users = sorted({S[i]['user'] for i in idx} | {S[i]['parent_user'] for i in idx if S[i]['parent_user'] is not None}, key=str)
        ix = {u: k for k, u in enumerate(users)}
        A = np.zeros((len(users), len(users)))
        for i in idx:
            u, pu = S[i]['user'], S[i]['parent_user']
            if pu is not None and pu != u:
                A[ix[u], ix[pu]] += J_ORIG; A[ix[pu], ix[u]] += J_ORIG
        h = np.zeros(len(ix))
        for i in idx:
            h[ix[S[i]['user']]] += d[i]
        m = np.tanh(h)
        if gamma:
            for _ in range(60):
                m = 0.5 * m + 0.5 * np.tanh(h + gamma * (A @ m))
        for i in idx:
            if pred[i] != 2:
                pred[i] = 0 if d[i] + kappa * m[ix[S[i]['user']]] >= 0 else 1
    return pred


GRID_ORIG = [{}]
for mu in [0.0, 0.5, 1.0, 2.0]:
    for nm in (['stance', 'claim', 'mean'] if mu else ['stance']):
        e = {} if not mu else {'mu': mu, 'nli': nm}
        if mu:
            GRID_ORIG.append({'kappa': 0.0, **e})
        for g, k in itertools.product([0.0, 0.5, 1.0, 2.0], [0.5, 1.0, 2.0, 100.0]):
            GRID_ORIG.append({'gamma': g, 'kappa': k, **e})


# ================= (B) SCD-BAYES =================
# Mỗi người u có lập trường ẩn z_u ∈ {F, A}. Mỗi bài j của u: P(y_j = N) = q (không phụ thuộc z), P(y_j = z | y_j ≠ N) = c.
# c, q, p_rep đo trên TRAIN. Bằng chứng bài j = xác suất của mô hình nền (hiệu chỉnh nhiệt độ T trên dev) [+ μ·NLI].
# Thông điệp bài j -> z_u: λ_j = log[(q p_N + (1-q)(c p_F + (1-c) p_A)) / (q p_N + (1-q)((1-c) p_F + c p_A))]
#   -> bài đoán Neutral tự đóng góp ít (thay cho việc cộng p_F - p_A thô).
# Bài v nhận từ các bài KHÁC của cùng người (leave-one-out): Λ = Σ_{j≠v} λ_j, rồi qua nhân tố nhất quán:
#   g_c(Λ) = log[(c σ(Λ) + (1-c)(1-σ(Λ))) / ((1-c) σ(Λ) + c (1-σ(Λ)))]  (bị chặn bởi ±log(c/(1-c))).
# Quyết định chiều (khi nền đoán F/A): sign(ℓ_v + g_c(Λ)), ℓ_v = log(p_F/p_A) + μ·e_v.
# Mạng trả lời (tuỳ chọn): z_u ~ z_b với xác suất p_rep (TRAIN) -> thêm Σ_b n_ub g_prep(Λ_b) vào Λ (lặp, có giảm chấn).
# causal=True: chỉ dùng các bài nằm trên chuỗi tổ tiên của v (thông tin y hệt mô hình nền được thấy).
Q_N = float(np.mean([x['label'] == 2 for x in TR]))


def g(L, c):
    s = 1 / (1 + np.exp(-L))
    return np.log((c * s + (1 - c) * (1 - s)) / ((1 - c) * s + c * (1 - s)))


def temp(P, T):
    L = np.log(np.clip(P, 1e-9, 1)) / T
    L -= L.max(1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(1, keepdims=True)


def fit_T(Z):
    best = None
    for T in np.arange(0.5, 5.01, 0.1):
        Pt = temp(Z['P'], T)
        nll = -np.log(np.clip(Pt[np.arange(len(Z['y'])), Z['y']], 1e-9, 1)).mean()
        if best is None or nll < best[0]:
            best = (nll, T)
    return float(best[1])


def ancestors(S, i):
    out, j = [], S[i]['parent']
    while j >= 0:
        out.append(j); j = S[j]['parent']
    return out


def scd_bayes(Z, T=1.0, mu=0.0, nli='mean', reply=False, causal=False, c=None, w_neutral=True):
    S, y = Z['S'], Z['y']
    c = C_USER if c is None else c
    P = temp(Z['P'], T)
    pred = Z['P'].argmax(1).copy()
    pF, pA, pN = P[:, 0], P[:, 1], P[:, 2]
    if not w_neutral:
        pN = np.zeros_like(pN)
    lam = np.log((Q_N * pN + (1 - Q_N) * (c * pF + (1 - c) * pA)) / (Q_N * pN + (1 - Q_N) * ((1 - c) * pF + c * pA)))
    ell = np.log(np.clip(pF, 1e-9, 1) / np.clip(pA, 1e-9, 1))
    if mu and Z['E'] is not None:
        e = Z['E'][nli]
        ell = ell + mu * e
        lam = lam + mu * e * (2 * c - 1)            # NLI cũng là bằng chứng của bài, đi qua nhân tố nhất quán
    for t, idx in Z['groups'].items():
        if causal:
            for i in idx:
                if pred[i] == 2:
                    continue
                anc = ancestors(S, i)
                L = sum(lam[j] for j in anc if S[j]['user'] == S[i]['user'])
                if reply:
                    pu = S[i]['parent_user']
                    Lb = sum(lam[j] for j in anc if pu is not None and pu != S[i]['user'] and S[j]['user'] == pu)
                    L = L + (g(Lb, P_REP) if Lb != 0 else 0.0)
                pred[i] = 0 if ell[i] + g(L, c) >= 0 else 1
            continue
        H = collections.defaultdict(float)
        for i in idx:
            H[S[i]['user']] += lam[i]
        nb = collections.defaultdict(collections.Counter)
        if reply:
            for i in idx:
                u, pu = S[i]['user'], S[i]['parent_user']
                if pu is not None and pu != u:
                    nb[u][pu] += 1; nb[pu][u] += 1
        R = collections.defaultdict(float)
        if reply:
            Lu = dict(H)
            for _ in range(30):
                new = {u: H[u] + sum(n * g(Lu.get(b, 0.0), P_REP) for b, n in nb[u].items()) for u in set(H) | set(nb)}
                Lu = {u: 0.5 * Lu.get(u, 0.0) + 0.5 * v for u, v in new.items()}
            R = {u: Lu[u] - H[u] for u in Lu}
        for i in idx:
            if pred[i] != 2:
                u = S[i]['user']
                L = H[u] - lam[i] + R.get(u, 0.0)          # leave-one-out
                pred[i] = 0 if ell[i] + g(L, c) >= 0 else 1
    return pred


# ================= thống kê ý nghĩa =================
def cluster_bootstrap(Z, a, b, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    keys = list(Z['groups'])
    idxs = [np.array(Z['groups'][k]) for k in keys]
    y = Z['y']
    diffs = []
    for _ in range(B):
        sel = np.concatenate([idxs[k] for k in rng.integers(0, len(keys), len(keys))])
        diffs.append(f1(y[sel], b[sel]) - f1(y[sel], a[sel]))
    diffs = np.array(diffs)
    return diffs.mean(), np.percentile(diffs, [2.5, 97.5]), (diffs <= 0).mean()


def mcnemar(y, a, b):
    from scipy.stats import binomtest
    n01 = int(((a != y) & (b == y)).sum()); n10 = int(((a == y) & (b != y)).sum())
    return n01, n10, binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0


def report(name, pd_, pt_, base_t):
    y = ST['y']
    g_ = f1_score(y, pt_, labels=[0, 1, 2], average=None, zero_division=0) * 100
    n01, n10, pm = mcnemar(y, base_t, pt_)
    m, ci, pb = cluster_bootstrap(ST, base_t, pt_)
    print(f"{name:<34} dev {f1(SD['y'], pd_):6.2f} | test {g_.mean():6.2f} (F {g_[0]:5.2f} A {g_[1]:5.2f} N {g_[2]:5.2f} "
          f"Acc {100 * (pt_ == y).mean():5.2f}) | sửa {n01:3d} / sai {n10:3d} McNemar p={pm:.3f} | "
          f"boot Δ {m:+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}] P(Δ≤0)={pb:.3f}")


def select(fn, grid):
    rows = [(kw, f1(SD['y'], fn(SD, **kw))) for kw in grid]
    kw = max(rows, key=lambda r: r[1])[0]
    return kw, fn(SD, **kw), fn(ST, **kw)


base_d, base_t = SD['P'].argmax(1), ST['P'].argmax(1)
print(f"[nền] dev {f1(SD['y'], base_d):.2f} | test {f1(ST['y'], base_t):.2f}")
T_DEV = fit_T(SD)
print(f'[hiệu chỉnh] nhiệt độ T (NLL trên dev) = {T_DEV:.1f} | q_N (train) = {Q_N:.3f}')
print('-' * 170)

kw, pd_, pt_ = select(scd_orig, GRID_ORIG)
report('SCD gốc (grid 170) ' + str(kw), pd_, pt_, base_t)

MUS = [0.0, 0.5, 1.0] if SD['E'] is not None else [0.0]
NLIS = ['stance', 'claim', 'mean'] if SD['E'] is not None else ['mean']
for name, extra in [('Bayes user', {}), ('Bayes user+reply', {'reply': True}),
                    ('Bayes user CAUSAL', {'causal': True}), ('Bayes user+reply CAUSAL', {'causal': True, 'reply': True})]:
    for nl in (['no-NLI', 'NLI']):
        grid = [{'T': T_DEV, 'mu': 0.0, **extra}] if nl == 'no-NLI' else \
            [{'T': T_DEV, 'mu': m, 'nli': n, **extra} for m in MUS if m for n in NLIS]
        if not grid:
            continue
        kw, pd_, pt_ = select(scd_bayes, grid)
        report(f"{name} [{nl}]", pd_, pt_, base_t)
        if nl == 'NLI':
            print(f"{'':<34}   chọn: mu={kw['mu']} nli={kw['nli']}")

print('-' * 170)
print('Ablation SCD-Bayes (không NLI): bỏ trọng số Neutral / bỏ hiệu chỉnh T')
report('Bayes user, không trọng số N', scd_bayes(SD, T=T_DEV, w_neutral=False), scd_bayes(ST, T=T_DEV, w_neutral=False), base_t)
report('Bayes user, T = 1', scd_bayes(SD, T=1.0), scd_bayes(ST, T=1.0), base_t)
