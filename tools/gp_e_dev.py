# -*- coding: utf-8 -*-
"""SOI MODULE E (có lập trường?) TRÊN DEV — không đọc test. Cơ sở cho docs/KET_QUA_E.txt.
  python -X utf8 tools/gp_e_dev.py zscsd|stance        (khoảng 20 giây)"""
import collections, json, sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import gp_dev as G
import m4_data as M
ds, raw, y, tg, N, NAMES = G.ds, G.raw, G.y, G.tg, G.N, G.NAMES; e = (y < 2).astype(int); auc = lambda p, m=slice(None): 100 * roc_auc_score(e[m], p[m])
TR = json.load(open(M.find(M.CFG_ALL[ds]['files'][0]), encoding='utf-8')); P = G.P1; Pm = np.mean(P, 0); lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / np.clip(1 - p, 1e-4, 1))
key = lambda x, k=None: (x['target'], tuple(x['sentences'][:k]), NAMES(x)[:k])


def tree(D):
    """-> cha (chỉ số mẫu, -1 nếu không có) và bài TRƯỚC ĐÓ gần nhất của cùng người trong cùng chủ đề (-1)."""
    nd = {}; [nd.setdefault(key(x), i) for i, x in enumerate(D)]; pa = np.array([nd.get(key(x, -1), -1) if len(x['sentences']) > 1 else -1 for x in D]); last, su = {}, np.full(len(D), -1)
    for i, x in enumerate(D):
        u = (x['target'], NAMES(x)[-1]); su[i] = last.get(u, -1); last[u] = i
    return pa, su


def grams(s):
    return {s[i:i + 2] for i in range(len(s) - 1)} if ds == 'zscsd' else {w for w in __import__('re').findall(r'[a-z0-9]{4,}', s.lower())}


pa, su = tree(raw); men = [[bool(grams(x['target']) & grams(str(s))) for s in x['sentences']] for x in raw]; dist = np.array([next((k for k, v in enumerate(reversed(m)) if v), 99) for m in men]); dep = np.array([len(x['sentences']) - 1 for x in raw])
print(f"\n### {ds} dev: {N} bài, {100 * e.mean():.1f}% có lập trường | E: AUC từng bản {' / '.join(f'{auc(p):.1f}' for p in P)}, gộp 3 bản {auc(Pm):.1f}")
# (1) lỗi nằm ở XẾP HẠNG TRONG chủ đề hay ở MỨC CHUNG của từng chủ đề?
ts = [t for t in np.unique(tg) if 5 <= e[tg == t].sum() <= (tg == t).sum() - 5]; wi = [(auc(Pm, tg == t), min(e[tg == t].sum(), (1 - e[tg == t]).sum())) for t in ts]
r0, r1 = np.array([1 - e[tg == t].mean() for t in np.unique(tg)]), np.array([1 - Pm[tg == t].mean() for t in np.unique(tg)])
print(f"  (1) AUC trong từng chủ đề (TB {len(ts)} chủ đề, trọng số cỡ nhỏ hơn) {np.average([a for a, _ in wi], weights=[w for _, w in wi]):.1f} | tỉ lệ trung lập thật giữa các chủ đề {100 * r0.mean():.0f} ± {100 * r0.std():.0f}%, E đoán {100 * r1.mean():.0f} ± {100 * r1.std():.0f}%, tương quan {np.corrcoef(r0, r1)[0, 1]:.2f}")
f1 = lambda p, t: np.mean([2 * ((p >= t) == c)[e == c].sum() / (((p >= t) == c).sum() + (e == c).sum()) for c in (0, 1)]) * 100
TH = np.linspace(.1, .9, 81); b = max(TH, key=lambda t: f1(Pm, t)); q = np.zeros(N)
for t in np.unique(tg):
    m = tg == t; k = int(round((1 - e[m].mean()) * m.sum())); o = np.argsort(Pm[m]); v = np.ones(m.sum()); v[o[:k]] = 0; q[m] = v
print(f"      F1 có/không lập trường: 1 ngưỡng chung (tốt nhất trên dev) {f1(Pm, b):.1f} | biết trước tỉ lệ trung lập của từng chủ đề (oracle) {f1(q, .5):.1f}")
# (2) theo nhóm
g = [('bài gốc', dep == 0), ('cha CÓ lập trường', (pa >= 0) & (e[pa] == 1)), ('cha trung lập', (pa >= 0) & (e[pa] == 0)), ('tự nhắc chủ đề', dist == 0), ('nhắc ở 1 lượt trước', dist == 1), ('nhắc ở 2 lượt trước', dist == 2), ('nhắc ≥3 lượt trước', (dist >= 3) & (dist < 99)), ('cả chuỗi không nhắc', dist == 99)]
if ds == 'stance':
    fa, fl = np.array([str(x['final_annotation']) for x in raw]), np.array([str(x['final_leaning']) for x in raw]); g += [(f'nhãn gốc {a}' + (' (nghiêng)' if s else ''), (fa == a) & ((e == 1) if s else (e == 0))) for a, s in (('Irrelevant', 0), ('Discussing', 0), ('Querying', 0), ('Discussing', 1), ('Supporting', 1), ('Refuting', 1))]
print(f"  (2) {'nhóm':<28}{'n':>6}{'% trung lập':>13}{'E đoán':>9}{'báo nhầm':>10}{'bỏ sót':>8}{'AUC':>7}")
for n, m in g:
    pr = Pm >= b; print(f"      {n:<28}{m.sum():>6}{100 * (1 - e[m]).mean():>12.1f}%{100 * (~pr[m]).mean():>8.1f}%{100 * pr[m & (e == 0)].mean() if (m & (e == 0)).any() else np.nan:>9.1f}%{100 * (~pr[m & (e == 1)]).mean() if (m & (e == 1)).any() else np.nan:>7.1f}%{auc(Pm, m) if 0 < e[m].mean() < 1 else np.nan:>7.1f}")
# (3) dữ liệu train có buộc mô hình đọc chủ đề không?
c = collections.defaultdict(set); ct = collections.defaultdict(set)
for x in TR:
    k = tuple(x['sentences']); c[k].add(int(x['label']) < 2); ct[k].add(x['target'])
mt = [k for k in ct if len(ct[k]) > 1]; tx = lambda D, t: [(x['target'] + ' ¦ ' if t else '') + str(x['sentences'][-1]) + ' ¦ ' + (str(x['sentences'][-2]) if len(x['sentences']) > 1 else '') for x in D]
out = []
for t in (0, 1):
    v = TfidfVectorizer(analyzer='char_wb' if ds == 'zscsd' else 'word', ngram_range=(1, 3) if ds == 'zscsd' else (1, 2), min_df=3, sublinear_tf=True); A = v.fit_transform(tx(TR, t)); out.append(auc(LogisticRegression(C=1., max_iter=400, class_weight='balanced').fit(A, [int(x['label']) < 2 for x in TR]).predict_proba(v.transform(tx(raw, t)))[:, 1]))
print(f"  (3) train: {len(ct)} chuỗi khác nhau, {len(mt)} chuỗi xuất hiện với ≥2 chủ đề, trong đó {sum(len(c[k]) > 1 for k in mt)} chuỗi đổi có/không lập trường khi đổi chủ đề | AUC dev của túi từ KHÔNG cho xem chủ đề {out[0]:.1f}, có chủ đề {out[1]:.1f}")
# (4) suy luận chung cho cả E: nối cha-con và cùng người, độ mạnh đo trên TRAIN
tp, tsu = tree(TR); te = np.array([int(int(x['label']) < 2) for x in TR]); seen = {}


def coupling(a):
    m = a >= 0; n = np.zeros((2, 2)); np.add.at(n, (te[a[m]], te[m]), 1); return .25 * np.log(n[1, 1] * n[0, 0] / (n[1, 0] * n[0, 1])), n[1, 1] / n[1].sum(), n[0, 1] / n[0].sum(), int(m.sum())


Jp, Ju = coupling(tp), coupling(tsu); print(f"  (4) đo trên train: có lập trường | cha có {100 * Jp[1]:.0f}%, cha không {100 * Jp[2]:.0f}% (J {Jp[0]:.2f}, {Jp[3]} cặp) ; bài trước của cùng người có {100 * Ju[1]:.0f}%, không {100 * Ju[2]:.0f}% (J {Ju[0]:.2f}, {Ju[3]} cặp)")


def smooth(p, lp, lu):
    ed = [(i, pa[i], lp * Jp[0]) for i in range(N) if pa[i] >= 0 and lp] + [(i, su[i], lu * Ju[0]) for i in range(N) if su[i] >= 0 and lu]
    if not ed:
        return p
    a, b_, w = (np.array(v) for v in zip(*ed)); n = len(a); H = G.bp(.5 * lg(p), 1., dict(nu=N, w=w, src=np.r_[a, b_], dst=np.r_[b_, a], rev=np.r_[np.arange(n) + n, np.arange(n)])); return 1 / (1 + np.exp(-2 * H))


LL = [(0, 0), (.5, 0), (1, 0), (0, .5), (0, 1), (.5, .5), (1, 1)]; SM = {l: [smooth(p, *l) for p in P] for l in LL}
print('      AUC theo (cha-con, cùng người): ' + ' | '.join(f"{l} {np.mean([auc(p) for p in v]):.1f}" for l, v in SM.items()))
pick = [[np.zeros(N) for _ in P] for _ in range(3)]; opts = [[l for l in LL if l[1] == 0], [l for l in LL if l[0] == 0], LL]
for o in range(3):
    for k in range(5):
        A = G.fo != k; l = max(opts[o], key=lambda l: np.mean([roc_auc_score(e[A], p[A]) for p in SM[l]]))
        for i in range(3):
            pick[o][i][~A] = SM[l][i][~A]
B = G.Boot(y, tg); base = G.run(G.EO, G.S1, G.one); F0 = np.mean([B.f1(p) for p in base], 0); print(f'      hệ E+O+R, Macro-F1: {F0[0]:.2f} (hiện tại)', end='')
for o, n in enumerate(('nối cha-con', 'nối cùng người', 'nối cả hai')):
    G.P1 = pick[o]; F = np.mean([B.f1(p) for p in G.run(G.EO, G.S1, G.one)], 0); print(f' | {n} {F[0]:.2f}, Δ {G.fmt(F - F0)[0]}', end='')
print()
