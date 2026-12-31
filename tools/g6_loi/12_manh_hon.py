# -*- coding: utf-8 -*-
"""Làm mạnh bước định hướng (ZS-CSD). A) bộ chấm hướng: chỉ giữ cụm chữ xuất hiện ở NHIỀU chủ đề; thêm nguồn sẵn có. B) bộ chia phe tốt hơn.
Chọn trên train ngoài mẫu, dev chỉ để xem. Không đọc test.   py 12_manh_hon.py A|B"""
import io, sys, json, contextlib, numpy as np
from sklearn.metrics import roc_auc_score
viec = sys.argv[1]; sys.argv = ['x', 'zscsd']; exec(open('tools/g6_loi/10_ghep.py', encoding='utf-8').read().split("print(f'### {L.NAME[ds]}: phe")[0])
wT, wD = np.mean([W(q) for q in st], 0), np.mean([W(q) for q in sdv], 0); tr = lambda S: np.where(S.y == 0, 1., -1.) * (S.y < 2)
def cham(o, S, c, w):
    q = tr(S); u = S.ti; n = u.max() + 1; z = np.bincount(u, o * q, minlength=n) > 0; k = np.bincount(u, w * c * o, minlength=n) * np.bincount(u, w * c * q, minlength=n) > 0
    a = [roc_auc_score(q[h] > 0, o[h]) for j in range(n) for h in [(u == j) & (q != 0)] if len(set(q[h])) == 2]; return 100 * np.mean(a), 100 * z.mean(), 100 * k.mean()
def in_(n, oa, ob, a=(cT, wT), b=(cD, wD)): x, y = cham(oa, T, *a), cham(ob, D, *b); print(f'   {n:44s} train AUC {x[0]:.1f}, hướng {x[1]:.0f}% / {x[2]:.0f}%   dev AUC {y[0]:.1f}, hướng {y[1]:.0f}% / {y[2]:.0f}%   gộp {(89 * x[1] + 45 * y[1]) / 134:.0f}% / {(89 * x[2] + 45 * y[2]) / 134:.0f}%', flush=True)
print('   (hướng: với phe THẬT / với phe DỰ ĐOÁN)')
s, sd = sgn(T, MO), sgn(D, MO); z = (T.y == 0) ^ (s < 0); C = T.y < 2
def h2(m, Cc, can=True):
    from scipy.sparse import csr_matrix
    G = csr_matrix((np.ones(T.n), (T.ti, np.arange(T.n))), shape=(T.ti.max() + 1, T.n)); df = np.asarray(((G @ (XT > 0).astype(float)) > 0).sum(0)).ravel(); k = df >= m; a, b = XT[:, k], XD[:, k]; o = np.zeros(T.n)
    n = np.bincount(T.ti * 2 + z, minlength=2 * (T.ti.max() + 1)); w = 1 / np.maximum(n[T.ti * 2 + z], 5); w = w / w.mean()
    f = lambda i: LogisticRegression(C=Cc, solver='liblinear').fit(a[i], z[i], sample_weight=w[i] if can else None)
    for q in range(5): h = T.fold == q; o[h] = f(np.flatnonzero(~h & C)).decision_function(a[h])
    p, r = L.center(o, T.t) * s, L.center(f(np.flatnonzero(C)).decision_function(b), D.t) * sd; return p / p.std(), r / r.std()
if viec == 'A':
    for m in (1, 5, 10, 20, 40):
        for Cc in (.1, 1): in_(f'cụm chữ có ở ≥ {m} chủ đề, C={Cc}', *h2(m, Cc))
    b4 = {k: json.load(open('results/m4_dump/m4_base_zscsd.json', encoding='utf-8'))[k] for k in ('train', 'dev')}
    def ng(S, sp, k): i = {a: j for j, a in enumerate(b4[sp]['idx'])}; v = np.array([b4[sp][k][i[e['idx']]] if e['idx'] in i else np.nan for e in S.ex], float); print('      phủ', k, sp, f'{100 * np.mean(~np.isnan(v)):.0f}%'); v = np.where(np.isnan(v), np.nanmean(v), v); v = L.center(v, S.t); return v / v.std()
    N = {k: (ng(T, 'train', k), ng(D, 'dev', k)) for k in ('dien_khuyet', 'dong_cung')}; N['cz'] = czT, czD; N['dem'] = h2(10, 1)
    for k, v in N.items(): in_('nguồn ' + k, *v)
    for q in (('dem', 'cz'), ('dem', 'cz', 'dong_cung'), ('cz', 'dong_cung')): in_('tổng ' + ' + '.join(q), sum(N[k][0] for k in q), sum(N[k][1] for k in q))
else:
    def pb(S, r, b, lap=400, nh=16):
        """Phe theo người: tối đa hoá tổng trọng số cạnh có dấu bằng leo đồi nhiều điểm xuất phát (không lặp dao động như BP), rồi lấy TB các nghiệm tốt nhất"""
        G = L.graph(S, r, np.ones(S.n, bool)); n = S.nu; e = len(G['w']); a, bb, w = G['src'][:e], G['dst'][:e], G['w'] + b; A_ = {}
        from scipy.sparse import coo_matrix
        M_ = coo_matrix((np.r_[w, w], (np.r_[a, bb], np.r_[bb, a])), shape=(n, n)).tocsr(); g = np.random.default_rng(0); x = np.where(g.random((n, nh)) < .5, 1., -1.); x[:, 0] = np.sign(np.bincount(S.U, cc(S, r), minlength=n) + 1e-9)
        for _ in range(60): f = M_ @ x; ch = (f * x < 0) & (g.random(x.shape) < .5); x = np.where(ch, -x, x)
        return x, M_
    def cc(S, r): return phe(S, r)[0]
    def chon(S, r, b):
        x, M_ = pb(S, r, b); ut = np.zeros(S.nu, int); ut[S.U] = S.ti; e = np.stack([np.bincount(ut, (M_ @ x)[:, j] * x[:, j], minlength=S.ti.max() + 1) for j in range(x.shape[1])], 1); return x[S.U, e.argmax(1)[S.ti]]
    dung = lambda S, c: 100 * np.mean([max(np.mean((c[h] > 0) == (S.y[h] == 0)), np.mean((c[h] > 0) != (S.y[h] == 0))) for j in range(S.ti.max() + 1) for h in [(S.ti == j) & (S.y < 2)]])
    dp = lambda S: np.array([(-1.) ** (len({*[0]}) + sum(a != b for a, b in zip(e['names'], e['names'][1:]))) for e in S.ex])
    o = h2(10, 1)
    for n, a, b in (('đi từ gốc (đang dùng)', cT, cD), ('chẵn/lẻ số lần đổi người', dp(T), dp(D)), ('leo đồi trên đồ thị người', chon(T, rT, 0), chon(D, rD, 0)), ('leo đồi, nghiêng về khác phe', chon(T, rT, -.3), chon(D, rD, -.3)), ('phe THẬT', tr(T), tr(D))): print(f'   {n:32s} phe đúng (biết 1 bit): train {dung(T, a):.0f}%, dev {dung(D, b):.0f}%'); in_('      -> hướng', *o, (a, wT), (b, wD))
