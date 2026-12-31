# -*- coding: utf-8 -*-
"""Phép thử chốt của bước định hướng, một cấu hình (chọn trên train ngoài mẫu): cụm chữ có ở ≥ 5 chủ đề, C = 1; phe = leo đồi trên đồ thị người.
Đối chứng: hướng ngẫu nhiên theo chủ đề. Mô phỏng: nếu đúng hướng q% chủ đề thì Macro-F1 bao nhiêu. Không đọc test.   py 13_chot.py zscsd|stance"""
import sys, numpy as np
ds_ = sys.argv[1]; sys.argv = ['x', ds_]; exec(open('tools/g6_loi/10_ghep.py', encoding='utf-8').read().split("print(f'### {L.NAME[ds]}: phe")[0])
src = open('tools/g6_loi/12_manh_hon.py', encoding='utf-8').read(); g = np.random.default_rng(1)
s, sd = sgn(T, MO), sgn(D, MO); z = (T.y == 0) ^ (s < 0); C = T.y < 2; tr = lambda S: np.where(S.y == 0, 1., -1.) * (S.y < 2)
exec(src[src.index('def h2('):src.index("if viec == 'A':")]); k = src[src.index('    def pb('):src.index('    dung = ')]; exec('\n'.join(x[4:] for x in k.split('\n')))
xT, xD = chon(T, rT, 0), chon(D, rD, 0); hT, hD = h2(5, 1); goc = lambda S, gr: gr if ds == 'stance' else S.ti      # Stance: mỗi chủ đề nhiều cây rời nhau -> định hướng từng cây
gT, gD = goc(T, gT), goc(D, gD); hoc = lambda F_, m: LogisticRegression(C=1., fit_intercept=False).fit(np.concatenate([x[m & C] for x in F_]), np.concatenate([T.y[m & C] == 0] * len(F_)))
do = lambda o, d: np.where(o.argmax(1) == 2, 2, np.where(d >= 0, 0, 1)); y2, t2 = np.r_[T.y, D.y], np.r_[T.t, D.t]; B2 = Boot(y2, t2)
def chay(hs, hds, ks):
    """-> dự đoán (3 seed) train ngoài mẫu, dev"""
    f = lambda S, c, gr, o, h: np.stack([m_(o)] + ([gop(S, c, gr, W(o), m_(o))] if 's' in ks else []) + ([gop(S, c, gr, W(o), h)] if 'h' in ks else []), 1)
    A, B = [f(T, xT, gT, o, hs) for o in st], [f(D, xD, gD, o, hds) for o in sdv]; M = [hoc(A, T.fold != q) for q in range(5)]; M_ = hoc(A, np.ones(T.n, bool)); a = []
    for o, x in zip(st, A): d = np.zeros(T.n); [d.__setitem__(T.fold == q, M[q].decision_function(x[T.fold == q])) for q in range(5)]; a.append(do(o, d))
    return a, [do(o, M_.decision_function(x)) for o, x in zip(sdv, B)], M_.coef_[0]
g0 = [o.argmax(1) for o in st], [o.argmax(1) for o in sdv]
def in_(n, a, b, w=''):
    x = [np.mean([bt.f1(p) for p in q], 0) for bt, q in ((BT, a), (BD, b), (B2, [np.r_[p, r] for p, r in zip(a, b)]))]; r = [np.mean([bt.f1(p) for p in q], 0) for bt, q in ((BT, g0[0]), (BD, g0[1]), (B2, [np.r_[p, v] for p, v in zip(*g0)]))]
    print(f'   {n:34s} ' + ' | '.join(f'{m} {u[0]:.2f} {fmt(u - v)[0]}' for m, u, v in zip(('train', 'dev', 'gộp'), x, r)), w, flush=True)
print(f'### {L.NAME[ds]} (Macro-F1, 3 seed; hiệu so với học trò)'); in_('học trò', *g0)
for n, ks in (('+ phe, hướng từ học trò', 's'), ('+ phe, hướng từ đếm chữ', 'h'), ('+ phe, cả hai', 'sh')): a, b, w = chay(hT, hD, ks); in_(n, a, b, np.round(w, 2))
R = []
for _ in range(40): e = g.choice([-1., 1.], 10000); i, j = np.unique(np.r_[T.t, D.t], return_inverse=True)[1][:T.n], np.unique(np.r_[T.t, D.t], return_inverse=True)[1][T.n:]; a, b = [do(o, xT * e[i]) for o in st], [do(o, xD * e[j]) for o in sdv]; R.append((np.mean([macro(T.y, p) for p in a]), np.mean([macro(D.y, p) for p in b])))
R = np.array(R); print(f'   đối chứng: phe + hướng NGẪU NHIÊN      train {R[:, 0].mean():.2f} ± {R[:, 0].std():.2f} | dev {R[:, 1].mean():.2f} ± {R[:, 1].std():.2f}')
out = []
for q in (.5, .6, .65, .7, .75, .8, .9, 1.):
    v = []
    for _ in range(40 if q < 1 else 1):
        a = []
        for S, c, sts in ((T, xT, st), (D, xD, sdv)): w = np.mean([W(o) for o in sts], 0); n = S.ti.max() + 1; dg = np.where(np.bincount(S.ti, w * c * tr(S), minlength=n) > 0, 1., -1.) * np.where(g.random(n) < q, 1, -1); a.append([do(o, c * dg[S.ti]) for o in sts])
        v.append(np.mean([macro(y2, np.r_[p, r]) for p, r in zip(*a)]))
    out.append(f'{q:.2f}: {np.mean(v):.1f}')
print(f'   nếu đúng hướng q chủ đề (train + dev, học trò {np.mean([macro(y2, np.r_[p, r]) for p, r in zip(*g0)]):.1f}):', '  '.join(out))
