# -*- coding: utf-8 -*-
"""GIẢI PHÁP 2 — phần chung. Dò trên TRAIN NGOÀI MẪU của bậc thang, xác nhận trên DEV. KHÔNG đọc test.
Mỗi nguồn điểm chia độ lệch chuẩn trong từng phần (không dùng nhãn). Bộ ghép: 2 hồi quy logistic (có lập trường? / nghiêng về đâu?), học trên 4 phần, chấm phần còn lại."""
import os, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
_a = sys.argv; sys.argv = _a[:1]
import bt_local as L                                             # noqa: E402
sys.argv = _a
fmt, Boot, macro, sig = L.fmt, L.Boot, L.macro, L.sig
lse = lambda a, b: np.logaddexp(a, b)


def links(S):
    """par: chỉ số bài cha nếu cha là một mẫu; same: cha do chính người đó viết; ch: các con; us: các bài khác của cùng người trong chủ đề."""
    node = {}
    for i, e in enumerate(S.ex):
        node.setdefault((e['target'], e['sents'], e['names']), i)
    par = np.array([node.get((e['target'], e['sents'][:-1], e['names'][:-1]), -1) if len(e['sents']) > 1 else -1 for e in S.ex]); same = np.array([len(e['names']) > 1 and e['names'][-1] == e['names'][-2] for e in S.ex])
    return par, same


class View:
    """Một lần nhìn dữ liệu: điểm của mọi mô hình cho mọi bài của một tập."""
    def __init__(self, S, src, part):
        self.S, self.part = S, part; self.par, self.same = links(S); z = {}
        n0 = src['N0', '3L'][0]; raw = dict(e0=lse(n0[:, 0], n0[:, 1]) - n0[:, 2], d0=n0[:, 0] - n0[:, 1], e1=src['N1E', 'E'][0][:, 0], e3=src['N3E', 'E'][0][:, 0], o1=src['N1D', 'O'][0][:, 0], o2=src['N2D', 'O'][0][:, 0], o3=src['N3D', 'O'][0][:, 0])
        for k, v in raw.items():
            z[k] = v / np.array([v[part == q].std() for q in range(part.max() + 1)])[part]
        for k in ('d0', 'o1', 'o2', 'o3'):
            z['c' + k] = L.center(z[k], S.t)
        c = L.center(S.cz, S.t); z['cz'] = c / c.std(); self.z = z; self.n0 = n0; self.r2, self.r3 = sig(src['N2D', 'R'][1]), sig(src['N3D', 'R'][1]); self.r0 = None

    def prop(self, p, d, r):
        """Thông tin từ hàng xóm, 1 bước, không lặp nên không có chuyện không hội tụ. m = p·tanh(d) của từng bài."""
        S, par, same = self.S, self.par, self.same; m = p * np.tanh(d); s = np.where(same, 1., 1 - 2 * r); has = par >= 0
        fp = np.where(has, s * m[par], 0); fc = np.bincount(par[has], (s * m)[has], minlength=S.n); nc = np.bincount(par[has], minlength=S.n)
        us = np.bincount(S.U, m, minlength=S.nu); nu = np.bincount(S.U, minlength=S.nu); fu = (us[S.U] - m) / np.maximum(nu[S.U] - 1, 1)
        pp = np.where(has, p[par] - p.mean(), 0); pc = (np.bincount(par[has], (p - p.mean())[has], minlength=S.n)) / np.maximum(nc, 1); pu = np.where(nu[S.U] > 1, (np.bincount(S.U, p - p.mean(), minlength=S.nu)[S.U] - (p - p.mean())) / np.maximum(nu[S.U] - 1, 1), 0)
        return dict(fp=fp, fc=fc / np.sqrt(np.maximum(nc, 1)), fu=fu, pp=pp, pc=pc, pu=pu)


GRID = np.linspace(.2, .8, 61)


def fit(X, Y, y, tr):
    a = LogisticRegression(C=1., max_iter=500).fit(X[tr], y[tr] < 2); q = tr & (y < 2); b = LogisticRegression(C=1., max_iter=500, fit_intercept=False).fit(Y[q], y[q] == 0)
    p, s = a.predict_proba(X[tr])[:, 1], np.where(b.decision_function(Y[tr]) >= 0, 0, 1); t = max(GRID, key=lambda t: macro(np.where(p < t, 2, s), y[tr])); return a, b, t


def apply(m, X, Y):
    a, b, t = m; p = a.predict_proba(X)[:, 1]; d = b.decision_function(Y); return np.where(p < t, 2, np.where(d >= 0, 0, 1)), p, d


def right(p, y):
    m = (y < 2) & (p < 2); return 100 * (p == y)[m].mean()


# ------------------------------------------------ HỆ (A + B + C) của docs/GIAI_PHAP_2.txt, dùng chung cho nhãn mềm và script chấm ------------------------------------------------
NET6 = (('e0', 'e1', 'e3'), ('d0', 'o1', 'o2', 'o3'))


def council(V, y, tr, nets=NET6, vote=True):
    """Học trên các bài tr (nhãn y[tr]) -> hàm nhận View, trả (dự đoán, p có lập trường, điểm hướng d). Hai tầng: ghép mạng, rồi cộng phiếu cùng người, cha, con."""
    C = lambda v, ks: np.stack([v.z[i] for i in ks], 1); f = fit(C(V, nets[0]), C(V, nets[1]), y, tr)

    def ft(v):
        p, d = apply(f, C(v, nets[0]), C(v, nets[1]))[1:]; q = v.prop(p, d, (v.r2 + v.r3) / 2)
        return np.log(p / (1 - p))[:, None], np.stack([d] + ([q['fu'], q['fp'], q['fc']] if vote else []), 1)
    g = fit(*ft(V), y, tr); return lambda v: apply(g, *ft(v))


def council_oof(V, y, fold, **kw):
    """Ngoài mẫu: phần k do bộ ghép học trên 4 phần kia chấm -> (dự đoán, xác suất 3 lớp)."""
    P, Q = np.zeros(len(y), int), np.zeros((len(y), 3))
    for k in np.unique(fold):
        m = fold == k; h, p, d = council(V, y, ~m, **kw)(V); P[m] = h[m]; Q[m] = np.stack([p * sig(d), p * (1 - sig(d)), 1 - p], 1)[m]
    return P, Q
