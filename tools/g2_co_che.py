# -*- coding: utf-8 -*-
"""GIẢI PHÁP 2: nhãn mềm có sửa đúng những lỗi đã nêu không? Số đo cho docs/GIAI_THICH_GIAI_PHAP_2.txt. CPU, dưới 1 phút.
  python -X utf8 tools/g2_co_che.py
(1) TRAIN NGOÀI MẪU (6051 / 6780 bài, chủ đề mạng chưa thấy): cùng mạng N0, cùng seed, chỉ khác nhãn học (nhãn cứng / làm mượt đều / nhãn mềm), 3 bản. Không đọc dev, test.
(2) TEST: cột trung bình hai bộ của bảng chính, kèm CI. Chỉ chạy được sau khi test đã mở chính thức (results/g2_v2_test_output.txt).
Đây là phân tích SAU khi đã biết kết quả: dùng để hiểu, không phải tiêu chí."""
import itertools, json, os, sys, warnings
import numpy as np
sys.argv = sys.argv[:1]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2_chinh as V3                                             # noqa: E402
from common import L, Boot, fmt, macro, right                     # noqa: E402
V, V2, DS = V3.V, V3.V2, V3.DS; warnings.filterwarnings('ignore')
soft = lambda o: np.exp(o - np.logaddexp.reduce(o, 1, keepdims=True)); TEN = dict(cung='nhãn cứng (N0)', deu='làm mượt đều', mem='nhãn mềm (học trò)')


def auc(y, s):
    r = np.empty(len(s)); o = np.argsort(s, kind='stable'); u, inv, c = np.unique(s, return_inverse=True, return_counts=True); r = (np.cumsum(c) - (c - 1) / 2)[inv]; n = y.sum(); return 100 * (r[y].sum() - n * (n + 1) / 2) / (n * (~y).sum())


def ece(p, y):
    c, h = p.max(1), p.argmax(1) == y; b = np.minimum((c * 10).astype(int), 9); return 100 * sum(abs(c[b == k].mean() - h[b == k].mean()) * (b == k).mean() for k in range(10) if (b == k).any())


def oof(ds):
    X = L.Ladder(ds, L.load_dumps(f'{L.ROOT}/results/bt_dump_sua', ds, False), False); T = X.T; D = V2.read([f'{L.ROOT}/results/g2_v2_dump', L.ROOT], f'v2_{ds}_', False); O = dict(cung=V.control(ds, X)); pos = T.pos
    for kd in ('deu', 'mem'):
        O[kd] = []
        for j in V.BAN:
            o = np.full((T.n, 3), np.nan)
            for k in range(5): h = V2.pick(D, f'S_{kd}_{k}_v{j}')['q']['3L']['held']; o[[pos[i] for i in h['idx']]] = np.array(h['out'], float)
            assert np.isfinite(o).all(); O[kd].append(o)
    y, t = T.y, T.t; fa = y < 2; tid = np.unique(t, return_inverse=True)[1]; print(f'\n### {L.NAME[ds]}: train ngoài mẫu, {T.n} bài, TB 3 bản. Nhãn THẬT: tự mâu thuẫn {L.contradiction(y, T):.1f}%')
    print(f'  {"":<22}{"Macro-F1":>9}{"đúng %":>8}{"tự tin %":>10}{"ECE":>7}{"NLL":>7}{"tự tin ≥90% mà sai":>22}{"đổi seed thì khác":>19}{"đảo phe":>9}{"tự mâu thuẫn":>14}{"AUC có LT":>11}{"AUC hướng":>11}')
    B = Boot(y, t); tb = lambda x: (B.W @ np.bincount(B.t, x)) / (B.W @ np.bincount(B.t)); C = {}
    for kd in ('cung', 'deu', 'mem'):
        P = [soft(o) for o in O[kd]]; H = [p.argmax(1) for p in P]; q = [p.max(1) >= .9 for p in P]; pr = list(itertools.combinations(H, 2)); M = np.mean
        d = [o[:, 0] - o[:, 1] for o in O[kd]]; d = [v - (np.bincount(tid, v) / np.bincount(tid))[tid] for v in d]; e = [np.logaddexp(o[:, 0], o[:, 1]) - o[:, 2] for o in O[kd]]
        C[kd] = {'NLL': tb(M([-np.log(np.clip(p[np.arange(T.n), y], 1e-12, 1)) for p in P], 0)), 'đổi seed thì khác (điểm %)': 100 * tb(M([(a != b) for a, b in pr], 0)), 'AUC có lập trường': M([B.auc(v) for v in e], 0)}
        sai = f'{100 * sum(((h != y) & m).sum() for h, m in zip(H, q)) / max(sum(m.sum() for m in q), 1):.1f}% của {100 * M([m.mean() for m in q]):.0f}%'
        print(f'  {TEN[kd]:<22}{M([macro(h, y) for h in H]):>9.2f}{100 * M([(h == y).mean() for h in H]):>8.1f}{100 * M([p.max(1).mean() for p in P]):>10.1f}{M([ece(p, y) for p in P]):>7.1f}{M([-np.log(np.clip(p[np.arange(T.n), y], 1e-12, 1)).mean() for p in P]):>7.3f}{sai:>22}{100 * M([(a != b).mean() for a, b in pr]):>18.1f}%{100 * M([((a != b) & (a < 2) & (b < 2)).mean() for a, b in pr]):>8.1f}%{M([L.contradiction(h, T) for h in H]):>13.1f}%{M([auc(fa, v) for v in e]):>11.1f}{M([auc(y[fa] == 0, v[fa]) for v in d]):>11.1f}')

    for k in C['mem']: print(f'  nhãn mềm trừ nhãn cứng / trừ làm mượt đều, {k}: {fmt(C["mem"][k] - C["cung"][k])[0]} / {fmt(C["mem"][k] - C["deu"][k])[0]}')


def trung_binh():
    if not os.path.exists(f'{L.ROOT}/results/g2_v2_test_output.txt'): print('\nTest chưa mở: bỏ qua phần (2).'); return
    F = {}
    for ds in DS:
        T = V3.Tap(ds, 'test'); B = Boot(T.y, T.t); S = V3.students([f'{L.ROOT}/results/g2_dump', L.ROOT], ds, 'test', T, False); R = V3.baselines(ds, 'test', T); F[ds] = {**{k: np.mean([B.f1(p) for p in v], 0) for k, v in {**S, **R}.items()}}
    A = {k: (F['zscsd'][k] + F['stance'][k]) / 2 for k in F['zscsd']}; print('\n### TEST, trung bình hai bộ (Macro-F1), học trò trừ từng dòng')
    for k, n in {**V.BASE, 'cung': TEN['cung'], 'deu': TEN['deu']}.items(): print(f'  {n:<26}{A[k][0]:>7.2f}   {fmt(A["mem"] - A[k])[0]}   (ZS {F["zscsd"]["mem"][0] - F["zscsd"][k][0]:+.2f}, Stance {F["stance"]["mem"][0] - F["stance"][k][0]:+.2f})')
    print(f'  {"học trò":<26}{A["mem"][0]:>7.2f}')


if __name__ == '__main__':
    for ds in DS: oof(ds)
    trung_binh()
