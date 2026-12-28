# -*- coding: utf-8 -*-
"""HỆ KHÔNG DÙNG LRKF, ráp từ các phần của đề tài — chỉ DEV, không đọc test. Cơ sở cho docs/GIAI_PHAP_MOI.txt.
  E (có lập trường?)  M1 v2 'ctx-all' cho cả 2 dataset.
  O (nghiêng về đâu)  w1·[bộ chấm hướng đã huấn luyện, M4 'bai'] + w2·[điền khuyết zero-shot của PLM gốc]; cả hai trừ TB chủ đề;
                      w1, w2 học từ TRAIN NGOÀI MẪU, không dùng dev.
  R (cùng/khác phe)   M2 pair+ctx giữa hai người trả lời nhau; cùng người = cùng phe.
  Giải mã: H = BP(Σ_bài p·a·o, c·R) ; hướng = dấu(a·o + k·H) ; trung lập nếu p < τ. (a, c, k, τ) chọn chéo 5 phần theo chủ đề trên dev.
Mỗi số = TB 3 bản (seed thứ i của M1, M2 + mô hình phần i của M4), so với TB seed của từng baseline. Δ: bootstrap theo chủ đề, 2000 lần.
LƯU Ý: đây là phép thử THĂM DÒ trên dev (đã thử vài cách trộn trước khi chọn cách này), không phải kết quả cuối.
  python -X utf8 tools/gp_dev.py zscsd|stance              bảng chính + ablation + trần (khoảng 15 giây)
  python -X utf8 tools/gp_dev.py zscsd|stance <phần> <n>   đối chứng hướng ngẫu nhiên theo chủ đề, n lần (chạy nhiều phần song song)"""
import collections, json, os, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, 'nbgen')]
from m1_hc_test import Boot, fmt                                  # noqa: E402
A_ = sys.argv; sys.argv = A_[:1]
from m4_local import bp                                          # noqa: E402
sys.argv = A_; import m4_data as M                                             # noqa: E402
R = os.path.dirname(HERE).replace('\\', '/') + '/'; ds = sys.argv[1]
J = lambda f: json.load(open(R + f, encoding='utf-8')); NAMES = lambda x: tuple(map(str, x.get('raw_usernames') or x['speakers']))
raw = J({'zscsd': 'data/ZS-CSD/dev_data.json', 'stance': 'data/Stanceosaurus_reconstructed_dialogues/dev_conversations.json'}[ds])
y = np.array([int(x['label']) for x in raw]); tg = np.array([x['target'] for x in raw]); N = len(y); uid = {}
U = np.array([uid.setdefault((x['target'], NAMES(x)[-1]), len(uid)) for x in raw])
m2, m1, m4 = J(f'results/m2_dump/m2_dump_{ds}.json'), J(f'results/m1v2_dump/m1v2_dump_{ds}.json'), J(f'results/m4_dump/m4_dump_{ds}_bai.json')
assert m4['dev']['idx'] == list(range(N)); G4 = np.array(m4['dev']['g']); Z = np.array(J(f'results/gp_dump/cloze_dev_{ds}.json')['dien_khuyet']); assert len(Z) == N
ix = np.array([r['idx'] for r in m1['meta']['dev']])


def presence(v):
    out = []
    for s in m1['seeds']:
        a = np.zeros(N); a[ix] = m1['prob'][f'{v}|{s}']['dev']; out.append(a)
    return out


P1 = presence('ctx-all')
P2 = [np.array(m2['prob'][f"{m2['best_variant']}|{s}"]['dev']) for s in m2['seeds']]


def graph(pm):
    E = collections.Counter()
    for r, p in zip(m2['meta']['dev'], pm):
        x = raw[r['idx']]; a = int(U[r['idx']]); b = uid.setdefault((x['target'], NAMES(x)[-2]), len(uid)); q = min(max(p, .02), .98)
        if a != b:
            E[(min(a, b), max(a, b))] += .5 * np.log((1 - q) / q)
    e, n = np.array(list(E)), len(E); return e, np.array(list(E.values())), n


g0 = [graph(p) for p in P2 + [np.mean(P2, 0)]]; nu = len(uid)
GR = [dict(nu=nu, w=w, src=np.r_[e[:, 0], e[:, 1]], dst=np.r_[e[:, 1], e[:, 0]], rev=np.r_[np.arange(n) + n, np.arange(n)]) for e, w, n in g0]
ts = np.unique(tg); f = {t: i % 5 for i, t in enumerate(np.random.default_rng(0).permutation(ts))}; fo = np.array([f[t] for t in tg]); TAU = [.3, .35, .4, .45, .5, .55, .6, .65, .7]
S1 = [(a, c, k) for a in (.1, .25, .5, 1.) for c in (.5, 1.) for k in (1, 100)]; S0 = [(1., 0, 0)]; SU = [(a, 0, k) for a in (.25, 1.) for k in (1, 100)]


def macro(p, y):
    K = np.zeros((3, 3)); np.add.at(K, (y, p), 1); return 100 * (2 * np.diag(K) / np.maximum(K.sum(0) + K.sum(1), 1)).mean()


def run(evs, grid, runs):
    """-> dự đoán chọn chéo của từng bản; tham số chung cho các bản, chọn theo TB Macro-F1."""
    D = {}
    for a, c, k in grid:
        for r in runs:
            p, ev = (P1 + [np.mean(P1, 0)])[r], evs[r]; H = bp(np.bincount(U, a * p * ev, minlength=nu), c, GR[r])[U]; s = np.where(a * ev + k * H >= 0, 0, 1)
            for t in TAU:
                D.setdefault((a, c, k, t), []).append(np.where(p < t, 2, s))
    out = [np.zeros(N, int) for _ in runs]
    for q in range(5):
        A = fo != q; b = max(D, key=lambda h: np.mean([macro(v[A], y[A]) for v in D[h]]))
        for i in range(len(runs)):
            out[i][~A] = D[b][i][~A]
    return out


z = lambda v: v / v.std()


def center(g, t, sd=None):
    """Trừ TB của chính chủ đề (không dùng nhãn) rồi chia độ lệch chuẩn: chỉ còn 'bài này nghiêng về đâu so với các bài khác cùng chủ đề'."""
    g = np.asarray(g, float); u, k = np.unique(t, return_inverse=True); g = g - (np.bincount(k, g) / np.bincount(k))[k]; sd = sd or g.std(); return g / sd, sd


def weights():
    """Độ tin của 2 nguồn hướng, học từ TRAIN NGOÀI MẪU (chủ đề mô hình chưa thấy): hồi quy logistic trên hiệu TB hai phe, 1 dòng = 1 chủ đề, trọng số ≥ 0."""
    tr = M.pick_phrasing(M.load_split(ds, 'train')); b = J(f'results/m4_dump/m4_base_{ds}.json')['train']; pos = {e['idx']: i for i, e in enumerate(tr)}; k = [pos[i] for i in b['idx']]
    t = np.array([tr[i]['target'] for i in k]); s = np.array([1 - 2 * tr[i]['y'] for i in k]); (a, sa), (c, sc) = center(np.array(m4['train']['g'])[k], t), center(b['dien_khuyet'], t); X = np.stack([a, c], 1)
    D = np.stack([X[(t == q) & (s > 0)].mean(0) - X[(t == q) & (s < 0)].mean(0) for q in np.unique(t) if min(((t == q) & (s > 0)).sum(), ((t == q) & (s < 0)).sum()) > 1])
    w = np.maximum(LogisticRegression(C=1., fit_intercept=False).fit(np.r_[D, -D], np.r_[np.ones(len(D)), np.zeros(len(D))]).coef_[0], 0); return w, sa, sc


W, sa, sc = weights(); one = [0, 1, 2]
C4 = [center(g, tg, sa)[0] for g in G4[:3]]; CZ = center(Z, tg, sc)[0]; EO = [z(W[0] * a + W[1] * CZ) for a in C4]; E4 = [z(a) for a in C4]; EZ = [z(CZ)] * 3
base = {'zscsd': {'SITPCL': [f'results/sitpcl_dump/sitpcl_dump_zh_seed{s}.json' for s in (42, 1234, 2025)], 'Stance-base': [f'results/stbase_dump/stbase_dump_zh_seed{s}.json' for s in (42, 1234, 2025)], 'LRKF': [f'results/scd_dump/scd_dump_zh_LRKFv1_seed{s}_p3.json' for s in (1234, 2025)]},
        'stance': {'SITPCL': [f'results/sitpcl_dump/sitpcl_dump_en_seed{s}.json' for s in (42, 1234, 2025)], 'Stance-base': [f'results/stbase_dump/stbase_dump_en_seed{s}.json' for s in (42, 1234, 2025)], 'LRKF': [f'results/scd_dump/scd_dump_en_LRKFunified_seed{s}_p3.json' for s in (42, 1234, 2025)]}}[ds]


def main():
    global P1, GR
    SY = {n: [np.array([v['P'] for v in J(q)['dev']]).argmax(1) for q in fs] for n, fs in base.items()}
    if len(sys.argv) > 2:                                            # đối chứng: đảo dấu O ngẫu nhiên theo từng chủ đề, chạy lại y hệt
        rng = np.random.default_rng(500 + int(sys.argv[2])); sc_ = lambda v: np.mean([macro(p, y) for p in v])
        if sys.argv[2] == '0':
            print('THAT', sc_(run(EO, S1, one)))
        for _ in range(int(sys.argv[3])):
            r = rng.choice([-1, 1], len(ts))[np.searchsorted(ts, tg)]; print('NGAU', sc_(run([e * r for e in EO], S1, one)), flush=True)
        sys.exit()
    FULL = 'HỆ ĐẦY ĐỦ: E + O + R'; SY[FULL] = run(EO, S1, one)
    SY['bỏ R (chỉ giữ cùng người = cùng phe)'] = run(EO, SU, one); SY['bỏ R và cùng người (từng bài riêng)'] = run(EO, S0, one)
    SY['O chỉ có phần huấn luyện'] = run(E4, S1, one); SY['O chỉ có phần kiến thức sẵn'] = run(EZ, S1, one)
    _P1 = P1; P1 = [1 - np.array([v['P'][2] for v in J(q)['dev']]) for q in base['SITPCL']]; SY['E thay bằng SITPCL'] = run(EO, S1, one); P1 = presence('chain'); SY['E dùng biến thể chain'] = run(EO, S1, one)
    P1 = [np.where(y < 2, .98, .02)] * 3; SY['trần: E hoàn hảo'] = run(EO, S1, one); P1 = _P1
    u = np.zeros(nu); np.add.at(u, U[y < 2], 1 - 2 * y[y < 2]); _G = GR
    GR = [dict(g, w=np.where(q := u[g['src'][:len(g['w'])]] * u[g['dst'][:len(g['w'])]], 2 * np.sign(q), g['w'])) for g in GR]; SY['trần: R hoàn hảo'] = run(EO, S1, one); GR = _G
    d_ = np.where(y == 0, 1., np.where(y == 1, -1., 0.)); FL = [e * np.array([np.sign((d_ * e)[tg == t].sum()) or 1. for t in ts])[np.searchsorted(ts, tg)] for e in EO]
    SY['trần: O đúng hướng mọi chủ đề'] = run(FL, S1, one)
    B = Boot(y, tg); F = {k: np.mean([B.f1(p) for p in v], 0) for k, v in SY.items()}
    print(f"\n### {ds} dev ({N} bài, {len(ts)} chủ đề) | trọng số O học từ train ngoài mẫu: huấn luyện {W[0]:.2f}, kiến thức sẵn {W[1]:.2f}\n  {'':<40}{'Macro-F1':>9} {'ủng hộ/phản đối/trung lập':>26}{'đúng hướng':>12}   Δ")
    f3 = lambda p: np.array([100 * 2 * ((p == c) & (y == c)).sum() / ((p == c).sum() + (y == c).sum()) for c in range(3)])
    for k, v in SY.items():
        r = np.mean([100 * (p == y)[(y < 2) & (p < 2)].mean() for p in v]); q = np.mean([f3(p) for p in v], 0)
        print(f"  {k:<40}{F[k][0]:>9.2f} {' / '.join(f'{x:.1f}' for x in q):>26}{r:>11.1f}%   " + (f'hệ đầy đủ − {k}: ' + fmt(F[FULL] - F[k])[0] if k in base else '' if k == FULL else 'so với hệ đầy đủ: ' + fmt(F[k] - F[FULL])[0]))


if __name__ == '__main__':
    main()
