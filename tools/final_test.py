# -*- coding: utf-8 -*-
"""CHẤM HỆ CUỐI E - O - R TRÊN TEST. Hệ, tham số, tiêu chí T1 - T4 chốt trước: docs/DONG_BANG_HE.txt. CPU, khoảng 1 phút mỗi dataset.
  python -X utf8 tools/final_test.py --thu         chạy thử: DEV đóng vai test (kiểm code, không phải kết quả). Không đọc test.
  python -X utf8 tools/final_test.py --dong-bang   chọn tham số trên dev, ghi results/final/dong_bang.json kèm mã SHA-256 của mọi file đầu vào và code
  python -X utf8 tools/final_test.py --kiem        kiểm mọi file còn đúng như lúc đóng băng, và dựng thử dữ liệu test (khớp thứ tự, đủ bài). KHÔNG tính, không in điểm nào
  python -X utf8 tools/final_test.py --mo-test     MỞ TEST. Từ chối nếu chưa đóng băng hoặc có file nào đã đổi.

HỆ (y hệt tools/gp_dev.py):
  E  M1 v2 'ctx-all', 3 seed.   R  M2 'pair+ctx', 3 seed.   O  w1·[M4 'bai', mô hình phần 0-2] + w2·[điền khuyết của PLM gốc], mỗi nguồn trừ TB chủ đề.
  Bản thứ i = seed thứ i của E, seed thứ i của R, mô hình phần i của O. Số báo cáo = TB 3 bản, KHÔNG gộp phiếu.
  w1, w2 và độ lệch chuẩn của 2 nguồn: từ TRAIN NGOÀI MẪU. Độ lệch chuẩn của O sau khi trộn: từ dev. (a, c, k, τ): TB Macro-F1 3 bản trên TOÀN BỘ dev.
  Trên test chỉ có một phép tính nhìn cả chủ đề: trừ TB điểm của các bài cùng chủ đề (không dùng nhãn).
"""
import hashlib
import json
import os
import sys
import zipfile
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE).replace('\\', '/'); sys.path[:0] = [HERE, os.path.join(HERE, 'nbgen')]
MODE = sys.argv[1:]; sys.argv = sys.argv[:1]
import bt_local as L                                             # noqa: E402
from bt_local import Boot, fmt, bp, center, graph, macro         # noqa: E402

M, DS, NAME, TAU = L.M, L.DS, L.NAME, L.TAU
S1, SU, S0 = L.S1, [(a, 0, k) for a in (.25, 1.) for k in (1, 100)], L.S0
N_FLIP = 300; FREEZE = f'{ROOT}/results/final/dong_bang.json'
LG = dict(zscsd='zh', stance='en')
BASE = {ds: {'SITPCL': [f'results/sitpcl_dump/sitpcl_dump_{l}_seed{s}.json' for s in (42, 1234, 2025)],
             'Stance-base': [f'results/stbase_dump/stbase_dump_{l}_seed{s}.json' for s in (42, 1234, 2025)],
             'LRKF': [f'results/scd_dump/scd_dump_{v}_seed{s}_p3.json' for s in ss]}
        for ds, l, v, ss in (('zscsd', 'zh', 'zh_LRKFv1', (1234, 2025)), ('stance', 'en', 'en_LRKFunified', (42, 1234, 2025)))}
RAW = dict(zscsd='data/ZS-CSD/{}_data.json', stance='data/Stanceosaurus_reconstructed_dialogues/{}_conversations.json')
FULL = 'E - O - R'; ABL = {'E': 'E thay bằng SITPCL', 'R': 'bỏ R (giữ cùng người = cùng phe)', 'Suy luận chung': 'bỏ R và cùng người (từng bài riêng)', 'O': 'O có hướng ngẫu nhiên theo chủ đề'}
EXTRA = ['O chỉ có phần huấn luyện', 'O chỉ có kiến thức sẵn']
J = lambda f: json.load(open(f'{ROOT}/{f}', encoding='utf-8'))


def inputs():
    f = [RAW[ds].format(sp) for ds in DS for sp in ('train', 'dev', 'test')] + [x for ds in DS for v in BASE[ds].values() for x in v]
    for ds in DS:
        f += [f'results/m1v2_dump/m1v2_dump_{ds}.json', f'results/m2_dump/m2_dump_{ds}.json', f'results/m4_dump/m4_dump_{ds}_bai.json', f'results/m4_dump/m4_test_{ds}_bai.json', f'results/bt_dump_sua/bt_{ds}_A.zip']
        f += [f'results/m4_dump/m4_base_{ds}.json'] + [f'results/gp_dump/cloze_{sp}_{ds}.json' for sp in ('dev', 'test')]
    return f + ['tools/final_test.py', 'tools/bt_local.py', 'tools/m4_local.py', 'tools/m1_hc_test.py', 'tools/nbgen/m4_data.py', 'tools/nbgen/bt_data.py']


def sha(f):
    b = open(f'{ROOT}/{f}', 'rb').read(); return hashlib.sha256(b if f.endswith('.zip') else b.replace(b'\r\n', b'\n')).hexdigest()


# ------------------------------------------------ nguồn điểm ------------------------------------------------
def weights(ds):
    """w1, w2, sd1, sd2 từ train ngoài mẫu. Giữ nguyên cách tính của gp_dev.weights (trên bài có lập trường, 1 dòng = 1 chủ đề)."""
    tr = M.pick_phrasing(M.load_split(ds, 'train')); b = J(f'results/m4_dump/m4_base_{ds}.json')['train']; pos = {e['idx']: i for i, e in enumerate(tr)}; k = [pos[i] for i in b['idx']]
    t = np.array([tr[i]['target'] for i in k]); s = np.array([1 - 2 * tr[i]['y'] for i in k]); a, c = center(np.array(J(f'results/m4_dump/m4_dump_{ds}_bai.json')['train']['g'])[k], t), center(b['dien_khuyet'], t)
    sa, sc = a.std(), c.std(); X = np.stack([a / sa, c / sc], 1); D = []
    for q in np.unique(t):
        p, n = (t == q) & (s > 0), (t == q) & (s < 0)
        if min(p.sum(), n.sum()) > 1:
            D.append(X[p].mean(0) - X[n].mean(0))
    D = np.stack(D); w = LogisticRegression(C=1., fit_intercept=False).fit(np.r_[D, -D], np.r_[np.ones(len(D)), np.zeros(len(D))]).coef_[0]
    return [float(v) for v in (*np.maximum(w, 0), sa, sc)]


class Data:
    """Mọi điểm số của 1 tập (dev hoặc test): E, O (2 nguồn), R, đồ thị, baseline, N0."""
    def __init__(self, ds, sp, W):
        self.ds, self.sp = ds, sp; S = self.S = L.Split(ds, sp); n = S.n; m1, m2 = J(f'results/m1v2_dump/m1v2_dump_{ds}.json'), J(f'results/m2_dump/m2_dump_{ds}.json')
        assert [e['idx'] for e in S.ex] == list(range(n)) and m2['best_variant'] == 'pair+ctx' and len(m1['seeds']) == len(m2['seeds']) == 3
        ix = np.array([r['idx'] for r in m1['meta'][sp]]); assert sorted(ix) == list(range(n)); self.E = []
        for s in m1['seeds']:
            p = np.zeros(n); p[ix] = m1['prob'][f'ctx-all|{s}'][sp]; self.E.append(p)
        jx = np.array([r['idx'] for r in m2['meta'][sp]]); on = np.zeros(n, bool); on[jx] = True; self.Rp = []; self.G = []; need = (S.V >= 0) & (S.V != S.U); assert not (need & ~on).any(), 'M2 thiếu cặp'
        for s in m2['seeds']:
            p = np.full(n, np.nan); p[jx] = m2['prob'][f'pair+ctx|{s}'][sp]; self.Rp.append(p); self.G.append(graph(S, p, on))
        m4 = J(f'results/m4_dump/m4_dump_{ds}_bai.json')['dev'] if sp == 'dev' else J(f'results/m4_dump/m4_test_{ds}_bai.json')['test']; assert m4['idx'] == list(range(n))
        w1, w2, sa, sc = W; A = [center(g, S.t) / sa for g in m4['g'][:3]]; C = center(S.cz, S.t) / sc
        self.O = {FULL: [w1 * a + w2 * C for a in A], EXTRA[0]: A, EXTRA[1]: [C] * 3}
        self.base = {}
        for k, fs in BASE[ds].items():
            P = []
            for f in fs:
                d = J(f)[sp]; assert [v['label'] for v in d] == list(S.y) and [v['target'] for v in d] == list(S.t), f; P.append(np.array([v['P'] for v in d], float))
            self.base[k] = P
        self.n0 = []
        with zipfile.ZipFile(f'{ROOT}/results/bt_dump_sua/bt_{ds}_A.zip') as z:
            for k in range(5):
                h = json.loads(z.read(f'bt_{ds}_N0_{k}.json'))['q']['3L']['dev'] if sp == 'dev' else json.loads(z.read(f'bt_test_{ds}_N0_{k}.json'))['q']['3L']['test']
                assert sorted(h['idx']) == list(range(n)); self.n0.append(np.array(h['out'], float)[np.argsort(h['idx'])].argmax(1))

    def systems(self):
        """{tên: (E, O chưa chuẩn hoá, lưới tham số)}"""
        sit = [1 - P[:, 2] for P in self.base['SITPCL']]
        return {FULL: (self.E, self.O[FULL], S1), ABL['E']: (sit, self.O[FULL], S1), ABL['R']: (self.E, self.O[FULL], SU), ABL['Suy luận chung']: (self.E, self.O[FULL], S0), **{k: (self.E, self.O[k], S1) for k in EXTRA}}


def decode(D, E, O, sd, par, flip=None):
    a, c, k, t = par; out = []
    for p, o, s, G in zip(E, O, sd, D.G):
        ev = o / s * (1 if flip is None else flip); H = bp(np.bincount(D.S.U, a * p * ev, minlength=D.S.nu), c, G)[D.S.U] if k else 0
        out.append(np.where(p < t, 2, np.where(a * ev + k * H >= 0, 0, 1)))
    return out


def grid(D, E, O, sd, g):
    return {(a, c, k, t): p for a, c, k in g for t, p in _taus(D, E, O, sd, a, c, k)}


def _taus(D, E, O, sd, a, c, k):
    s = []
    for p, o, q, G in zip(E, O, sd, D.G):
        ev = o / q; H = bp(np.bincount(D.S.U, a * p * ev, minlength=D.S.nu), c, G)[D.S.U] if k else 0; s.append(np.where(a * ev + k * H >= 0, 0, 1))
    return [(t, [np.where(p < t, 2, v) for p, v in zip(E, s)]) for t in TAU]


def fit(ds):
    """Mọi thứ được phép học: từ train ngoài mẫu và dev."""
    W = weights(ds); D = Data(ds, 'dev', W); out = dict(w1=W[0], w2=W[1], sd1=W[2], sd2=W[3], he={}); cv = {}
    for n, (E, O, g) in D.systems().items():
        sd = [float(o.std()) or 1. for o in O]; P = grid(D, E, O, sd, g); b = max(P, key=lambda h: np.mean([macro(v, D.S.y) for v in P[h]]))
        out['he'][n] = dict(tham_so=list(b), sd_dev=sd, dev=round(float(np.mean([macro(v, D.S.y) for v in P[b]])), 2)); cv[n] = L.cross_dev(P, D.S.y, D.S.t)
    return out, D, cv


# ------------------------------------------------ báo cáo ------------------------------------------------
def report(ds, D, fz):
    S = D.S; y = S.y; B = Boot(y, S.t); P = {k: [p.argmax(1) for p in v] for k, v in D.base.items()}; P['N0'] = D.n0; T = {}
    for n, (E, O, _) in D.systems().items():
        h = fz['he'][n]; P[n] = decode(D, E, O, h['sd_dev'], h['tham_so'])
    F = {k: np.mean([B.f1(p) for p in v], 0) for k, v in P.items()}
    rng = np.random.default_rng(0); ti = S.ti; h = fz['he'][FULL]; fl = []                   # 'bỏ O': đảo dấu hướng ngẫu nhiên theo từng chủ đề, tham số giữ nguyên
    for _ in range(N_FLIP):
        fl.append(np.mean([B.f1(p) for p in decode(D, D.E, D.O[FULL], h['sd_dev'], h['tham_so'], rng.choice([-1., 1.], ti.max() + 1)[ti])], 0))
    F[ABL['O']] = np.mean(fl, 0); r0 = np.array([f[0] for f in fl])
    f3 = lambda p: np.array([200 * ((p == c) & (y == c)).sum() / max((p == c).sum() + (y == c).sum(), 1) for c in range(3)])
    print(f'\n{"=" * 112}\n{NAME[ds]} — {D.sp.upper()}: {S.n} bài, {len(set(S.t))} chủ đề | w huấn luyện {fz["w1"]:.2f}, kiến thức sẵn {fz["w2"]:.2f} | (a, c, k, τ) = {tuple(h["tham_so"])}\n{"=" * 112}')
    print(f'  {"":<38}{"Macro-F1 (TB ± ĐLC)":>21}{"ủng hộ / phản đối / trung lập":>32}{"đúng hướng":>12}')
    for k in list(D.base) + ['N0', FULL]:
        v = [macro(p, y) for p in P[k]]; q = np.mean([f3(p) for p in P[k]], 0); print(f'  {k:<38}{np.mean(v):>13.2f} ± {np.std(v):4.2f}{" / ".join(f"{x:.1f}" for x in q):>33}{np.mean([L.right(p, S) for p in P[k]]):>11.1f}%')
    print('\n  Hiệu Macro-F1, CI 95% bootstrap theo chủ đề:')
    for k in list(D.base) + ['N0']:
        d = F[FULL] - F[k]; s, lo = fmt(d); T[k] = (d[0], lo, np.percentile(d[1:], 97.5)); print(f'    {FULL} − {k:<14}{s}')
    print('\n  Bỏ từng module (hiệu so với hệ đầy đủ; âm = bỏ đi thì kém hơn):')
    for m, k in ABL.items():
        d = F[k] - F[FULL]; s, lo = fmt(d); T['bỏ ' + m] = (d[0], lo, np.percentile(d[1:], 97.5)); print(f'    {m:<16}{k:<40}{F[k][0]:>6.2f}   {s}')
    for k in EXTRA:
        print(f'    {"(báo kèm)":<16}{k:<40}{F[k][0]:>6.2f}   {fmt(F[k] - F[FULL])[0]}')
    print(f'    Hướng ngẫu nhiên {N_FLIP} lần: TB {r0.mean():.2f} ± {r0.std():.2f}; tỉ lệ ≥ hệ thật {100 * (r0 >= F[FULL][0]).mean():.1f}%')
    m = S.rel >= 0; hit = [M.topic_hits(o, S.ex) for o in D.O[FULL]]; au = lambda a, b: 100 * roc_auc_score(a, b)
    print(f'\n  Thước đo riêng: E, AUC có lập trường {np.mean([au(y < 2, p) for p in D.E]):.1f} | R, AUC quan hệ {np.mean([au(S.rel[m], p[m]) for p in D.Rp]):.1f} ({m.sum()} cặp) | O, chủ đề đúng hướng {" ".join(str(sum(x.values())) for x in hit)} / {len(hit[0])}')
    al = np.all([F[FULL] - F[k] > 0 for k in D.base], 0)[1:]; print(f'  Tỉ lệ bootstrap mà hệ hơn CẢ 3 baseline cùng lúc: {100 * al.mean():.0f}%')
    return T


def verdict(R):
    print(f'\n{"#" * 112}\nTIÊU CHÍ T1 - T4 (docs/DONG_BANG_HE.txt mục 4)\n{"#" * 112}'); b3 = list(BASE['zscsd'])
    t1 = {ds: all(R[ds][k][0] > 0 for k in b3) for ds in DS}; st = {ds: all(R[ds][k][1] > 0 for k in b3) for ds in DS}
    print(f'\nT1 hơn cả 3 baseline ở cả 2 bộ (hiệu TB > 0): {"ĐẠT" if all(t1.values()) else "TRƯỢT"}   ' + ', '.join(f'{NAME[d]}: {"có" if t1[d] else "KHÔNG"}' for d in DS))
    print('\nT2 câu được phép viết cho từng so sánh:')
    say = lambda v: 'CẢI THIỆN' if v[1] > 0 else 'KÉM HƠN RÕ' if v[2] < 0 else 'nhỉnh hơn, chưa chắc chắn' if v[0] > 0 else 'không hơn'
    [print(f'   {NAME[d]:<14}so với {k:<13}{R[d][k][0]:+.2f} [{R[d][k][1]:+.2f}, {R[d][k][2]:+.2f}]  -> {say(R[d][k])}') for d in DS for k in b3]
    print('\nT3 module nào được nhận là có đóng góp (bỏ đi thì giảm ở cả 2 bộ, và không bộ nào chứng tỏ module gây hại):')
    for m in ABL:
        v = [R[d]['bỏ ' + m] for d in DS]; ok = all(x[0] < 0 for x in v) and not any(x[1] > 0 for x in v); print(f'   {m:<16}{"ĐƯỢC" if ok else "KHÔNG"}   ' + ', '.join(f'{NAME[d]} {x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]' for d, x in zip(DS, v)))
    print('\nT4 so với mốc đơn giản N0:'); [print(f'   {NAME[d]:<14}{R[d]["N0"][0]:+.2f} [{R[d]["N0"][1]:+.2f}, {R[d]["N0"][2]:+.2f}]  -> {say(R[d]["N0"])}') for d in DS]
    print(f'\nKẾT LUẬN CHUNG: {"MẠNH" if all(st.values()) else "VỪA" if all(t1.values()) else "MỘT BỘ" if any(t1.values()) else "KHÔNG ĐẠT"}')


def check():
    assert os.path.exists(FREEZE), 'chưa đóng băng: chạy --dong-bang trước'
    z = json.load(open(FREEZE, encoding='utf-8')); bad = [f for f, h in z['sha256'].items() if not os.path.exists(f'{ROOT}/{f}') or sha(f) != h]
    assert not bad and set(z['sha256']) == set(inputs()), f'KHÁC lúc đóng băng, từ chối: {bad}'
    return z


def main():
    assert len(MODE) == 1 and MODE[0] in ('--thu', '--dong-bang', '--kiem', '--mo-test'), __doc__
    if MODE[0] == '--dong-bang':
        assert not os.path.exists(FREEZE), f'{FREEZE} đã có: không đóng băng lại'
        z = dict(he={ds: fit(ds)[0] for ds in DS}, sha256={f: sha(f) for f in inputs()}); os.makedirs(os.path.dirname(FREEZE), exist_ok=True)
        json.dump(z, open(FREEZE, 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print(f'đã đóng băng {len(z["sha256"])} file -> {FREEZE}'); [print(NAME[d], json.dumps(v, ensure_ascii=False)) for d, v in z['he'].items()]; return
    if MODE[0] == '--kiem':
        z = check(); print(f'{len(z["sha256"])} file: đúng như lúc đóng băng')
        for ds in DS:
            fz = z['he'][ds]; D = Data(ds, 'test', (fz['w1'], fz['w2'], fz['sd1'], fz['sd2'])); n = sum(len(decode(D, E, O, fz['he'][k]['sd_dev'], fz['he'][k]['tham_so'])) for k, (E, O, _) in D.systems().items())
            print(f'  {NAME[ds]}: dựng được dữ liệu test, {D.S.n} bài, {len(set(D.S.t))} chủ đề, {n} dự đoán của {len(fz["he"])} hệ. Không tính điểm.')
        return
    R = {}
    if MODE[0] == '--thu':
        print('*** CHẠY THỬ: dev đóng vai test, tham số chọn trên chính dev -> số bị LẠC QUAN, không phải kết quả ***')
        for ds in DS:
            fz, D, cv = fit(ds); got = {k: round(float(np.mean([macro(p, D.S.y) for p in v])), 2) for k, v in cv.items()}; print(f'\n[{ds}] dev chọn chéo, để đối chiếu với results/gp_dev_output.txt: {got}'); R[ds] = report(ds, D, fz)
    else:
        z = check(); print('Mọi file đúng như lúc đóng băng. MỞ TEST.')
        for ds in DS:
            fz = z['he'][ds]; R[ds] = report(ds, Data(ds, 'test', (fz['w1'], fz['w2'], fz['sd1'], fz['sd2'])), fz)
    verdict(R)


if __name__ == '__main__':
    main()
