# -*- coding: utf-8 -*-
"""CHẤM VÒNG 1 CỦA GIẢI PHÁP 2 theo tiêu chí G1, G2 chốt trước (docs/GIAI_PHAP_2.txt mục 5). CPU, khoảng 1 phút. KHÔNG đọc file g2_test_* nào.
  python -X utf8 tools/g2_local.py            cần g2_zscsd_*.zip và g2_stance_*.zip trong results/g2_dump/ (hoặc thư mục gốc repo)
  --dump=...  thư mục khác       --thu  nhận file chạy thử (SMOKE): chỉ kiểm code, không phải kết quả

NHỮNG ĐIỂM THIẾT KẾ CHƯA GHI RÕ — CHỐT 2026-12-28, TRƯỚC KHI CHẠY TRÊN GPU:
  (1) N0 × 3 = TB xác suất 3 bản của CÙNG phần. Bản 2 của đối chứng: đưa xác suất đó qua đúng hàm ghép + phiếu của hệ (kể cả quan hệ cùng/khác phe của hệ, có lợi cho đối chứng).
      Mỗi bộ dữ liệu lấy bản có Macro-F1 cao hơn.
  (2) Học trò quyết định bằng argmax. Epoch chọn riêng cho từng lần huấn luyện, chéo 5 phần theo chủ đề dev (phần q dùng epoch tốt nhất trên 4 phần kia).
      Báo kèm: epoch tốt nhất trên cả dev, như baseline đã làm.
  (3) Lần bị sập: dùng bản chạy lại "_lai" nếu có; in ra mọi lần sập. Chạy lại vẫn sập thì vẫn dùng bản chạy lại.
  (4) TB 3 seed rồi mới trừ. CI 95%: bootstrap theo chủ đề, 2000 lần. "TB hai bộ" = trung bình cộng hiệu của 2 bộ.
  (5) G2 phần phụ: (mem − deu) TB hai bộ > 0.

SỬA 2026-12-29, SAU KHI CÓ KẾT QUẢ: chỉ sửa phép tự kiểm "điểm dev khớp nhật ký". Bản cũ so điểm theo bài với nhật ký chấm theo nút nên dừng nhầm ở Stance.
Nay so theo nút (node_sc), ngưỡng 0.5 -> 0.05. Cách tính điểm, tiêu chí, kết luận không đổi. Chi tiết: docs/KET_QUA_G2_VONG1.txt mục 4."""
import contextlib, glob, io, json, os, sys, zipfile
import numpy as np
A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'g2_pretest'))
from common import L, Boot, View, council_oof, macro, right, sig, fmt      # noqa: E402
DS, KINDS, SEEDS = ('zscsd', 'stance'), ('cung', 'mem', 'deu'), dict(zscsd=(1234, 2025, 42), stance=(42, 1234, 2025)); TEN = dict(cung='nhãn cứng', mem='nhãn mềm ngoài chủ đề', deu='làm mượt đều')
soft = lambda o: np.exp(o - np.logaddexp.reduce(o, 1, keepdims=True)); SAP = .9
BASE = {ds: {'SITPCL': [f'sitpcl_dump/sitpcl_dump_{l}_seed{s}.json' for s in (42, 1234, 2025)], 'Stance-base': [f'stbase_dump/stbase_dump_{l}_seed{s}.json' for s in (42, 1234, 2025)], 'LRKF': [f'scd_dump/scd_dump_{v}_seed{s}_p3.json' for s in ss]}
        for ds, l, v, ss in (('zscsd', 'zh', 'zh_LRKFv1', (1234, 2025)), ('stance', 'en', 'en_LRKFunified', (42, 1234, 2025)))}


def load(folders, ds, thu):
    """{tên lần chạy: dict}; tên g2_test_* bị bỏ qua ngay từ tên."""
    out = {}
    for z in sorted({os.path.abspath(f) for d in folders for f in glob.glob(f'{d}/g2_{ds}_*.zip')}):
        with zipfile.ZipFile(z) as f:
            for n in f.namelist():
                if n.startswith(f'g2_{ds}_') and n.endswith('.json'):
                    d = json.loads(f.read(n)); k = n[len(f'g2_{ds}_'):-5]; assert bool(d['smoke']) == thu, f'{z}:{n}: file chạy thử lẫn với file thật'
                    assert d['dataset'] == ds and d['patience'] == 3 and (k not in out or out[k] == d), f'{z}:{n}: hai bản khác nhau'; out[k] = d
    return out


def pick(D, k):
    """Lần chạy k, thay bằng bản chạy lại nếu bị sập."""
    v = [e.get('excess', e['loss']) for e in D[k]['log']]
    if v[-1] > SAP * v[0]:
        print(f'  [SẬP] {k} (seed {D[k]["seed"]}): loss vượt mức thấp nhất {v[0]:.2f} -> {v[-1]:.2f}; ' + ('dùng bản chạy lại' if k + '_lai' in D else 'THIẾU bản chạy lại')); return D[k + '_lai']
    return D[k]


def cross_epoch(P, y, t):
    """P = dự đoán dev của từng epoch. Epoch cho phần q chọn trên 4 phần chủ đề còn lại (cách chia y hệt bt_local.cross_dev)."""
    f = {q: i % 5 for i, q in enumerate(np.random.default_rng(0).permutation(np.unique(t)))}; fo = np.array([f[q] for q in t]); out = np.zeros(len(y), int)
    for q in range(5):
        a = fo != q; out[~a] = max(P, key=lambda p: macro(p[a], y[a]))[~a]
    return out


def node_sc(V, P):
    """Macro-F1 dev theo NÚT (gộp bài trùng, nhãn đa số), y hệt cách notebook ghi nhật ký. Chỉ để đối chiếu; mọi kết quả vẫn chấm theo bài."""
    with contextlib.redirect_stdout(io.StringIO()):
        nd = [n for n in L.D.build_nodes(V.ex, 'dev').values() if n['y'] is not None]
    ix, y = [V.pos[n['idx'][0]] for n in nd], np.array([n['y'] for n in nd]); return [macro(p[ix], y) for p in P]


def g1(ds, D, X, B):
    T = X.T; V = View(T, X.oof, T.fold); S, _ = council_oof(V, T.y, T.fold); old = X.oof['N0', '3L'][0]; ver = [soft(old)]
    for j in (1, 2):
        O = np.full((T.n, 3), np.nan)
        for k in range(5):
            h = pick(D, f'N0_{k}_v{j}')['q']['3L']['held']; ix = np.array([T.pos[i] for i in h['idx'] if i in T.pos]); assert (T.fold[ix] == k).all(); O[ix] = np.array(h['out'], float)[[i in T.pos for i in h['idx']]]
        assert np.isfinite(O).all(), 'thiếu bài ngoài mẫu'; ver.append(soft(O))
    M = np.clip(np.mean(ver, 0), 1e-9, 1); W = View(T, {**X.oof, ('N0', '3L'): (np.log(M), X.oof['N0', '3L'][1])}, T.fold)
    P = {'N0 × 1 (TB 3 bản)': [v.argmax(1) for v in ver], 'N0 × 3, argmax': [M.argmax(1)], 'N0 × 3, qua ghép + phiếu': [council_oof(W, T.y, T.fold, nets=(('e0',), ('d0',)))[0]], 'HỆ (6 mạng + phiếu)': [S]}
    F = {n: np.mean([B.f1(p) for p in v], 0) for n, v in P.items()}; ctl = max(list(P)[1:3], key=lambda n: F[n][0]); s = 'HỆ (6 mạng + phiếu)'
    print(f'\n  V1 — TRAIN NGOÀI MẪU ({T.n} bài, {len(set(T.t))} chủ đề)\n  {"":<30}{"Macro-F1":>9}{"đúng hướng":>12}{"tự mâu thuẫn":>14}   hệ trừ dòng này')
    for n, v in P.items(): print(f'  {n:<30}{F[n][0]:>9.2f}{np.mean([right(p, T.y) for p in v]):>11.1f}%{np.mean([L.contradiction(p, T) for p in v]):>13.1f}%   {fmt(F[s] - F[n])[0] if n != s else "":<24}{"<- đối chứng của G1" if n == ctl else ""}')
    print(f'  Macro-F1 từng bản N0: {", ".join(f"{B.f1(v.argmax(1))[0]:.2f}" for v in ver)}'); return F[s] - F[ctl]


def g2(ds, D, X, B, thu):
    V = X.V; y, t = V.y, V.t; R, R1, EP = {}, {}, {}
    for k in KINDS:
        R[k], R1[k], EP[k] = [], [], []
        for s in SEEDS[ds]:
            d = pick(D, f'S_{k}_s{s}'); P = []
            for e in d['dev']:
                p = np.full(V.n, -1); ok = [i in V.pos for i in e['idx']]; p[[V.pos[i] for i in e['idx'] if i in V.pos]] = np.array(e['out'], float)[ok].argmax(1); assert (p >= 0).all(); P.append(p)
            sc = [macro(p, y) for p in P]; assert thu or max(abs(a - r['3L']) for a, r in zip(node_sc(V, P), d['log'])) < .05, 'điểm dev lệch với nhật ký huấn luyện'
            R[k].append(cross_epoch(P, y, t)); R1[k].append(P[int(np.argmax(sc))]); EP[k].append(int(np.argmax(sc)) + 1)
    F, F1 = ({k: np.mean([B.f1(p) for p in v], 0) for k, v in q.items()} for q in (R, R1))
    print(f'\n  V2 — DEV ({V.n} bài, {len(set(t))} chủ đề), MỘT mạng, TB 3 seed\n  {"":<26}{"Macro-F1":>9}{"± seed":>8}{"đúng hướng":>12}   {"trừ nhãn cứng":<24}| {"epoch chọn trên cả dev":>22}   {"trừ nhãn cứng":<24}epoch')
    for k in KINDS: print(f'  {TEN[k]:<26}{F[k][0]:>9.2f}{np.std([macro(p, y) for p in R[k]]):>8.2f}{np.mean([right(p, y) for p in R[k]]):>11.1f}%   {fmt(F[k] - F["cung"])[0] if k != "cung" else "":<24}| {F1[k][0]:>22.2f}   {fmt(F1[k] - F1["cung"])[0] if k != "cung" else "":<24}{EP[k]}')
    print(f'  nhãn mềm − làm mượt đều: {fmt(F["mem"] - F["deu"])[0]}')
    if not thu:
        out = []
        for n, fs in BASE[ds].items():
            P = []
            for f in fs:
                d = json.load(open(f'{L.ROOT}/results/{f}', encoding='utf-8'))['dev']; assert [int(v['label']) for v in d] == y.tolist(); P.append(np.array([v['P'] for v in d], float).argmax(1))
            b = np.mean([B.f1(p) for p in P], 0); out.append(f'{n} {b[0]:.2f}: {fmt(F1["mem"] - b)[0]}')
        print('  Báo kèm, không phải tiêu chí: nhãn mềm (epoch chọn trên cả dev, như baseline) trừ ' + ' | '.join(out))
    return F['mem'] - F['cung'], F['mem'] - F['deu']


def verdict(R):
    """R = {ds: (hiệu G1, mem − cung, mem − deu)}, mỗi phần tử là [điểm, 2000 bootstrap]."""
    v = [[R[ds][i][0] for ds in DS] for i in range(3)]; tb = [np.mean(q) for q in v]; g = lambda q: f'ZS {q[0]:+.2f}, Stance {q[1]:+.2f}, TB {np.mean(q):+.2f}'
    a = min(v[0]) > 0 and tb[0] >= 1; b = min(v[1]) > 0 and tb[1] >= 1 and tb[2] > 0
    print(f'\n{"#" * 110}\nTIÊU CHÍ (docs/GIAI_PHAP_2.txt mục 5)\n{"#" * 110}\nG1 không chỉ do ghép: {"ĐẠT" if a else "TRƯỢT"}\n   hệ − N0 × 3: {g(v[0])}   (cần cả 2 bộ > 0, TB ≥ +1.0)\nG2 chưng cất có ích: {"ĐẠT" if b else "TRƯỢT"}\n   nhãn mềm − nhãn cứng: {g(v[1])}   (cần cả 2 bộ > 0, TB ≥ +1.0)\n   nhãn mềm − làm mượt đều: {g(v[2])}   (cần TB > 0)')
    print('\nKẾT LUẬN: ' + {(1, 1): 'hệ cuối = một mạng đã chưng cất + phiếu có dấu. Sang vòng 2.', (1, 0): 'hệ cuối = 6 mạng + phiếu có dấu, so với baseline ghép. Sang vòng 2.', (0, 1): 'hệ cuối = một mạng đã chưng cất. Sang vòng 2.',
                             (0, 0): 'mức tăng chủ yếu do ghép mô hình. Viết đúng như vậy, DỪNG hướng này.'}[int(a), int(b)]); return a, b


def main():
    thu = '--thu' in A; f = next((a[7:] for a in A if a.startswith('--dump=')), None); assert all(a == '--thu' or a.startswith('--dump=') for a in A), f'tham số lạ: {A}'; R = {}
    if thu: print('*** CHẠY THỬ: số dưới đây KHÔNG phải kết quả ***')
    for ds in DS:
        D = load([f] if f else [f'{L.ROOT}/results/g2_dump', L.ROOT], ds, thu); need = [f'N0_{k}_v{j}' for j in (1, 2) for k in range(5)] + [f'S_{k}_s{s}' for k in KINDS for s in SEEDS[ds]]; miss = [k for k in need if k not in D]
        print(f'\n{"=" * 110}\n{L.NAME[ds]}\n{"=" * 110}')
        if miss: print(f'  THIẾU {len(miss)}/{len(need)} lần huấn luyện: {miss}'); continue
        X = L.Ladder(ds, L.load_dumps(f'{L.ROOT}/results/bt_dump_sua', ds, False), False)
        if thu: shrink(X, D)
        R[ds] = (g1(ds, D, X, Boot(X.T.y, X.T.t)), *g2(ds, D, X, Boot(X.V.y, X.V.t), thu))
    if len(R) == 2: verdict(R)
    else: print('\nChưa đủ file của cả 2 bộ nên CHƯA kết luận.')


def shrink(X, D):
    """Chỉ cho --thu: thu dữ liệu và dự đoán bậc thang về đúng những bài có trong file chạy thử."""
    kt = {i for k in range(5) for i in D[f'N0_{k}_v1']['q']['3L']['held']['idx']}; kd = set(D['S_cung_s42']['dev'][0]['idx']); T, V = X.T, X.V; mt, mv = np.array([e['idx'] in kt for e in T.ex]), np.array([e['idx'] in kd for e in V.ex])
    X.oof = {k: (o[mt], r[mt]) for k, (o, r) in X.oof.items()}; X.T, X.V = L.Split(X.ds, 'train', kt), L.Split(X.ds, 'dev', kd)


if __name__ == '__main__':
    main()
