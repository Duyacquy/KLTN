# -*- coding: utf-8 -*-
"""CHẤM VÒNG 2 CỦA GIẢI PHÁP 2 theo tiêu chí K0, K1, K2 và cổng A chốt trước (docs/G2_VONG2_THIET_KE.txt mục 4). CPU, dưới 1 phút. KHÔNG đọc file dự đoán test nào.
  python -X utf8 tools/v2_local.py      cần v2_<ds>_tro*.zip (đợt A); thêm v2_<ds>_baseline*.zip (đợt B) thì chấm cả K0, K1. Tìm trong results/g2_v2_dump/ và thư mục gốc repo
  --dump=... --soft=...   thư mục khác        --thu   nhận file chạy thử: chỉ kiểm code, không phải kết quả

THAY ĐỔI 2026-12-30 (thiết kế mục 12): BỎ đợt B, K1 chấm trên test bằng tools/v2_chinh.py; ở đây chỉ còn cổng A và K2. Phần K0 và đợt B bên dưới giữ lại nhưng không dùng nữa.

NHỮNG ĐIỂM THIẾT KẾ CHƯA GHI RÕ — CHỐT 2026-12-29, TRƯỚC KHI CHẠY TRÊN GPU:
  (1) Mọi mô hình quyết định bằng argmax. Một "bản" = dự đoán của 5 phần gộp lại; Macro-F1 tính trên toàn bộ bài, TB các bản rồi mới trừ. Baseline có 1 bản.
  (2) Epoch: mỗi lần huấn luyện lấy epoch tốt nhất trên dev, như nhau ở học trò, đối chứng nhãn cứng và baseline.
  (3) Sập ở học trò: loss vượt trên entropy của nhãn học, ở epoch cuối > 90% epoch đầu (như vòng 1). Baseline: loss huấn luyện epoch cuối > 90% epoch đầu. Dùng bản chạy lại "_lai".
  (4) K0 tính trên dev theo bài. Baseline trượt K0 thì script KHÔNG in điểm ngoài mẫu của nó, và K1 chưa được kết luận.
  (5) So với ngưỡng bằng số chưa làm tròn. "Cận dưới" = phân vị 2.5% của 2000 lần bốc chủ đề.
  (6) Holm: p hai phía từ chính 2000 lần bốc đó, p = 2·min(số lần ≤ 0, số lần ≥ 0) + 1 chia 2001 (cộng 1 trước khi nhân 2). Chỉ báo kèm.
  (7) Không qua cổng A thì không chấm đợt B, kể cả khi có file.
  (8) File baseline: v2_<ds>_B_<sitpcl|stbase|lrkf>_<phần>.json, cùng cấu trúc với file học trò; 'hoc' = mọi chủ đề đã học, kể cả các cách phát biểu khác."""
import json, os, sys, warnings
import numpy as np
A = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2_soft as V2                                              # noqa: E402
import g2_local as G                                              # noqa: E402
from common import L, Boot, View, council_oof, macro, right, fmt  # noqa: E402
warnings.filterwarnings('ignore', category=FutureWarning)
DS, BAN = ('zscsd', 'stance'), (0, 1, 2); BASE = dict(sitpcl='SITPCL', stbase='Stanceosaurus baseline', lrkf='LRKF')
K0 = dict(zscsd=dict(sitpcl=38.7, stbase=37.7, lrkf=38.5), stance=dict(sitpcl=53.4, stbase=54.0, lrkf=53.3))


def f3(p, y):
    K = np.zeros((3, 3)); np.add.at(K, (y, p), 1); return 100 * 2 * np.diag(K) / np.maximum(K.sum(0) + K.sum(1), 1)


def control(ds, X):
    """3 bản N0 nhãn cứng ngoài mẫu trên toàn bộ train: [(n, 3)] (bản 0: bậc thang đã sửa; bản 1, 2: vòng 1)."""
    T, D, out = X.T, G.load([f'{L.ROOT}/results/g2_dump', L.ROOT], ds, False), [X.oof['N0', '3L'][0]]
    for j in (1, 2):
        O = np.full((T.n, 3), np.nan)
        for k in range(5):
            h = G.pick(D, f'N0_{k}_v{j}')['q']['3L']['held']; ix = np.array([T.pos[i] for i in h['idx']]); assert (T.fold[ix] == k).all(); O[ix] = np.array(h['out'], float)
        assert np.isfinite(O).all(); out.append(O)
    return out


def gather(T, runs, fo, ten):
    """Gộp dự đoán ngoài mẫu của 5 phần. Từ chối nếu có chủ đề nào của phần đang chấm (kể cả cách phát biểu khác) nằm trong tập học."""
    P = np.full(T.n, -1)
    for k, d in enumerate(runs):
        assert d['fold'] == k and d['hoc'], f'{ten} phần {k}: thiếu danh sách chủ đề đã học'; lo = [t for t in d['hoc'] if fo[t] == k]
        assert not lo, f'RÒ RỈ: {ten} phần {k} đã học {len(lo)} chủ đề của phần đang chấm'
        h = d['q']['3L']['held']; ok = [i in T.pos for i in h['idx']]; ix = np.array([T.pos[i] for i in h['idx'] if i in T.pos]); assert (T.fold[ix] == k).all() and len(set(ix)) == len(ix), f'{ten} phần {k}: lệch cách chia'
        P[ix] = np.array(h['out'], float)[ok].argmax(1)
    assert (P >= 0).all(), f'{ten}: thiếu {(P < 0).sum()} bài ngoài mẫu'; return P


def dev_score(V, d):
    h = d['q']['3L']['dev']; p = np.full(V.n, -1); ok = [i in V.pos for i in h['idx']]; p[[V.pos[i] for i in h['idx'] if i in V.pos]] = np.array(h['out'], float)[ok].argmax(1); assert (p >= 0).all(), 'thiếu bài dev'; return macro(p, V.y)


def table(rows, T, F, ref, ten_ref):
    print(f'  {"":<34}{"Macro-F1":>9}{"ủng hộ":>9}{"phản đối":>9}{"trung lập":>10}{"đúng hướng":>12}   {ten_ref} trừ dòng này')
    for n, P in rows.items():
        c = np.mean([f3(p, T.y) for p in P], 0); print(f'  {n:<34}{F[n][0]:>9.2f}{c[0]:>9.1f}{c[1]:>9.1f}{c[2]:>10.1f}{np.mean([right(p, T.y) for p in P]):>11.1f}%   {fmt(F[ref] - F[n])[0] if n != ref else ""}')


def stage_a(ds, D, soft, X, thu):
    """-> (T, Boot, F của học trò nhãn mềm, mem − cung, mem − deu)"""
    fo, seeds = V2.groups(ds), V2.control_seeds(ds); kt = {i for k in range(5) for i in D[f'S_mem_{k}_v0']['q']['3L']['held']['idx']}; T = L.Split(ds, 'train', kt) if thu else X.T; B = Boot(T.y, T.t); cut = [X.T.pos[e['idx']] for e in T.ex]; P = {}
    for kd in ('mem', 'deu'):
        P[kd] = []
        for j in BAN:
            R = [V2.pick(D, f'S_{kd}_{k}_v{j}') for k in range(5)]
            for k, d in enumerate(R):
                assert d['run'] == f'S_{kd}' and d['ma'] == soft['fold'][str(k)]['ma'], f'S_{kd}_{k}_v{j}: học bằng nhãn mềm khác với file đã qua phép thử rò rỉ'
                assert d['seed'] in (seeds[k][j], seeds[k][j] + 100), f'S_{kd}_{k}_v{j}: seed {d["seed"]} không khớp đối chứng {seeds[k][j]}'
            P[kd].append(gather(T, R, fo, f'S_{kd} bản {j}'))
    P['cung'] = [o[cut].argmax(1) for o in control(ds, X)]; ten = dict(mem='học trò, nhãn mềm (PHƯƠNG PHÁP)', cung='nhãn cứng (N0)', deu='làm mượt đều'); rows = {ten[k]: P[k] for k in ('mem', 'cung', 'deu')}
    F = {n: np.mean([B.f1(p) for p in v], 0) for n, v in rows.items()}; print(f'\n  ĐỢT A — TRAIN NGOÀI MẪU ({T.n} bài, {len(set(T.t))} chủ đề), TB 3 bản'); table(rows, T, F, ten['mem'], 'nhãn mềm')
    print('  từng bản: ' + ' | '.join(f'{k} ' + ', '.join(f'{macro(p, T.y):.2f}' for p in P[k]) for k in P))
    if not thu:
        S = council_oof(View(T, X.oof, T.fold), T.y, T.fold)[0]; print(f'  báo kèm: hệ 6 mạng + phiếu (vòng 1) {macro(S, T.y):.2f}; học trò trừ hệ đó {fmt(F[ten["mem"]] - B.f1(S))[0]}')
    return T, B, F[ten['mem']], F[ten['mem']] - F[ten['cung']], F[ten['mem']] - F[ten['deu']], P['mem']


def stage_b(ds, D, X, T, B, fm, Pm, thu):
    """-> {baseline: học trò − baseline} (None nếu thiếu file hoặc trượt K0)"""
    fo = V2.groups(ds); print(f'\n  ĐỢT B — K0, chỉ nhìn DEV: baseline chạy lại có bị hỏng không?'); V = L.Split(ds, 'dev', set(D['B_lrkf_0']['q']['3L']['dev']['idx'])) if thu and 'B_lrkf_0' in D else X.V; ok, R = {}, {}
    for b, n in BASE.items():
        miss = [k for k in range(5) if f'B_{b}_{k}' not in D]
        if miss: print(f'    {n:<26} THIẾU phần {miss}'); ok[b] = False; continue
        R[b] = [V2.pick(D, f'B_{b}_{k}') for k in range(5)]; s = [dev_score(V, d) for d in R[b]]; ok[b] = np.mean(s) >= K0[ds][b]
        print(f'    {n:<26} TB dev {np.mean(s):.2f} (cần ≥ {K0[ds][b]})   {"HỢP LỆ" if ok[b] else "TRƯỢT K0 -> kiểm code và nhật ký, KHÔNG in điểm ngoài mẫu"}   từng phần: {", ".join(f"{v:.1f}" for v in s)}')
    P = {n: [gather(T, R[b], fo, n)] for b, n in BASE.items() if ok[b]}; F = {n: B.f1(p[0]) for n, p in P.items()}
    if P: print('\n  ĐỢT B — TRAIN NGOÀI MẪU'); table({'học trò, nhãn mềm (PHƯƠNG PHÁP)': Pm, **P}, T, {'học trò, nhãn mềm (PHƯƠNG PHÁP)': fm, **F}, 'học trò, nhãn mềm (PHƯƠNG PHÁP)', 'học trò')
    return {b: (fm - F[n] if ok[b] else None) for b, n in BASE.items()}


# ------------------------------------------------ tiêu chí (hàm thuần, kiểm bằng tools/v2_test.py) ------------------------------------------------
lo = lambda v: np.percentile(v[1:], 2.5)


def k2(mc, md):
    """mc, md = {ds: véc tơ}: mem − cung, mem − deu -> (qua cổng A, đạt K2)"""
    a = all(mc[d][0] > 0 for d in DS); return a, a and np.mean([mc[d][0] for d in DS]) >= 1 and np.mean([md[d][0] for d in DS]) > 0


def k1(E):
    """E = {(ds, baseline): véc tơ} đủ 6 so sánh -> mức kết luận"""
    assert len(E) == 6; d = {k: v[0] for k, v in E.items()}
    if all(v >= 1 for v in d.values()): return 'MẠNH' if all(lo(v) > 0 for v in E.values()) else 'ĐẠT MỤC TIÊU'
    if all(v > 0 for v in d.values()): return 'NHỈNH HƠN'
    return 'MỘT BỘ' if sum(all(d[s, b] > 0 for b in BASE) for s in DS) == 1 else 'KHÔNG ĐẠT'


def holm(E):
    """{khoá: p đã hiệu chỉnh Holm}"""
    p = {k: min(1., 2 * (min((v[1:] <= 0).sum(), (v[1:] >= 0).sum()) + 1) / len(v)) for k, v in E.items()}; out, hi = {}, 0.
    for i, k in enumerate(sorted(p, key=p.get)): hi = max(hi, min(1., (len(p) - i) * p[k])); out[k] = hi
    return out


def conclude_a(mc, md):
    a, b = k2(mc, md); g = lambda q: ', '.join(f'{L.NAME[d]} {fmt(q[d])[0]}' for d in DS) + f', TB {np.mean([q[d][0] for d in DS]):+.2f}'; bar = '#' * 110
    print(f'\n{bar}\nCỔNG A và K2 (docs/G2_VONG2_THIET_KE.txt mục 4)\n{bar}\nnhãn mềm − nhãn cứng: {g(mc)}\nnhãn mềm − làm mượt đều: {g(md)}')
    print(f'CỔNG A: {"QUA -> được mở test (tools/v2_chinh.py)" if a else "KHÔNG QUA -> DỪNG, không mở test"}   (cần nhãn mềm − nhãn cứng > 0 ở cả 2 bộ)\nK2 chưng cất có ích: {"ĐẠT" if b else "TRƯỢT"}   (cần thêm TB hai bộ ≥ +1.0, và TB so với làm mượt đều > 0)')
    if not a: print('ĐƯỢC VIẾT: "lợi ích trên dev không lặp lại trên tập lớn hơn"')
    return a, b


def conclude_b(E):
    m, p, bar = k1(E), holm(E), '#' * 110; T2 = lambda v: 'cải thiện' if lo(v) > 0 else 'nhỉnh hơn, chưa chắc chắn' if v[0] > 0 else 'KHÔNG hơn'; ten = lambda k: f'{L.NAME[k[0]]} / {BASE[k[1]]}'
    print(f'\n{bar}\nK1, CÂU HỎI CHÍNH: học trò hơn cả 3 baseline trên chủ đề chưa thấy, ở cả 2 bộ không?\n{bar}')
    for k, v in E.items(): print(f'  {ten(k):<42}{fmt(v)[0]:<26}{T2(v):<28}p Holm {p[k]:.3f}')
    y = ', '.join(ten(k) for k in E if lo(E[k]) > 0) or 'không so sánh nào'; one = [d for d in DS if all(E[d, b][0] > 0 for b in BASE)]
    cau = {'MẠNH': 'cải thiện so với cả ba baseline trên cả hai bộ dữ liệu', 'ĐẠT MỤC TIÊU': f'cao hơn cả ba baseline trên cả hai bộ; có ý nghĩa thống kê ở: {y}', 'NHỈNH HƠN': f'nhỉnh hơn cả ba baseline trên cả hai bộ, mức tăng nhỏ; có ý nghĩa thống kê ở: {y}',
           'MỘT BỘ': f'cao hơn ở {L.NAME[one[0]] if one else ""}; ở {L.NAME[next((d for d in DS if d not in one), DS[0])]} thì không', 'KHÔNG ĐẠT': 'chưa vượt được baseline'}[m]
    print(f'\nKẾT LUẬN K1: {m}\nĐƯỢC VIẾT: "{cau}"\nCòn có ý nghĩa sau hiệu chỉnh Holm: {", ".join(ten(k) for k in E if p[k] < .05 and E[k][0] > 0) or "không so sánh nào"}'); return m


def main():
    opt = {a.split('=')[0]: a.split('=', 1)[-1] for a in A}; assert set(opt) <= {'--dump', '--soft', '--thu'}, f'tham số lạ: {A}'; thu = '--thu' in opt; fd = [opt['--dump']] if '--dump' in opt else [f'{L.ROOT}/results/g2_v2_dump', L.ROOT]; mc, md, keep, E = {}, {}, {}, {}
    if thu: print('*** CHẠY THỬ: số dưới đây KHÔNG phải kết quả ***')
    for ds in DS:
        D = V2.read(fd, f'v2_{ds}_', thu); need = [f'S_{kd}_{k}_v{j}' for kd in ('mem', 'deu') for k in range(5) for j in BAN]; miss = [n for n in need if n not in D]; print(f'\n{"=" * 110}\n{L.NAME[ds]}\n{"=" * 110}')
        if miss: print(f'  THIẾU {len(miss)}/30 học trò: {miss[:6]}{"…" if len(miss) > 6 else ""}'); continue
        soft = json.load(open(f'{opt.get("--soft", L.ROOT + "/results/g2_v2_soft")}/soft_{ds}.json', encoding='utf-8')); assert bool(soft['smoke']) == thu
        X = L.Ladder(ds, L.load_dumps(f'{L.ROOT}/results/bt_dump_sua', ds, False), False); T, B, fm, mc[ds], md[ds], Pm = stage_a(ds, D, soft, X, thu); keep[ds] = D, X, T, B, fm, Pm
    if len(mc) < 2: print('\nChưa đủ file của cả 2 bộ nên CHƯA kết luận.'); return
    a, _ = conclude_a(mc, md); has = any(k.startswith('B_') for ds in DS for k in keep[ds][0])
    if not a or not has: print('' if a else 'Không chấm đợt B.'); return
    for ds in DS:
        D, X, T, B, fm, Pm = keep[ds]; print(f'\n{"=" * 110}\n{L.NAME[ds]}\n{"=" * 110}'); E.update({(ds, b): v for b, v in stage_b(ds, D, X, T, B, fm, Pm, thu).items()})
    if any(v is None for v in E.values()): print('\nThiếu file hoặc có baseline trượt K0 nên CHƯA kết luận K1.'); return
    conclude_b(E)


if __name__ == '__main__':
    main()
