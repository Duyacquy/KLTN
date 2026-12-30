# -*- coding: utf-8 -*-
"""CẢI TIẾN CÔNG BẰNG, phép thử 7. TRAIN NGOÀI MẪU, không đọc test. Dev chỉ dùng để kiểm hướng của thầy ở (b).
  python -X utf8 tools/g3_pretest/7_unlabelled.py lua|huong   (hai phần độc lập, mỗi phần dưới 30 giây)
lua    (a) lượt KHÔNG NHÃN ở Stanceosaurus: có phải rác không, giống bài có nhãn không, có trùng giữa các phần không; ZS: bản gương thêm được gì
huong  (b) phần "phe nào?" mà thầy hơn học trò ở ZS có thật không: hệ số của bộ ghép, và cùng phép đo trên dev"""
import collections, os, random, sys
import numpy as np
part = sys.argv[1]; sys.argv = sys.argv[:1]; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R, os.path.join(R, 'g2_pretest')]
from common import *                                               # noqa: E402,F403
np.seterr(invalid='ignore'); pc = lambda v: ' / '.join(f'{x:.0f}' for x in np.percentile(v, [10, 50, 90]))
if part == 'lua':
    T = L.Split('stance', 'train'); lab, allp, chd = {}, {}, collections.Counter()
    for e, k, yy in zip(T.ex, T.fold, T.y): lab[e['target'], e['sents'], e['names']] = yy
    for e, k in zip(T.ex, T.fold):
        for j in range(len(e['sents'])): allp[e['target'], e['sents'][:j + 1], e['names'][:j + 1]] = k
    for key in allp:
        if len(key[1]) > 1: chd[key[0], key[1][:-1], key[2][:-1]] += 1
    no = [k for k in allp if k not in lab]; tx = lambda ks: [k[1][-1] for k in ks]; ln = lambda ks: [len(s.split()) for s in tx(ks)]
    print(f'### Stanceosaurus train: {len(lab)} lượt có nhãn, {len(no)} lượt không nhãn, {len(set(k[0] for k in no))}/{len(set(T.t))} chủ đề có lượt không nhãn')
    for n, ks in (('có nhãn', list(lab)), ('không nhãn', no)):
        s = tx(ks); d = np.array([len(k[1]) for k in ks]); print(f'  {n:<11} số từ 10/50/90%: {pc(ln(ks))} | rỗng hoặc dưới 3 từ {np.mean([len(x.split()) < 3 for x in s]):.1%} | bài gốc {np.mean(d == 1):.0%}, trả lời thẳng {np.mean(d == 2):.0%}, sâu hơn {np.mean(d > 2):.0%} | văn bản khác nhau {len(set(s))}')
    c = collections.Counter(tx(no)); print('  văn bản không nhãn lặp nhiều nhất:', [(n, t[:60]) for t, n in c.most_common(6)])
    par = [k for k in no if any((k[0], q[1], q[2]) == k for q in ())]; pl = np.mean([chd[k] > 0 for k in no]); print(f'  lượt không nhãn có ít nhất một câu trả lời trong file: {pl:.0%}; số chủ đề mỗi lượt không nhãn trên lượt có nhãn, 10/50/90%: ' + ' / '.join(f'{x:.1f}' for x in np.percentile([sum(1 for k in no if k[0] == t) / max(1, sum(1 for k in lab if k[0] == t)) for t in set(T.t)], [10, 50, 90])))
    nm = lambda k: (k[0], ' '.join(k[1][-1].split())); L1 = {nm(k) for k in lab}; new = {nm(k) for k in no} - L1; rac = {x for x in new if len([w for w in x[1].split() if w not in ('@USER', 'HTTPURL')]) < 3}; tit = {x for x in new - rac if x[1].startswith('[Article Title]')}
    print(f'  THẬT SỰ MỚI (chủ đề + chữ chưa có nhãn ở đâu cả): {len(new)}, trong đó gần như rỗng {len(rac)}, có tiêu đề bài báo {len(tit)}; so với {len(L1)} cặp chủ đề + chữ có nhãn: +{(len(new) - len(rac)) / len(L1):.0%}')
    f = collections.defaultdict(set); [f[k[1]].add(v) for k, v in allp.items()]; print(f'  chuỗi hội thoại xuất hiện ở ≥ 2 phần: {sum(len(v) > 1 for v in f.values())}/{len(f)}')
    lt = set(tx(lab)); print(f'  lượt không nhãn trùng chữ với một lượt có nhãn: {np.mean([t in lt for t in tx(no)]):.1%}'); random.seed(1); print('  ví dụ:'); [print('    -', repr(k[0][:60]), '|', len(k[1]), '|', repr(k[1][-1][:130])) for k in random.sample(no, 8)]
    for sp in ('dev',):
        ex = L.M.load_split('stance', sp); print('  khoá của một bài trong dữ liệu gốc:', list(ex[0]))
    F = L.M.load_split('zscsd', 'train'); g = L.M.topic_groups(F); keep = {(e['target'], e['sents']) for e in L.M.pick_phrasing(F)}; K = {(g[t], s): None for t, s in keep}; by = collections.defaultdict(dict)
    for e in F: by[g[e['target']], e['sents']][e['target']] = e['y']
    m = [v for v in by.values() if len(v) > 1]; ty = collections.Counter(('giữ nguyên' if len(set(v.values())) == 1 else 'đảo ủng hộ - phản đối' if set(v.values()) == {0, 1} else 'khác') + (' (trung lập)' if set(v.values()) == {2} else '') for v in m); print(f'### ZS-CSD train: {len(F)} bài gốc, giữ {len(L.M.pick_phrasing(F))}; {len(m)} chuỗi có ≥ 2 cách phát biểu, nhãn: {dict(ty)}')
else:
    import v2_soft as S2, v2_local as V2L, v2_chinh as C           # noqa: E402
    from sklearn.metrics import roc_auc_score as AUC               # noqa: E402
    for ds in ('zscsd', 'stance'):
        X = L.Ladder(ds, L.load_dumps(f'{L.ROOT}/results/bt_dump_sua', ds, False), False); T, VD = X.T, X.V; V = View(T, X.oof, T.fold); C_ = lambda v, ks: np.stack([v.z[i] for i in ks], 1); W = []
        for k in range(5): a, b, t = fit(C_(V, NET6[0]), C_(V, NET6[1]), T.y, T.fold != k); W.append(b.coef_[0])
        print(f'\n### {L.NAME[ds]}: hệ số "phe nào?" của bộ ghép ở 5 phần\n  ' + ' | '.join(f'{n}: ' + ' '.join(f'{w:+.2f}' for w in c) for n, c in zip(('N0', 'N1D', 'N2D', 'N3D'), np.array(W).T)))
        fa = T.y < 2; print('  AUC "phe nào?" ngoài mẫu từng mạng: ' + ', '.join(f'{n} {100 * AUC(T.y[fa] == 0, V.z[c][fa]):.1f}' for n, c in zip(('N0', 'N1D', 'N2D', 'N3D'), NET6[1])))
        m = VD.y < 2; f = lambda v: AUC(VD.y[m] == 0, v[m]) * 100                     # 5 mạng bậc thang, dev là chủ đề không mạng nào thấy
        for q in ('N0', 'N1D', 'N2D', 'N3D'):
            o = [np.asarray(v[0], float) for v in X.dev[q, '3L' if q == 'N0' else 'O']]; d = [x[:, 0] - x[:, 1] if q == 'N0' else x[:, 0] for x in o]; print(f'  dev {q}: từng mạng ' + ' '.join(f'{f(x):.1f}' for x in d) + f' | TB 5 mạng {f(np.mean([x / x.std() for x in d], 0)):.1f}')
        fo = T.fold; S = {n: V.z[c] for n, c in zip(('N0', 'N1D', 'N2D', 'N3D'), NET6[1])}; B = Boot(T.y, T.t); full = B.f1(council_oof(V, T.y, fo)[0])
        for n, nets in (('bỏ N2D', ('d0', 'o1', 'o3')), ('chỉ N0', ('d0',))): print(f'  thầy {n}: F1 trừ thầy đầy đủ {fmt(B.f1(council_oof(V, T.y, fo, nets=(NET6[0], nets))[0]) - full)[0]}')
