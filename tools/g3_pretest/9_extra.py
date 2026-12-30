# -*- coding: utf-8 -*-
"""HỌC TRÒ THẾ HỆ HAI (docs/G2_THE_HE_HAI_THIET_KE.txt), phép thử 9: đếm đúng phần dữ liệu thêm. TRAIN, không dev, không test.
  python -X utf8 tools/g3_pretest/9_extra.py      (khoảng 15 giây)
Stance: lượt mới = (chủ đề, chữ) chưa có nhãn ở bất kỳ cửa sổ hội thoại nào, không phải tiêu đề bài báo, còn ít nhất 3 từ sau khi bỏ @USER và HTTPURL.
ZS: các cách phát biểu khác của cùng nhóm chủ đề; chiều của mỗi cách so với cách đang giữ suy từ nhãn thật trên các bài chung."""
import collections, json, os, sys
import numpy as np
sys.argv = sys.argv[:1]; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R, os.path.join(R, 'g2_pretest')]
from common import *                                               # noqa: E402,F403
C = collections.Counter
for ds in ('zscsd', 'stance'):
    T = L.Split(ds, 'train'); lab = {(e['target'], e['sents'], e['names']) for e in T.ex}; w = lambda s: ' '.join(s.split()); L1 = {(k[0], w(k[1][-1])) for k in lab}
    allp = {}
    for e, k in zip(T.ex, T.fold):
        for j in range(len(e['sents'])): allp[e['target'], e['sents'][:j + 1], e['names'][:j + 1]] = k
    no = [k for k in allp if k not in lab]; dup = [k for k in no if (k[0], w(k[1][-1])) in L1]; new = [k for k in no if (k[0], w(k[1][-1])) not in L1]; bao = [k for k in new if k[1][-1].strip().startswith('[Article Title]')]
    rong = [k for k in new if k not in set(bao) and len([x for x in k[1][-1].split() if x not in ('@USER', 'HTTPURL')]) < 3]; bo = set(bao) | set(rong); dung = [k for k in new if k not in bo]
    print(f'\n### {L.NAME[ds]}: {len(lab)} lượt có nhãn, {len(no)} lượt không nhãn')
    print(f'  không nhãn = {len(dup)} bản lặp của bài đã có nhãn (cửa sổ hội thoại khác) + {len(bao)} tiêu đề bài báo + {len(rong)} gần như rỗng + {len(dung)} LƯỢT MỚI DÙNG ĐƯỢC' + (f' (+{len(dung) / len(lab):.0%}); bài gốc {np.mean([len(k[1]) == 1 for k in dung]):.0%}, trong khi bài có nhãn chỉ {np.mean([len(k[1]) == 1 for k in lab]):.0%} là bài gốc; {len({k[0] for k in dung})}/{len(set(T.t))} chủ đề; theo phần ' + ' '.join(str(sum(allp[k] == f for k in dung)) for f in range(5)) if dung else ''))
    F = L.M.load_split(ds, 'train'); g = L.M.topic_groups(F); keep = {g[t]: t for t in set(T.t)}; Y = collections.defaultdict(dict)
    for e in F: Y[e['target']][e['sents']] = e['y']
    kq, cov, mau = C(), [], []
    for t in Y:
        k = keep[g[t]]
        if t == k: continue
        ch = [(Y[k][s], v) for s, v in Y[t].items() if s in Y[k]]; fa = [(a, b) for a, b in ch if a < 2 and b < 2]; dao = sum(a != b for a, b in fa); kq['đảo chiều' if dao > len(fa) / 2 else 'cùng chiều'] += 1; mau.append(min(dao, len(fa) - dao)); cov.append((len(ch), len(Y[t]), sum((a == 2) != (b == 2) for a, b in ch)))
    nhom = C(sum(g[t] == q for t in Y) for q in keep); c = np.array(cov)
    print(f'  nhóm chủ đề theo số cách phát biểu: {dict(sorted(nhom.items()))}; cách phát biểu bị bỏ: {len(cov)}, so với cách đang giữ: {dict(kq)}')
    print(f'  bài của các cách bị bỏ: {c[:, 1].sum()}, chung hội thoại với cách đang giữ {c[:, 0].sum()}; nhãn trái với chiều của cả nhóm: {sum(mau)}; đổi giữa trung lập và có lập trường: {c[:, 2].sum()}')
    r = json.load(open(f'{L.ROOT}/results/g3_pretest/5_{ds}.json', encoding='utf-8')); print(f'  15 học trò, mỗi học trò {r["phut_hoc_tro"]:.1f} phút: {15 * r["phut_hoc_tro"] / 60:.1f} giờ')
