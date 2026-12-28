# -*- coding: utf-8 -*-
"""LỖI CHUNG CỦA CÁC MÔ HÌNH ĐÃ CHẠY — chỉ DEV, không đọc test. Cơ sở cho giải pháp mới (docs/GIAI_PHAP_MOI.txt).
Mỗi số = TB các seed của từng mô hình: SITPCL (42/1234/2025), Stanceosaurus baseline (42/1234/2025), LRKF (ZS 1234/2025, Stance 42/1234/2025).
  python -X utf8 tools/gp_errors.py > results/gp_errors_output.txt        (CPU, vài giây)"""
import collections, json, os
import numpy as np
from sklearn.metrics import roc_auc_score
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace('\\', '/') + '/'
RAW = {'zscsd': 'data/ZS-CSD/%s_data.json', 'stance': 'data/Stanceosaurus_reconstructed_dialogues/%s_conversations.json'}
J = lambda f: json.load(open(R + f, encoding='utf-8')); m100 = lambda v: 100 * np.mean(v) if len(v) else np.nan
# Stance: 'speakers' chỉ đánh số TRONG từng đường đi -> phải dùng raw_usernames; ZS: 'speakers' là mã chung cả cây.
NAMES = lambda x: tuple(map(str, x.get('raw_usernames') or x['speakers']))
SYS = {'zscsd': {'SITPCL': [f'results/sitpcl_dump/sitpcl_dump_zh_seed{s}.json' for s in (42, 1234, 2025)], 'Stance-base': [f'results/stbase_dump/stbase_dump_zh_seed{s}.json' for s in (42, 1234, 2025)],
                 'LRKF': [f'results/scd_dump/scd_dump_zh_LRKFv1_seed{s}_p3.json' for s in (1234, 2025)]},
       'stance': {'SITPCL': [f'results/sitpcl_dump/sitpcl_dump_en_seed{s}.json' for s in (42, 1234, 2025)], 'Stance-base': [f'results/stbase_dump/stbase_dump_en_seed{s}.json' for s in (42, 1234, 2025)],
                  'LRKF': [f'results/scd_dump/scd_dump_en_LRKFunified_seed{s}_p3.json' for s in (42, 1234, 2025)]}}


def f1s(p, y):
    K = np.zeros((3, 3)); np.add.at(K, (y, p), 1); return 100 * 2 * np.diag(K) / np.maximum(K.sum(0) + K.sum(1), 1)


for ds in RAW:
    raw = J(RAW[ds] % 'dev'); y = np.array([int(x['label']) for x in raw]); t = np.array([x['target'] for x in raw]); dep = np.array([len(x['sentences']) - 1 for x in raw]); fa = y < 2
    usr = collections.defaultdict(list)
    for i, x in enumerate(raw):
        usr[(x['target'], NAMES(x)[-1])].append(i)
    same = [(a, b) for v in usr.values() for k, a in enumerate(v) for b in v[k + 1:] if fa[a] and fa[b]]; sa, sb = map(np.array, zip(*same))
    node = {}
    for i, x in enumerate(raw):
        node.setdefault((x['target'], tuple(x['sentences']), NAMES(x)), i)
    pr = [(node[k], i) for i, x in enumerate(raw) if dep[i] and NAMES(x)[-1] != NAMES(x)[-2] for k in [(x['target'], tuple(x['sentences'][:-1]), NAMES(x)[:-1])] if k in node]
    pr = [(a, b) for a, b in pr if fa[a] and fa[b]]; pa, pb = map(np.array, zip(*pr)); opp = (y[pa] != y[pb]).astype(int)
    neu_par = np.array([node.get((x['target'], tuple(x['sentences'][:-1]), NAMES(x)[:-1]), -1) if dep[i] else -1 for i, x in enumerate(raw)])
    m = J(f'results/m2_dump/m2_dump_{ds}.json'); pm = np.mean([m['prob'][f"{m['best_variant']}|{s}"]['dev'] for s in m['seeds']], 0); q = {r['idx']: p for r, p in zip(m['meta']['dev'], pm)}
    print(f"\n### {ds} dev: {len(y)} bài, {len(set(t))} chủ đề | cặp cùng người (đều có lập trường) {len(same)}, NHÃN THẬT cùng hướng {m100(y[sa] == y[sb]):.1f}% | cặp trả lời người khác {len(pr)}, khác phe thật {m100(opp):.1f}%")
    rows = collections.OrderedDict()
    for n, fs in SYS[ds].items():
        for f in fs:
            d = J(f)['dev']; assert [v['label'] for v in d] == list(y) and [v['target'] for v in d] == list(t); P = np.array([v['P'] for v in d], float); p = P.argmax(1); s = np.where(P[:, 0] >= P[:, 1], 0, 1)
            ok = s[fa] == y[fa]; tt = t[fa]; by = {k: np.mean(ok[tt == k]) for k in np.unique(tt)}; flip = m100([ok[i] if by[tt[i]] >= .5 else not ok[i] for i in range(len(ok))])
            err = p != y; dirr = err & fa & (p < 2); d_ = P[:, 0] - P[:, 1]; c = np.array([q.get(b, np.nan) for b in pb]); have = ~np.isnan(c)
            sp = [m100(s[(t == k)] == np.bincount(s[t == k]).argmax()) for k in np.unique(t)]
            r = collections.OrderedDict([('Macro-F1', f1s(p, y).mean()), ('F1 ủng hộ', f1s(p, y)[0]), ('F1 phản đối', f1s(p, y)[1]), ('F1 trung lập', f1s(p, y)[2]),
                ('L1 đúng hướng, từng bài (50 = may rủi)', m100(ok)), ('L1 đúng hướng nếu được lật cả chủ đề 1 lần (oracle)', flip), ('L1 % lỗi là NHẦM HƯỚNG', m100(dirr[err])),
                ('L2 cùng người mà đoán NGƯỢC hướng nhau, %', m100(s[sa] != s[sb])), ('L3 quan hệ cha-con suy từ mô hình: AUC khác phe', 100 * roc_auc_score(opp, -d_[pa] * d_[pb])),
                ('L4 % lỗi là NHẦM có/không lập trường', m100(((p == 2) != (y == 2))[err])), ('L4 AUC có lập trường', 100 * roc_auc_score(fa, 1 - P[:, 2])),
                ('L4 trung lập bị gán lập trường, cha CÓ lập trường', m100((p < 2)[(y == 2) & (neu_par >= 0) & (y[neu_par] < 2)])), ('L4 trung lập bị gán lập trường, cha trung lập', m100((p < 2)[(y == 2) & (neu_par >= 0) & (y[neu_par] == 2)])),
                ('L5 bài gốc đoán PHẢN ĐỐI, %', m100(s[dep == 0] == 1)), ('L5 độ sâu 1 đoán PHẢN ĐỐI, %', m100(s[dep == 1] == 1)), ('L5 độ sâu 2 đoán PHẢN ĐỐI, %', m100(s[dep == 2] == 1))])
            for k, v in r.items():
                rows.setdefault(k, collections.defaultdict(list))[n].append(v)
    g = lambda k: f'thật {m100(y[(dep == k) & fa] == 1):.0f}'
    ref = {'L3 quan hệ cha-con suy từ mô hình: AUC khác phe': f"M2 {100 * roc_auc_score(opp[have], c[have]):.1f}", 'L2 cùng người mà đoán NGƯỢC hướng nhau, %': f'thật {m100(y[sa] != y[sb]):.1f}', 'L5 bài gốc đoán PHẢN ĐỐI, %': g(0), 'L5 độ sâu 1 đoán PHẢN ĐỐI, %': g(1), 'L5 độ sâu 2 đoán PHẢN ĐỐI, %': g(2)}
    print(f"  {'':<54}" + ''.join(f'{n:>13}' for n in SYS[ds]) + '   tham chiếu')
    for k, v in rows.items():
        print(f'  {k:<54}' + ''.join(f'{np.mean(v[n]):>13.1f}' for n in SYS[ds]) + f'   {ref.get(k, "")}')
