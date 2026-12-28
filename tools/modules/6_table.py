# -*- coding: utf-8 -*-
"""Gộp các dòng JSON của 5_heads.py thành bảng TB ± ĐLC qua seed.   python -X utf8 tools/modules/6_table.py <thư mục>"""
import collections, glob, json, sys, numpy as np
D = collections.defaultdict(lambda: collections.defaultdict(list)); order = []
for f in sorted(glob.glob(sys.argv[1] + '/h_*.txt')):
    for l in open(f, encoding='utf-8'):
        if l.startswith('{'): r = json.loads(l); D[r['ds']][r['cfg']].append(r); order += [r['cfg']] if r['cfg'] not in order else []
C = [('f1', 'Macro-F1'), ('aucE', 'AUC có LT'), ('aucO', 'AUC hướng'), ('aucOin', 'hướng/chủ đề'), ('shO', '%hướng do CĐ'), ('shN', '%trung lập do CĐ'), ('self', 'tự ngược'), ('pc', 'cha-con')]
for ds in D:
    print(f"\n### {ds} dev, PLM đóng băng, {max(len(v) for v in D[ds].values())} seed\n  {'':46}" + ''.join(f'{b:>18}' for _, b in C))
    for k in order:
        if k in D[ds]: v = D[ds][k]; only = 'CHỈ hỏi' in k; print(f'  {k:46}' + ''.join(f"{'—' if only and a not in ('aucE', 'shN') else f'{np.mean([r[a] for r in v]):.1f} ± {np.std([r[a] for r in v]):.1f}':>18}" for a, _ in C))
print('\n  hướng/chủ đề = AUC ủng hộ-phản đối sau khi trừ TB chủ đề; %... do CĐ = phần phương sai nằm giữa các chủ đề; tự ngược = % đoán ngược chính mình ở lượt trước; cha-con = tương quan hướng với bài cha (người khác), trong chủ đề')
