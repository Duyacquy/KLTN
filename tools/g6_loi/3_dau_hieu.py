# -*- coding: utf-8 -*-
"""Kiểm lại kết luận của 200 bài trên TOÀN BỘ train (ngoài mẫu) + dev bằng dấu hiệu bề mặt. Danh sách dấu hiệu chọn SAU khi đọc 200 bài. Không đọc test."""
import json, re, sys, collections
import numpy as np
sys.path.insert(0, 'tools/g5_pretest'); from chung import *
R = json.load(open('results/g6_loi/2_bang.json')); key = json.load(open('results/g6_loi/dap_an.json'))
MM = re.compile(r'\[(doge|微笑|太开心|good|鲜花|吃瓜|挖鼻|二哈|偷乐|偷笑|嘻嘻|哈哈|拜拜|羞嗒嗒|赞)\]|呵呵|笑死|不愧|可真|您|绝绝子|魔怔|你说的对|辛苦你|谢谢你|厉害|高贵|清高|是吧|恭喜|跪族|孝子|牛[逼批啊]')
HOI = re.compile(r'[？?]|\[疑问\]'); THANG = re.compile(r'支持|反对|赞成|同意|不应该|应该|喜欢|讨厌|不好|挺好|很好|有必要|没必要|合理|建议')
def loai(s): return np.array(['mia' if MM.search(x) else 'hoi' if HOI.search(x) else 'thang' if THANG.search(x) else 'khac' for x in s])
TEN = dict(mia='có dấu hiệu mỉa mai', hoi='câu hỏi', thang='có từ lập trường rõ', khac='còn lại')
g = np.random.default_rng(0); DS = {}
for sp in ('train', 'dev'):
    S = L.Split('zscsd', sp); O_ = ngoai_mau('zscsd', S) if sp == 'train' else [E[b] for b, E in vong1('zscsd', S)['mem']]
    DS[sp] = dict(S=S, k=loai([e['sents'][-1] for e in S.ex]), P=np.array([o.argmax(1) for o in O_]), m=np.array([o[:, 0] - o[:, 1] for o in O_]), y=np.array(S.y), t=np.array(S.t), d=np.array([len(e['sents']) - 1 for e in S.ex]))
lab = {(sp, i): r['k'] for r, (_, sp, i, _) in zip(R, key)}; q = [(DS[sp]['k'][DS[sp]['S'].pos[i]] == 'mia', k in ('M1', 'M2')) for (sp, i), k in lab.items()]
tp = sum(a and b for a, b in q); print(f'Dấu hiệu so với 200 bài tôi đọc: bắt được {tp}/{sum(b for _, b in q)} câu mỉa mai, trong {sum(a for a, _ in q)} câu bị bắt có {tp} câu đúng là mỉa mai ({100 * tp / sum(a for a, _ in q):.0f}%; nền {100 * sum(b for _, b in q) / len(q):.0f}%)')
def ci(f, D, B=600):
    c = [np.flatnonzero(D['t'] == t) for t in dict.fromkeys(D['t'])]; v = [f(np.concatenate([c[j] for j in g.integers(0, len(c), len(c))])) for _ in range(B)]; a = f(np.arange(len(D['y']))); return f'{a:5.1f} [{np.nanpercentile(v, 2.5):5.1f}, {np.nanpercentile(v, 97.5):5.1f}]'
for sp, D in DS.items():
    y, k, P, m, t = D['y'], D['k'], D['P'], D['m'], D['t']; print(f'\n### {sp}, {len(y)} bài, học trò 3 seed' + (' (ngoài mẫu)' if sp == 'train' else ''))
    # Bit hướng của từng chủ đề, tính bỏ chính bài đang xét ra ngoài: cả chủ đề đang bị ngược hay không
    ok = np.sign(m) == np.where(y == 0, 1, -1); C = y < 2; flip = np.zeros(m.shape, bool)
    for u in set(t):
        h = np.flatnonzero((t == u) & C); s = ok[:, h].sum(1, keepdims=True) - ok[:, h]; flip[:, h] = s < (len(h) - 1) / 2
    ok2 = ok ^ flip; print(f'   {"":22s}  tỉ lệ   thật có LT  đoán có LT   % sai                 đúng phía (50 = tung xu)   đúng phía nếu biết 1 bit hướng/chủ đề')
    for a in ('mia', 'hoi', 'thang', 'khac'):
        h = k == a; f1 = lambda i: 100 * (P[:, i] != y[i])[:, h[i]].mean(); f2 = lambda i: 100 * ok[:, i][:, (h & C)[i]].mean(); f3 = lambda i: 100 * ok2[:, i][:, (h & C)[i]].mean()
        print(f'   {TEN[a]:22s} {100 * h.mean():5.0f}% {100 * C[h].mean():9.0f}% {100 * (P[:, h] < 2).mean():10.0f}%   {ci(f1, D)}   {ci(f2, D)}      {ci(f3, D)}')
    h = k == 'mia'; print('   mỉa mai − còn lại: % sai', ci(lambda i: 100 * ((P[:, i] != y[i])[:, h[i]].mean() - (P[:, i] != y[i])[:, ~h[i]].mean()), D), '| đúng phía', ci(lambda i: 100 * (ok[:, i][:, (h & C)[i]].mean() - ok[:, i][:, (~h & C)[i]].mean()), D))
    e = (P != y); print(f'   Phần lỗi nằm ở câu có dấu hiệu mỉa mai: {100 * e[:, h].sum() / e.sum():.0f}% (chiếm {100 * h.mean():.0f}% số bài)')
    # Sửa cho câu mỉa mai dễ ngang câu thường: chọn ngẫu nhiên đủ số bài sai để sửa
    F = np.mean([macro(y, p) for p in P]); out = []
    for p in P:
        r0, r1 = (p != y)[h].mean(), (p != y)[~h].mean(); w = np.flatnonzero(h & (p != y)); n = max(0, round((r0 - r1) * h.sum())); z = []
        for _ in range(30): c = p.copy(); j = g.permutation(w)[:n]; c[j] = y[j]; z.append(macro(y, c))
        out.append(np.mean(z))
    print(f'   Macro-F1 {F:.1f} | nếu câu mỉa mai dễ NGANG câu thường {np.mean(out):.1f} | nếu đúng HẾT câu mỉa mai {np.mean([macro(y, np.where(h, y, p)) for p in P]):.1f} | nếu đúng phía mọi câu {np.mean([macro(y, np.where((p < 2) & C, y, p)) for p in P]):.1f}')
