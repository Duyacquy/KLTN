# -*- coding: utf-8 -*-
"""Vì sao dev kém hơn train? Theo từng chủ đề: đếm chữ đúng hướng chưa với phe THẬT / phe DỰ ĐOÁN; tên chủ đề phủ định hay thuận; có họ hàng không. Không đọc test."""
import io, sys, contextlib, numpy as np
sys.argv = ['x', 'zscsd']; exec(open('tools/g6_loi/10_ghep.py', encoding='utf-8').read().split("print(f'### {L.NAME[ds]}: phe")[0]); hm, hc = huong(MO), huong(CU)
def bang(S, c, g, o, st):
    w = np.mean([W(q) for q in st], 0); tr = np.where(S.y == 0, 1., -1.) * (S.y < 2); r = []
    for u in dict.fromkeys(S.t):
        h = S.t == u; that = np.sum((o * tr)[h]) > 0; k = np.sum((w * c * o)[h]); kk = np.sum((w * c * tr)[h]); r.append((u, that, (k > 0) == (kk > 0), np.mean(np.sign(c[h]) == np.sign(kk) * tr[h], where=S.y[h] < 2), len(__import__('re').findall(MO, u)), h.sum(), abs(k) / np.sqrt(np.sum((w * c)[h] ** 2))))
    return r
for n, S, c, g, i, q in (('train', T, cT, gT, 0, st if 'st' in dir() else None), ('dev', D, cD, gD, 1, None)):
    q = ngoai_mau(ds, T) if n == 'train' else [E[b] for b, E in vong1(ds, D)['mem']]; r = bang(S, c, g, hm[i], q); a = np.array([(x[1], x[2], x[3], x[4] > 0, x[6]) for x in r], float); z = a[:, 4] >= np.median(a[:, 4])
    print(f'{n}: {len(r)} chủ đề | đúng hướng với phe thật {100 * a[:, 0].mean():.0f}%, với phe dự đoán {100 * a[:, 1].mean():.0f}% | phe đúng {100 * np.nanmean(a[:, 2]):.0f}% | tên phủ định {100 * a[a[:, 3] == 1, 1].mean():.0f}% (n={int(a[:, 3].sum())}), tên thuận {100 * a[a[:, 3] == 0, 1].mean():.0f}% (n={int((a[:, 3] == 0).sum())}) | nửa chủ đề mạng CHẮC hơn {100 * a[z, 1].mean():.0f}%, nửa kia {100 * a[~z, 1].mean():.0f}%')
    if n == 'dev': print('  dev SAI hướng (phe dự đoán):', ', '.join(f'{x[0][:14]}({x[4]})' for x in r if not x[2])); print('  dev ĐÚNG:', ', '.join(f'{x[0][:14]}({x[4]})' for x in r if x[2]))
