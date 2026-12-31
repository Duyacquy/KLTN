# -*- coding: utf-8 -*-
"""Gộp nhiều thời điểm của CÙNG một lần huấn luyện có hơn epoch tốt nhất không? (ước lượng lợi ích của trung bình trọng số / EMA, vẫn một mạng). Dev, 3 seed. Epoch tốt nhất chọn trên chính dev nên mốc so sánh đang được lợi."""
from chung import *
for ds in ('zscsd', 'stance'):
    V = L.Split(ds, 'dev'); B = Boot(V.y, V.t); R = vong1(ds, V); print(f'\n### {ds} dev ({V.n} bài, {len(set(V.t))} chủ đề)')
    for k, ten in (('mem', 'học trò (nhãn mềm)'), ('cung', 'N0 nhãn thật'), ('deu', 'làm mượt đều')):
        f = lambda F: np.mean([B.f1(F(b, E).argmax(1)) for b, E in R[k]], 0); goc = f(lambda b, E: E[b]); print(f'  {ten}: số epoch đã chạy {[len(E) for _, E in R[k]]}, epoch chọn {[b + 1 for b, _ in R[k]]}, F1 {goc[0]:.2f}; epoch cuối {f(lambda b, E: E[-1])[0]:.2f}')
        for n, F in (('gộp mọi epoch từ 2', lambda b, E: sum(sm(o) for o in E[1:])), ('gộp mọi epoch từ 3', lambda b, E: sum(sm(o) for o in E[2:])), ('gộp epoch chọn ± 1', lambda b, E: sum(sm(o) for o in E[max(0, b - 1):b + 2])), ('gộp epoch chọn trở đi', lambda b, E: sum(sm(o) for o in E[b:])), ('gộp LOGIT mọi epoch từ 2', lambda b, E: sum(E[1:]))): d = f(F) - goc; print(f'      {n:<28}{fmt(d)[0]}')
        g3 = B.f1(sum(sm(E[b]) for b, E in R[k]).argmax(1)) - goc; g9 = B.f1(sum(sm(o) for b, E in R[k] for o in E[1:]).argmax(1)) - goc; print(f'      {"gộp 3 seed, epoch chọn":<28}{fmt(g3)[0]}\n      {"gộp 3 seed × mọi epoch từ 2":<28}{fmt(g9)[0]}')
