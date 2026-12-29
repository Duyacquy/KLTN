# -*- coding: utf-8 -*-
"""NHÃN MỀM NGOÀI CHỦ ĐỀ cho giải pháp 2 (docs/GIAI_PHAP_2.txt bước D). Nhãn mềm của phần k: 6 mạng + bộ ghép + phiếu, tất cả đều KHÔNG học chủ đề của phần k. Không đọc dev, test.
Ghi results/g2_soft/soft_<ds>.json: b64 = uint16 [P(ủng hộ), P(phản đối)] x 65535 theo thứ tự bài train (pick_phrasing); eps = mức làm mượt đều có CÙNG entropy TB của nhãn học
với 0.5·nhãn thật + 0.5·nhãn mềm; sha = khoá khớp dữ liệu.     python -X utf8 tools/nbgen/g2_soft.py     (khoảng 20 giây)"""
import base64, hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'g2_pretest'))
from common import L, Boot, View, council_oof                    # noqa: E402
ent = lambda P: -(P * np.log(np.clip(P, 1e-12, 1))).sum(1).mean()


def make(ds):
    X = L.Ladder(ds, L.load_dumps(f'{L.ROOT}/results/bt_dump_sua', ds, False), False); T = X.T; P, Q = council_oof(View(T, X.oof, T.fold), T.y, T.fold); f = Boot(T.y, T.t).f1(P)[0]
    H = np.eye(3)[T.y]; goal = ent(.5 * H + .5 * Q); lo, hi = 0., 1.
    for _ in range(60):
        e = (lo + hi) / 2; lo, hi = (e, hi) if ent((1 - e) * H + e / 3) < goal else (lo, e)
    q = np.round(Q[:, :2] * 65535).astype('<u2'); os.makedirs(f'{L.ROOT}/results/g2_soft', exist_ok=True)
    out = dict(dataset=ds, n=T.n, eps=round(e, 6), entropy=round(goal, 6), sha=hashlib.sha256('\n'.join(f"{x['idx']}\t{x['target']}" for x in T.ex).encode()).hexdigest(), b64=base64.b64encode(q.tobytes()).decode())
    json.dump(out, open(f'{L.ROOT}/results/g2_soft/soft_{ds}.json', 'w', encoding='utf-8', newline='\n')); print(f'{ds}: {T.n} bài, thầy Macro-F1 ngoài mẫu {f:.2f}, P(nhãn đúng) TB {Q[np.arange(T.n), T.y].mean():.3f}, làm mượt đều eps {e:.3f} (entropy {goal:.3f}), {len(out["b64"]) // 1024} KB'); return X, Q


if __name__ == '__main__':
    for ds in ('zscsd', 'stance'): make(ds)
