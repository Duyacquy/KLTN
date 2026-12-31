# -*- coding: utf-8 -*-
"""Phần chung cho các phép thử tìm hướng sau G4. Chỉ TRAIN NGOÀI MẪU và DEV, KHÔNG đọc test (file dump của baseline có phần test: không dùng tới)."""
import json, os, sys, zipfile
import numpy as np
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'g2_pretest')]
from common import L, Boot, fmt, macro                            # noqa: E402
SEED = (42, 1234, 2025); lse = lambda o: np.logaddexp(o[:, 0], o[:, 1]) - o[:, 2]
def sm(o): o = np.asarray(o, float); e = np.exp(o - o.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
def rd(z, p): f = zipfile.ZipFile(z); return {n[len(p):-5]: json.loads(f.read(n)) for n in f.namelist() if n.startswith(p)}


def vong1(ds, V):
    """Dev, mạng học toàn bộ train: {loại nhãn: [(epoch chọn, [đầu ra từng epoch])] × 3 seed}. mem = học trò, cung = N0 nhãn thật, deu = làm mượt đều"""
    G = rd(f'g2_{ds}_V1V2.zip', f'g2_{ds}_S_'); R = {}
    for k in ('mem', 'cung', 'deu'):
        R[k] = []
        for s in SEED:
            d = G[f'{k}_s{s}']; E = []
            for e in d['dev']: o = np.zeros((V.n, 3)); o[[V.pos[i] for i in e['idx']]] = e['out']; E.append(o)
            R[k].append((d['epoch'] - 1, E))
    return R


def baseline(ds, V):
    """Dev: {tên: [xác suất 3 lớp] × 3 seed}"""
    l, v = ('zh', 'zh_LRKFv1') if ds == 'zscsd' else ('en', 'en_LRKFunified'); R = {}
    for n, f in (('SITPCL', f'sitpcl_dump/sitpcl_dump_{l}_seed{{}}.json'), ('Stance-base', f'stbase_dump/stbase_dump_{l}_seed{{}}.json'), ('LRKF', f'scd_dump/scd_dump_{v}_seed{{}}_p3.json')):
        R[n] = []
        for s in SEED:
            P = np.array([x['P'] for x in json.load(open('results/' + f.format(s), encoding='utf-8'))['dev']], float); assert len(P) == V.n
            R[n].append(P if P.min() >= 0 and np.allclose(P.sum(1), 1, atol=1e-3) else sm(P))
    return R


def ngoai_mau(ds, T, kind='mem'):
    """Train ngoài mẫu: 3 bản đầu ra của học trò (hoặc deu)"""
    M = rd(f'v2_{ds}_tro.zip', f'v2_{ds}_S_{kind}_'); R = []
    for j in range(3):
        o = np.full((T.n, 3), np.nan)
        for k in range(5): h = M[f'{k}_v{j}']['q']['3L']['held']; o[[T.pos[i] for i in h['idx']]] = h['out']
        R.append(o)
    return R
