# -*- coding: utf-8 -*-
"""VÒNG 2, phép đo 3: xác suất đạt từng mức kết luận. Mô phỏng 89 / 110 chủ đề bằng cách bốc lại chủ đề DEV; mỗi phần trong 5 phần bốc ngẫu nhiên 1 seed của mỗi mô hình
-> gồm cả nhiễu chủ đề và nhiễu huấn luyện. Học trò 3 seed. Các hiệu dùng chung học trò nên được mô phỏng cùng nhau. Chỉ đọc phần dev của các file dự đoán.
  python -X utf8 tools/g2_v2_pretest/3_power.py"""
import json, os, zipfile
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'; S3 = (42, 1234, 2025); N = 3000; rng = np.random.default_rng(7); OUT = {}; NAME = ('SITPCL', 'Stanceosaurus baseline', 'LRKF'); DS = ('zscsd', 'stance')
f1 = lambda K: 100 * (2 * np.diagonal(K, axis1=-2, axis2=-1) / np.maximum(K.sum(-1) + K.sum(-2), 1)).mean(-1); J = lambda f: json.load(open(R + f, encoding='utf-8'))
for ds, lg, NT, fns, lr in (('zscsd', 'zh', 89, ('ZS-CSD/dev_data.json', 'data/ZS-CSD/dev_data.json'), 'zh_LRKFv1'), ('stance', 'en', 110, ('data/Stanceosaurus_reconstructed_dialogues/dev_conversations.json',), 'en_LRKFunified')):
    raw = J(next(f for f in fns if os.path.exists(R + f))); y = np.array([int(x['label']) for x in raw]); t = np.unique([str(x['target']) for x in raw], return_inverse=True)[1]; nt = t.max() + 1; fold = np.arange(NT) % 5
    z = zipfile.ZipFile(next(p for p in (f'{R}results/g2_dump/g2_{ds}_V1V2.zip', f'{R}g2_{ds}_V1V2.zip') if os.path.exists(p)))
    def conf(p):
        K = np.zeros((nt, 3, 3)); np.add.at(K, (t, y, p), 1); return K
    def stu(k):
        o = []
        for s in S3:
            d = json.loads(z.read(f'g2_{ds}_S_{k}_s{s}.json')); e = d['dev'][d['epoch'] - 1]; p = np.empty(len(y), int); p[e['idx']] = np.array(e['out'], float).argmax(1); o.append(conf(p))
        return np.array(o)
    base = lambda pat, ss: np.array([conf(np.array([v['P'] for v in J('results/' + pat.format(s))['dev']], float).argmax(1)) for s in ss])
    BL = [base(f'sitpcl_dump/sitpcl_dump_{lg}_seed{{}}.json', S3), base(f'stbase_dump/stbase_dump_{lg}_seed{{}}.json', S3), base(f'scd_dump/scd_dump_{lr}_seed{{}}_p3.json', S3[1:] if ds == 'zscsd' else S3)]
    M, C = stu('mem'), stu('cung'); full = lambda A: f1(A.sum(1)).mean(); mean, mc = np.array([full(M) - full(b) for b in BL]), full(M) - full(C)
    print(f'\n### {ds}: dev, epoch chọn trên cả dev | học trò nhãn mềm {full(M):.2f}, nhãn cứng {full(C):.2f}, ' + ', '.join(f'{n} {full(b):.2f}' for n, b in zip(NAME, BL)))
    mix = lambda A, q: f1(A[rng.integers(0, len(A), 5)[fold], q].sum(0))
    for nb in (1, 3):
        D, Q = np.empty((N, 3)), np.empty(N)
        for i in range(N):
            q = rng.integers(0, nt, NT); m = np.mean([mix(M, q) for _ in S3]); D[i] = [m - np.mean([mix(b, q) for _ in range(nb)]) for b in BL]; Q[i] = m - np.mean([mix(C, q) for _ in S3])
        OUT[ds, nb] = D - D.mean(0), mean, Q - Q.mean(), mc
        print(f'  baseline {nb} seed: sai số chuẩn của hiệu ' + ', '.join(f'{n} {v:.2f}' for n, v in zip(NAME, D.std(0))) + f' | nhãn mềm − nhãn cứng {Q.std():.2f}')
print('\n### Xác suất đạt từng mức (hai bộ gộp)')
for nb in (1, 3):
    for ten, h in (('bằng dev', 1), ('bằng nửa dev', .5), ('bằng 0', 0)):
        E = [OUT[ds, nb][0] + h * OUT[ds, nb][1] for ds in DS]; Q = [OUT[ds, nb][2] + h * OUT[ds, nb][3] for ds in DS]; A = np.concatenate(E, 1); se = A.std(0); P = lambda v: f'{v.mean():.2f}'; q0 = (Q[0] > 0) & (Q[1] > 0)
        print(f'  baseline {nb} seed, mức tăng thật {ten:<13} cổng A {P(q0)} | K2 {P(q0 & ((Q[0] + Q[1]) / 2 >= 1))} | 6/6 > 0: {P((A > 0).all(1))} | 6/6 ≥ +1.0: {P((A >= 1).all(1))} | 6/6 ≥ +1.0 và 6/6 cận dưới > 0: {P(((A >= 1) & (A > 1.96 * se)).all(1))}')
