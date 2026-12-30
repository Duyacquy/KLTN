# -*- coding: utf-8 -*-
"""VÒNG 2, phép đo 4 (2026-12-30): độ nhạy của K1 khi bảng chính là TEST (docs/G2_VONG2_THIET_KE.txt mục 12). Mô phỏng 45 / 44 chủ đề bằng cách bốc lại chủ đề DEV; mỗi mô hình bốc lại
3 seed trong 3 seed đã có -> gồm cả nhiễu chủ đề và nhiễu huấn luyện. Khác phép đo 3: mọi mô hình học toàn bộ train, baseline 3 seed, LRKF ZS đủ 3 seed. CHỈ đọc phần dev, không đọc dự đoán test.
  python -X utf8 tools/g2_v2_pretest/4_power_test.py"""
import json, os, zipfile
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'; S3 = (42, 1234, 2025); N = 3000; rng = np.random.default_rng(7); NAME = ('SITPCL', 'Stanceosaurus baseline', 'LRKF'); OUT = {}
f1 = lambda K: 100 * (2 * np.diagonal(K, axis1=-2, axis2=-1) / np.maximum(K.sum(-1) + K.sum(-2), 1)).mean(-1); J = lambda f: json.load(open(R + f, encoding='utf-8'))
for ds, lg, NT, fns, lr in (('zscsd', 'zh', 45, ('ZS-CSD/dev_data.json', 'data/ZS-CSD/dev_data.json'), 'zh_LRKFv1'), ('stance', 'en', 44, ('data/Stanceosaurus_reconstructed_dialogues/dev_conversations.json',), 'en_LRKFunified')):
    raw = J(next(f for f in fns if os.path.exists(R + f))); y = np.array([int(x['label']) for x in raw]); t = np.unique([str(x['target']) for x in raw], return_inverse=True)[1]; nt = t.max() + 1
    z = zipfile.ZipFile(next(p for p in (f'{R}results/g2_dump/g2_{ds}_V1V2.zip', f'{R}g2_{ds}_V1V2.zip') if os.path.exists(p)))
    def conf(p):
        K = np.zeros((nt, 3, 3)); np.add.at(K, (t, y, p), 1); return K
    def stu(s):
        d = json.loads(z.read(f'g2_{ds}_S_mem_s{s}.json')); e = d['dev'][d['epoch'] - 1]; p = np.empty(len(y), int); p[e['idx']] = np.array(e['out'], float).argmax(1); return conf(p)
    base = lambda pat: np.array([conf(np.array([v['P'] for v in J('results/' + pat.format(s))['dev']], float).argmax(1)) for s in S3])
    BL = [base(f'sitpcl_dump/sitpcl_dump_{lg}_seed{{}}.json'), base(f'stbase_dump/stbase_dump_{lg}_seed{{}}.json'), base(f'scd_dump/scd_dump_{lr}_seed{{}}_p3.json')]; M = np.array([stu(s) for s in S3])
    full = lambda A: f1(A.sum(1)).mean(); mean = np.array([full(M) - full(b) for b in BL]); W = np.array([np.bincount(rng.integers(0, nt, NT), minlength=nt) for _ in range(N)], float)
    sc = lambda A: np.stack([f1(np.tensordot(W, a, 1)) for a in A], 1); pick = lambda S: np.take_along_axis(S, rng.integers(0, 3, (N, 3)), 1).mean(1)      # sc: (N, 3 seed)
    m = sc(M); mp = pick(m); D = np.stack([mp - pick(sc(b)) for b in BL], 1); T = np.stack([m.mean(1) - sc(b).mean(1) for b in BL], 1); OUT[ds] = D - D.mean(0), mean, T.std(0)
    print(f'\n### {ds}: dev | học trò nhãn mềm {full(M):.2f}, ' + ', '.join(f'{n} {full(b):.2f} ({d:+.2f})' for n, b, d in zip(NAME, BL, mean)))
    print(f'  {NT} chủ đề, sai số chuẩn của hiệu: ' + ', '.join(f'{n} {v:.2f}' for n, v in zip(NAME, D.std(0))) + ' | nửa bề rộng CI 95% theo chủ đề: ' + ', '.join(f'±{1.96 * v:.1f}' for v in T.std(0)))
print('\n### Xác suất đạt từng mức của K1 trên test (hai bộ gộp)')
for ten, h in (('bằng dev', 1), ('bằng nửa dev', .5), ('bằng 0', 0)):
    A = np.concatenate([OUT[d][0] + h * OUT[d][1] for d in OUT], 1); se = np.concatenate([OUT[d][2] for d in OUT]); P = lambda v: f'{v.mean():.2f}'
    print(f'  mức tăng thật {ten:<13} 6/6 > 0: {P((A > 0).all(1))} | 6/6 ≥ +1.0: {P((A >= 1).all(1))} | MẠNH: {P(((A >= 1) & (A > 1.96 * se)).all(1))} | 3/3 > 0 ở ZS: {P((A[:, :3] > 0).all(1))} | 3/3 > 0 ở Stance: {P((A[:, 3:] > 0).all(1))}')
