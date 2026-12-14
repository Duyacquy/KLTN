# -*- coding: utf-8 -*-
"""Tổng hợp LRKF v1 và LRKF v1 + SCD trên nhiều seed, từ các file scd_dump_*.json (xuất bởi notebooks/04_scd/scd-*.ipynb).

Chạy (từ gốc repo):  python -X utf8 tools/scd_seeds.py            (mặc định đọc results/scd_dump/)
                     python -X utf8 tools/scd_seeds.py <thư mục dump>
Các dump được gom theo (dataset, patience early stopping): không bao giờ lấy trung bình lẫn các lần chạy khác patience.
Dump cũ không có trường 'patience' = LRKF v1 gốc (ZS-CSD 5, Stanceosaurus 4).

Với mỗi dump (= 1 dataset x 1 seed):
  - LRKF v1  = argmax xác suất LRKF trong dump (y hệt bảng "LRKF v1" của notebook);
  - + SCD    = SCD gốc, chọn cấu hình trong lưới 170 cấu hình TRÊN DEV (y hệt scd_cell.py / scd_local.py), áp lên test.
In: từng seed (F1 từng nhãn, Macro-F1, Accuracy; ZS-CSD thêm Noun/Claim) rồi TRUNG BÌNH ± ĐỘ LỆCH CHUẨN qua các seed,
và Δ(SCD − LRKF) trung bình qua seed với khoảng tin cậy 95% bằng cluster bootstrap theo target
(mỗi lần lấy mẫu lại các target, tính Δ trên từng seed rồi lấy trung bình -> bất định của dữ liệu test, seed cố định).
"""
import collections
import glob
import itertools
import json
import os
import re
import sys

import numpy as np
from sklearn.metrics import f1_score

DUMP_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join('results', 'scd_dump')
NAME = {'zh': 'ZS-CSD', 'en': 'Stanceosaurus'}
OLD_PAT = {'zh': 5, 'en': 4}   # patience của LRKF v1 gốc (dump cũ không ghi trường này)
LBL = {'zh': ['Favor', 'Against', 'Neutral'], 'en': ['Supporting', 'Refuting', 'Other']}


def f1(y, p):
    return 100 * f1_score(y, p, labels=[0, 1, 2], average='macro', zero_division=0)


def j_from_train(tr):
    """J của SCD gốc: p(trả lời người khác cùng chiều) đo trên TRAIN -> J = atanh(2p − 1) (y hệt scd_local.py)."""
    rep = rep_n = 0
    for x in tr:
        if x['parent'] < 0 or x['label'] == 2:
            continue
        pl = tr[x['parent']]['label']
        if pl == 2 or x['parent_user'] == x['user']:
            continue
        rep += int(pl == x['label']); rep_n += 1
    p_rep = (rep + 1) / (rep_n + 2)
    return float(np.arctanh(np.clip(2 * p_rep - 1, -0.95, 0.95)))


def prep(S):
    groups = collections.defaultdict(list)
    for i, x in enumerate(S):
        groups[x['target']].append(i)
    E = None
    if 'nli_stance' in S[0]:
        st = np.array([x['nli_stance'] for x in S]); cl = np.array([x['nli_claim'] for x in S])
        E = {'stance': st, 'claim': cl, 'mean': (st + cl) / 2}
    return dict(S=S, P=np.array([x['P'] for x in S]), y=np.array([x['label'] for x in S]), E=E, groups=groups,
                ttype=np.array([x.get('ttype', '') for x in S]))


def scd_orig(Z, J, gamma=0.0, kappa=0.0, mu=0.0, nli='stance'):
    S, P = Z['S'], Z['P']
    pred = P.argmax(1).copy()
    d = P[:, 0] - P[:, 1]
    if mu and Z['E'] is not None:
        d = d + mu * Z['E'][nli]
    for t, idx in Z['groups'].items():
        users = sorted({S[i]['user'] for i in idx} | {S[i]['parent_user'] for i in idx if S[i]['parent_user'] is not None}, key=str)
        ix = {u: k for k, u in enumerate(users)}
        A = np.zeros((len(users), len(users)))
        for i in idx:
            u, pu = S[i]['user'], S[i]['parent_user']
            if pu is not None and pu != u:
                A[ix[u], ix[pu]] += J; A[ix[pu], ix[u]] += J
        h = np.zeros(len(ix))
        for i in idx:
            h[ix[S[i]['user']]] += d[i]
        m = np.tanh(h)
        if gamma:
            for _ in range(60):
                m = 0.5 * m + 0.5 * np.tanh(h + gamma * (A @ m))
        for i in idx:
            if pred[i] != 2:
                pred[i] = 0 if d[i] + kappa * m[ix[S[i]['user']]] >= 0 else 1
    return pred


GRID = [{}]
for mu in [0.0, 0.5, 1.0, 2.0]:
    for nm in (['stance', 'claim', 'mean'] if mu else ['stance']):
        e = {} if not mu else {'mu': mu, 'nli': nm}
        if mu:
            GRID.append({'kappa': 0.0, **e})
        for g, k in itertools.product([0.0, 0.5, 1.0, 2.0], [0.5, 1.0, 2.0, 100.0]):
            GRID.append({'gamma': g, 'kappa': k, **e})


def fmt(kw):
    return 'base' if not kw else ' '.join(f'{k}={v}' for k, v in kw.items())


def metrics(y, p, ttype):
    per = f1_score(y, p, labels=[0, 1, 2], average=None, zero_division=0) * 100
    r = dict(F=per[0], A=per[1], N=per[2], mF1=per.mean(), Acc=100 * (p == y).mean())
    for tt, nm in (('n', 'Noun'), ('c', 'Claim')):
        sel = ttype == tt
        if sel.any():
            r[nm] = f1(y[sel], p[sel])
    return r


def run_one(path):
    D = json.load(open(path, encoding='utf-8'))
    J = j_from_train(D['train'])
    SD, ST = prep(D['dev']), prep(D['test'])
    dev_scores = [f1(SD['y'], scd_orig(SD, J, **kw)) for kw in GRID]
    kw = GRID[int(np.argmax(dev_scores))]          # lấy cấu hình ĐẦU TIÊN đạt max (như max() trong notebook)
    base, scd = ST['P'].argmax(1), scd_orig(ST, J, **kw)
    return dict(lang=D['lang'], bname=D.get('base', 'LRKF v1'), seed=D['seed'], patience=D.get('patience', OLD_PAT[D['lang']]), kw=kw, nb_best=D.get('best'), ST=ST,
                base=base, scd=scd, mb=metrics(ST['y'], base, ST['ttype']), ms=metrics(ST['y'], scd, ST['ttype']),
                dev_base=f1(SD['y'], SD['P'].argmax(1)), dev_scd=max(dev_scores))


def boot_mean_delta(runs, B=2000, seed=0):
    """Δ macro-F1 (SCD − LRKF) trung bình qua seed; bootstrap theo target (cùng mẫu target cho mọi seed)."""
    rng = np.random.default_rng(seed)
    keys = sorted(runs[0]['ST']['groups'])
    for r in runs[1:]:
        assert sorted(r['ST']['groups']) == keys, 'các seed phải cùng tập test'
    idx = [np.array(runs[0]['ST']['groups'][k]) for k in keys]
    y = runs[0]['ST']['y']
    out = []
    for _ in range(B):
        sel = np.concatenate([idx[k] for k in rng.integers(0, len(keys), len(keys))])
        out.append(np.mean([f1(y[sel], r['scd'][sel]) - f1(y[sel], r['base'][sel]) for r in runs]))
    out = np.array(out)
    return np.percentile(out, [2.5, 97.5]), (out <= 0).mean()


files = sorted(glob.glob(os.path.join(DUMP_DIR, 'scd_dump_*.json')))
if not files:
    sys.exit(f'Không thấy scd_dump_*.json trong {DUMP_DIR}')
by_lang = collections.defaultdict(list)
for f in files:
    r = run_one(f)
    r['file'] = os.path.basename(f)
    by_lang[(r['lang'], r['bname'], r['patience'])].append(r)   # không trộn mô hình nền / patience khác nhau

for (lang, bname, pat), runs in sorted(by_lang.items(), key=lambda kv: (kv[0][0], kv[0][1], str(kv[0][2]))):
    runs.sort(key=lambda r: int(r['seed']) if str(r['seed']).isdigit() else 0)
    L = LBL[lang]
    cols = ['F', 'A', 'N', 'mF1', 'Acc'] + (['Noun', 'Claim'] if 'Noun' in runs[0]['mb'] else [])
    head = [L[0], L[1], L[2], 'Macro-F1', 'Acc'] + (['Noun', 'Claim'] if 'Noun' in cols else [])
    print('=' * 120)
    print(f'{NAME[lang]} | {bname} | early stopping patience = {pat} — {len(runs)} seed: {", ".join(str(r["seed"]) for r in runs)}')
    print(f'  {"seed / mô hình":<26}' + ''.join(f'{h:>11}' for h in head) + '   | dev mF1 | cấu hình SCD chọn trên dev')
    for r in runs:
        same = '' if r['nb_best'] is None or r['nb_best'] == fmt(r['kw']) or (r['nb_best'].startswith('base') and not r['kw']) \
            else f'  (!! notebook chọn: {r["nb_best"]})'
        print(f'  {str(r["seed"]) + "  " + bname:<26}' + ''.join(f'{r["mb"][c]:11.2f}' for c in cols) + f'   | {r["dev_base"]:6.2f}')
        print(f'  {str(r["seed"]) + "  " + bname + " + SCD":<26}' + ''.join(f'{r["ms"][c]:11.2f}' for c in cols)
              + f'   | {r["dev_scd"]:6.2f} | {fmt(r["kw"])}{same}')
    print('  ' + '-' * 110)
    for nm, key in ((bname, 'mb'), (bname + ' + SCD', 'ms')):
        M = np.array([[r[key][c] for c in cols] for r in runs])
        sd = M.std(0, ddof=1) if len(runs) > 1 else np.zeros(len(cols))
        print(f'  {"TB ± ĐLC  " + nm:<26}' + ''.join(f'{m:7.2f}±{s:<4.2f}'.rjust(11) for m, s in zip(M.mean(0), sd)))
    d = np.array([r['ms']['mF1'] - r['mb']['mF1'] for r in runs])
    ci, p0 = boot_mean_delta(runs)
    print(f'  Δ Macro-F1 (SCD − LRKF) từng seed: {", ".join(f"{x:+.2f}" for x in d)} | TB {d.mean():+.2f} '
          f'| bootstrap theo target 95% [{ci[0]:+.2f}, {ci[1]:+.2f}] P(Δ≤0)={p0:.3f}')
    print(f'  (Độ lệch chuẩn Macro-F1 của LRKF qua seed = {np.std([r["mb"]["mF1"] for r in runs], ddof=1) if len(runs) > 1 else float("nan"):.2f}'
          ' — so Δ của SCD với con số này để biết SCD có vượt nhiễu giữa các lần train không.)')
