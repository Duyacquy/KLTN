# -*- coding: utf-8 -*-
"""M1 v2 vs LRKF: bổ sung nhau ở đâu, có đoán trước được nên tin bên nào không (cổng theo đặc trưng)?
Chạy: python -X utf8 tools/m1v2_complement.py  (cần data/ZS-CSD/*.json, results/scd_dump, results/m1v2_dump)
Mọi ngưỡng / mô hình cổng khớp trên DEV; test chỉ để đo. Nhãn thật của bài cha CHỈ dùng trong bảng phân tích (cột 'cha LT thật').
"""
import json, re, collections, sys
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.linear_model import LogisticRegression

CFG = {
    'zscsd': dict(dir='data/ZS-CSD/', files=('dev_data.json', 'test_data.json'), scd='results/scd_dump/scd_dump_zh_LRKFv1_seed1234.json',
                  m1='results/m1v2_dump/m1v2_dump_zscsd.json', lang='zh'),
    'stance': dict(dir='data/Stanceosaurus_reconstructed_dialogues/', files=('dev_conversations.json', 'test_conversations.json'),
                   scd='results/scd_dump/scd_dump_en_LRKFv1_seed42.json', m1='results/m1v2_dump/m1v2_dump_stance.json', lang='en'),
}
PREF = ['反对', '反感', '不喜欢', '讨厌', '抵制', '排斥', '厌恶', '不愿意', '不支持', '不赞成', '拒绝', '吐槽', '支持', '赞成', '喜欢', '建议', '应当', '应该']
STOPC = set('的了是在和与及对把被就都也还又很更最不没有这那个一上下中之为以于而或吗呢吧啊')
STOPW = set('the a an of to in on for is are was were be been and or but that this it its with as at by from will would can could should have has had not no do does did they them their he she his her we our you your i me my so if than then there what which who about into over just also more most very all any some such only user httpurl'.split())


def core(t):
    for p in PREF:
        if t.startswith(p) and len(t) > len(p) + 1:
            return t[len(p):]
    return t


def big(s):
    c = [ch for ch in re.sub(r'[\s\W\da-zA-Z_]', '', s)]
    return {c[i] + c[i + 1] for i in range(len(c) - 1) if not (c[i] in STOPC and c[i + 1] in STOPC)}


def cw(s):
    return [w for w in re.findall(r"[a-z][a-z']+", s.lower()) if len(w) > 2 and w not in STOPW]


def mentions(s, t, lang):
    if lang == 'en':
        T = set(cw(t)); return any(w in T for w in cw(s))
    k = core(t)
    if all(ord(ch) < 128 for ch in k):
        return k.lower() in s.lower()
    return bool(big(k) & big(s))


def dist(x, lang):
    s = x['sentences']
    for k in range(len(s)):
        if mentions(s[len(s) - 1 - k], x['target'], lang):
            return k
    return 99


def thr(y, s, fn):
    best = (-1, .5)
    for t in np.arange(.05, .951, .01):
        v = fn(y, s, t)
        if v > best[0]:
            best = (v, t)
    return best[1]


pres_mf1 = lambda y, s, t: 100 * f1_score(y, (s >= t).astype(int), average='macro')


def plug(gold, P, s, t):
    pr = np.where(s >= t, np.where(P[:, 0] >= P[:, 1], 0, 1), 2)
    return 100 * f1_score(gold, pr, labels=[0, 1, 2], average='macro'), pr


def boot(tg, fn, B=2000, seed=0):
    keys = np.unique(tg); grp = [np.where(tg == k)[0] for k in keys]; rng = np.random.default_rng(seed); out = []
    for _ in range(B):
        sel = np.concatenate([grp[i] for i in rng.integers(0, len(grp), len(grp))])
        try:
            out.append(fn(sel))
        except ValueError:
            pass
    return np.mean(out), np.percentile(out, [2.5, 97.5])


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


for ds in sys.argv[1:] or ['zscsd', 'stance']:
    C = CFG[ds]
    scd = json.load(open(C['scd'], encoding='utf-8')); m1 = json.load(open(C['m1'], encoding='utf-8'))
    V = 'ctx-all' if ds == 'zscsd' else 'chain'       # biến thể dev chọn trong notebook
    R = {}
    for sp, f in zip(('dev', 'test'), C['files']):
        raw = json.load(open(C['dir'] + f, encoding='utf-8'))
        P = np.array([x['P'] for x in scd[sp]]); gold = np.array([x['label'] for x in scd[sp]])
        assert len(raw) == len(P) and all(int(r['label']) == g for r, g in zip(raw, gold))
        meta = m1['meta'][sp]; order = np.array([m['idx'] for m in meta])
        sM = np.zeros(len(raw)); sM[order] = np.mean([m1['prob'][f'{V}|{s}'][sp] for s in m1['seeds']], axis=0)
        y = (gold != 2).astype(int); sL = 1 - P[:, 2]
        lab = {(x['target'], tuple(x['sentences'])): int(x['label']) for x in raw}
        par_y = np.array([-1 if len(x['sentences']) < 2 else int(lab.get((x['target'], tuple(x['sentences'][:-1])), -1) != 2)
                          if lab.get((x['target'], tuple(x['sentences'][:-1]))) is not None else -1 for x in raw])
        R[sp] = dict(raw=raw, P=P, gold=gold, y=y, sL=sL, sM=sM, tg=np.array([x['target'] for x in raw]),
                     depth=np.array([len(x['sentences']) - 1 for x in raw]), dist=np.array([dist(x, C['lang']) for x in raw]),
                     ln=np.array([len(x['sentences'][-1]) if C['lang'] == 'zh' else len(x['sentences'][-1].split()) for x in raw]),
                     fine=np.array([str(x.get('final_annotation', '')) for x in raw]), ttype=np.array([x.get('target_type', 'c') for x in raw]),
                     par_y=par_y)
    D, T = R['dev'], R['test']
    tL, tM = thr(D['y'], D['sL'], pres_mf1), thr(D['y'], D['sM'], pres_mf1)
    pL, pM = (T['sL'] >= tL).astype(int), (T['sM'] >= tM).astype(int)
    okL, okM = pL == T['y'], pM == T['y']
    print('=' * 118)
    print(f'{ds}: M1 = {V} (ensemble 3 seed) | ngưỡng dev LRKF {tL:.2f}, M1 {tM:.2f} | test n={len(T["y"])}')
    print(f'  acc presence: LRKF {100 * okL.mean():.2f} | M1 {100 * okM.mean():.2f} | cả hai đúng {100 * (okL & okM).mean():.2f} | '
          f'chỉ LRKF đúng {100 * (okL & ~okM).mean():.2f} | chỉ M1 đúng {100 * (~okL & okM).mean():.2f} | cả hai sai {100 * (~okL & ~okM).mean():.2f}')
    orc = np.where(okL | okM, T['y'], pL)
    tP = thr(D['gold'], D['sL'], lambda g, s, t: plug(g, D['P'], s, t)[0])
    print(f'  TRẦN chọn đúng bên mỗi bài (oracle): presence acc {100 * (okL | okM).mean():.2f} ; ghép 3 lớp '
          f'{f1_score(T["gold"], np.where(orc == 1, np.where(T["P"][:, 0] >= T["P"][:, 1], 0, 1), 2), labels=[0, 1, 2], average="macro") * 100:.2f}'
          f' (LRKF ghép ngưỡng dev {plug(T["gold"], T["P"], T["sL"], tP)[0]:.2f})')

    # ---- (1) bổ sung theo nhóm ----
    def row(name, m):
        n = m.sum()
        if n < 15:
            return
        a, b = 100 * okL[m].mean(), 100 * okM[m].mean()
        try:
            aucL, aucM = roc_auc_score(T['y'][m], T['sL'][m]) * 100, roc_auc_score(T['y'][m], T['sM'][m]) * 100
        except ValueError:
            aucL = aucM = float('nan')
        print(f'    {name:<34} n={n:5d} LT {100 * T["y"][m].mean():5.1f}% | acc LRKF {a:5.1f} M1 {b:5.1f} (M1−L {b - a:+5.1f}) | '
              f'AUC LRKF {aucL:5.1f} M1 {aucM:5.1f} | chỉ L đúng {int((okL & ~okM)[m].sum()):4d} chỉ M1 đúng {int((~okL & okM)[m].sum()):4d}')
    print('  (1) THEO NHÓM (test):')
    for nm, m in [('nhãn thật: có lập trường', T['y'] == 1), ('nhãn thật: trung lập', T['y'] == 0)]:
        row(nm, m)
    for d0, d1, nm in [(0, 0, 'sâu 0'), (1, 1, 'sâu 1'), (2, 2, 'sâu 2'), (3, 99, 'sâu ≥3')]:
        row(nm, (T['depth'] >= d0) & (T['depth'] <= d1))
    for k, nm in [(0, 'tự nhắc chủ đề'), (1, 'nhắc ở 1 lượt trước'), (2, 'nhắc ở 2 lượt trước')]:
        row(nm, T['dist'] == k)
    row('nhắc ở ≥3 lượt trước', (T['dist'] >= 3) & (T['dist'] < 99)); row('cả chuỗi không nhắc', T['dist'] == 99)
    q = np.percentile(T['ln'], [33, 66])
    row(f'bài ngắn (≤{q[0]:.0f})', T['ln'] <= q[0]); row('bài vừa', (T['ln'] > q[0]) & (T['ln'] <= q[1])); row(f'bài dài (>{q[1]:.0f})', T['ln'] > q[1])
    row('cha có LT (nhãn thật)', T['par_y'] == 1); row('cha trung lập (nhãn thật)', T['par_y'] == 0)
    if ds == 'zscsd':
        row('target cụm danh từ', T['ttype'] == 'n'); row('target mệnh đề', T['ttype'] == 'c')
    else:
        for f in sorted(set(T['fine'])):
            row('nhãn gốc: ' + f[:28], T['fine'] == f)
    # độ tự tin
    cL, cM = np.abs(T['sL'] - tL), np.abs(T['sM'] - tM)
    dis = okL != okM
    print(f'  (2) KHI HAI BÊN BẤT ĐỒNG ({int(dis.sum())} bài): bên tự tin hơn (|điểm − ngưỡng|) đúng {100 * ((np.where(cM > cL, okM, okL))[dis]).mean():.1f}% '
          f'| luôn theo LRKF đúng {100 * okL[dis].mean():.1f}% | luôn theo M1 đúng {100 * okM[dis].mean():.1f}%')

    # ---- (3) cổng theo đặc trưng: hồi quy logistic khớp trên DEV ----
    def feats(Z, kind):
        a, b = logit(Z['sL']), logit(Z['sM'])
        dd = Z['dist']; dp = Z['depth']
        G = np.stack([dd == 0, dd == 1, dd == 2, (dd >= 3) & (dd < 99), dd == 99, dp == 0, dp == 1, dp == 2, dp >= 3,
                      np.log1p(Z['ln'])], 1).astype(float)
        if kind == 'blend':
            return np.stack([a, b], 1)
        if kind == 'blend+G':
            return np.concatenate([np.stack([a, b], 1), G], 1)
        if kind == 'L+G':
            return np.concatenate([a[:, None], G], 1)
        return np.concatenate([np.stack([a, b], 1), G, G * a[:, None], G * b[:, None]], 1)     # 'gate': trọng số theo nhóm
    res = {}
    for kind in ['blend', 'L+G', 'blend+G', 'gate']:
        best = None
        for Cc in [0.01, 0.1, 1.0]:
            lr = LogisticRegression(C=Cc, max_iter=3000, class_weight='balanced')
            # chọn C bằng 5-fold trên dev THEO TARGET
            keys = np.unique(D['tg']); rng = np.random.default_rng(0); fold = {k: i % 5 for i, k in enumerate(rng.permutation(keys))}
            fd = np.array([fold[t] for t in D['tg']]); oof = np.zeros(len(D['y']))
            Xd = feats(D, kind)
            for k in range(5):
                lr.fit(Xd[fd != k], D['y'][fd != k]); oof[fd == k] = lr.predict_proba(Xd[fd == k])[:, 1]
            sc = roc_auc_score(D['y'], oof)
            if best is None or sc > best[0]:
                best = (sc, Cc)
        lr = LogisticRegression(C=best[1], max_iter=3000, class_weight='balanced').fit(feats(D, kind), D['y'])
        sd, st = lr.predict_proba(feats(D, kind))[:, 1], lr.predict_proba(feats(T, kind))[:, 1]
        res[kind] = (sd, st, best[1])
    tPl = thr(D['gold'], D['sL'], lambda g, s, t: plug(g, D['P'], s, t)[0])
    print('  (3) KẾT HỢP KHỚP TRÊN DEV (C chọn bằng CV 5 phần theo target trên dev), test:')
    print(f'    {"phương pháp":<26} AUC   presence-mF1  ghép 3 lớp   || Δ so LRKF (bootstrap theo target): ΔAUC | Δghép')
    yT, gT, PT = T['y'], T['gold'], T['P']
    print(f'    {"LRKF":<26} {100 * roc_auc_score(yT, T["sL"]):5.2f}  {pres_mf1(yT, T["sL"], tL):6.2f}       {plug(gT, PT, T["sL"], tPl)[0]:6.2f}')
    print(f'    {"M1 " + V:<26} {100 * roc_auc_score(yT, T["sM"]):5.2f}  {pres_mf1(yT, T["sM"], tM):6.2f}')
    for kind, (sd, st, Cc) in res.items():
        tk = thr(D['y'], sd, pres_mf1); tg_ = thr(D['gold'], sd, lambda g, s, t: plug(g, D['P'], s, t)[0])
        dA = boot(T['tg'], lambda sel: 100 * (roc_auc_score(yT[sel], st[sel]) - roc_auc_score(yT[sel], T['sL'][sel])))
        dP = boot(T['tg'], lambda sel: plug(gT[sel], PT[sel], st[sel], tg_)[0] - plug(gT[sel], PT[sel], T['sL'][sel], tPl)[0])
        argm = lambda sel, pr: 100 * f1_score(gT[sel], pr[sel], labels=[0, 1, 2], average='macro')
        prA = PT.argmax(1); prK = plug(gT, PT, st, tg_)[1]
        dA2 = boot(T['tg'], lambda sel: argm(sel, prK) - argm(sel, prA))
        print(f'    {kind + f" (C={Cc})":<26} {100 * roc_auc_score(yT, st):5.2f}  {pres_mf1(yT, st, tk):6.2f}       '
              f'{plug(gT, PT, st, tg_)[0]:6.2f}   || {dA[0]:+.2f} [{dA[1][0]:+.2f},{dA[1][1]:+.2f}] | {dP[0]:+.2f} [{dP[1][0]:+.2f},{dP[1][1]:+.2f}]')
        print(f'      -> so LRKF argmax ({argm(np.arange(len(gT)), prA):.2f}): Δghép {dA2[0]:+.2f} [{dA2[1][0]:+.2f},{dA2[1][1]:+.2f}]')

    # ---- (4) vì sao tách N tốt hơn mà Macro-F1 3 lớp không tăng: chiều LRKF trên các bài bị đổi ----
    sd, st, _ = res['blend']
    tg_ = thr(D['gold'], sd, lambda g, s, t: plug(g, D['P'], s, t)[0])
    _, prB = plug(gT, PT, st, tg_); _, prL = plug(gT, PT, T['sL'], tPl)
    up = (prL == 2) & (prB != 2); dn = (prL != 2) & (prB == 2)
    dirok = lambda m: 100 * (np.where(PT[:, 0] >= PT[:, 1], 0, 1)[m & (gT != 2)] == gT[m & (gT != 2)]).mean()
    print(f'  (4) TRỘN (blend) so với LRKF, ghép 3 lớp: {int(up.sum())} bài N->có LT (thật có LT {100 * (gT[up] != 2).mean():.1f}%, '
          f'chiều LRKF đúng trên số thật có LT {dirok(up):.1f}%) | {int(dn.sum())} bài có LT->N (thật N {100 * (gT[dn] == 2).mean():.1f}%)')
    print(f'      chiều LRKF đúng trên MỌI bài thật có LT: {dirok(np.ones(len(gT), bool)):.1f}%')
