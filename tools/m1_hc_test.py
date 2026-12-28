# -*- coding: utf-8 -*-
"""KIỂM ĐỊNH M1 NHƯ MODULE BÙ — HC1 / HC2 (tiêu chí chốt 2026-12-09, docs/KET_QUA_M1V2.txt mục 6).
Chạy: python -X utf8 tools/m1_hc_test.py > results/m1_hc_output.txt      (CPU, dưới 1 phút)
Cần: results/scd_dump/*_p3.json, results/m1v2_dump/*.json. Mọi thứ khớp trên DEV; test chỉ để đo.

TIÊU CHÍ (nguyên văn 2026-12-09, không sửa):
  HC1 Stance: LRKF ⊕ M1 > LRKF argmax, TB 3 seed LRKF, CI bootstrap theo target > 0; VÀ LRKF ⊕ M1 > LRKF ⊕ LRKF(seed khác).
  HC2 ZS:     LRKF ⊕ M1 không thua LRKF argmax (cận dưới CI > −1); không kỳ vọng tăng.
  Ghép: LogReg 2 đặc trưng [logit P_LRKF(có LT), logit P_M1(có LT)] học trên dev, KHÔNG ngưỡng cứng:
        P'(N) = 1 − p_ghép ; P'(F), P'(A) = p_ghép · (pF, pA)/(pF + pA) của LRKF ; rồi argmax.
  Đối chứng: thay logit M1 bằng logit LRKF seed khác, đúng công thức trên.

NHỮNG ĐIỂM TIÊU CHÍ CHƯA GHI RÕ — CHỐT 2026-12-27, TRƯỚC KHI CHẠY LẦN ĐẦU:
  (1) LRKF Stance = bản thống nhất (LRKFunified, bản của bảng chính), seed 42/1234/2025, patience 3.
  (2) LRKF ZS     = seed 1234/2025 (patience 3). Seed 42 KHÔNG gộp vào TB: dump không ghi patience, scd_seeds.py xếp vào
      patience 5 (quy ước: không lấy trung bình lẫn patience). Seed 42 in riêng để tham khảo.
  (3) M1 = ensemble 3 seed của biến thể DEV chọn (ZS 'ctx-all', Stance 'chain') như mục 6. Độ nhạy: cùng 1 biến thể cho cả 2.
  (4) LogReg giữ y như mục 6: class_weight='balanced', C ∈ {0.01, 0.1, 1} chọn bằng CV 5 phần theo target trên dev (AUC).
      Độ nhạy: class_weight=None.
  (5) Vế 2 của HC1: cần TB Δ > 0; in kèm CI, chỉ gọi là "chắc chắn" khi cận dưới > 0.
  (6) Bootstrap theo target 2000 lần, mỗi lần dùng CÙNG tập target cho mọi seed / hệ; Δ = TB qua các seed LRKF.
  Đối chứng thêm (chỉ để hiểu, không phải tiêu chí): LRKF hiệu chỉnh lại (LogReg 1 đặc trưng, không M1);
  LRKF ⊕ 1 seed M1 (công bằng 1 đối 1); LRKF ⊕ TB các seed LRKF còn lại.
"""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SCD = 'results/scd_dump/scd_dump_'
CFG = {
    'stance': dict(main={s: f'{SCD}en_LRKFunified_seed{s}_p3.json' for s in (42, 1234, 2025)}, extra={},
                   m1='results/m1v2_dump/m1v2_dump_stance.json', var='chain'),
    'zscsd': dict(main={s: f'{SCD}zh_LRKFv1_seed{s}_p3.json' for s in (1234, 2025)}, extra={42: f'{SCD}zh_LRKFv1_seed42.json'},
                  m1='results/m1v2_dump/m1v2_dump_zscsd.json', var='ctx-all'),
}
B = 2000


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def load(ds):
    C = CFG[ds]
    L = {}
    for s, f in {**C['main'], **C['extra']}.items():
        d = json.load(open(f, encoding='utf-8'))
        assert d['seed'] == s and (s in C['extra'] or d['patience'] == 3), f
        L[s] = {sp: np.array([x['P'] for x in d[sp]], float) for sp in ('dev', 'test')}
        meta = {sp: ([x['label'] for x in d[sp]], [x['target'] for x in d[sp]]) for sp in ('dev', 'test')}
        if 'ref' in locals():
            assert meta == ref, f'{f}: khác thứ tự mẫu'
        ref = meta
    gold = {sp: np.array(ref[sp][0]) for sp in ref}
    tg = {sp: np.array(ref[sp][1]) for sp in ref}
    m = json.load(open(C['m1'], encoding='utf-8'))
    assert m['best_variant'] == C['var']
    M = {}
    for sp in ('dev', 'test'):
        idx = np.array([r['idx'] for r in m['meta'][sp]])
        assert sorted(idx) == list(range(len(gold[sp])))
        assert all(r['y'] == int(gold[sp][r['idx']] != 2) for r in m['meta'][sp])
        for v in m['variants']:
            for s in m['seeds']:
                a = np.zeros(len(idx)); a[idx] = m['prob'][f'{v}|{s}'][sp]
                M.setdefault((v, s), {})[sp] = a
    for v in m['variants']:
        M[(v, 'ens')] = {sp: np.mean([M[(v, s)][sp] for s in m['seeds']], 0) for sp in ('dev', 'test')}
    return L, M, gold, tg, m['seeds']


def combine(feat_dev, feat_test, y, tg_dev, cw='balanced'):
    """LogReg khớp trên dev; C chọn bằng CV 5 phần theo target (y như m1v2_complement.py). -> p(có LT) dev, test, hệ số."""
    keys = np.unique(tg_dev); rng = np.random.default_rng(0)
    fold = {k: i % 5 for i, k in enumerate(rng.permutation(keys))}
    fd = np.array([fold[t] for t in tg_dev]); best = None
    for C in (0.01, 0.1, 1.0):
        oof = np.zeros(len(y))
        for k in range(5):
            lr = LogisticRegression(C=C, max_iter=3000, class_weight=cw).fit(feat_dev[fd != k], y[fd != k])
            oof[fd == k] = lr.predict_proba(feat_dev[fd == k])[:, 1]
        sc = roc_auc_score(y, oof)
        if best is None or sc > best[0]:
            best = (sc, C)
    lr = LogisticRegression(C=best[1], max_iter=3000, class_weight=cw).fit(feat_dev, y)
    return lr.predict_proba(feat_dev)[:, 1], lr.predict_proba(feat_test)[:, 1], (*lr.coef_[0], lr.intercept_[0], best[1])


def soft_plug(P, p):
    """Ghép không ngưỡng: thay P(N) bằng 1 − p, giữ tỉ lệ pF : pA của LRKF, argmax."""
    q = P[:, :2].sum(1, keepdims=True)                       # dump làm tròn: có bài pF = pA = 0 -> chia đều (hoà)
    r = np.where(q > 0, P[:, :2] / np.where(q > 0, q, 1), 0.5)
    return np.column_stack([p * r[:, 0], p * r[:, 1], 1 - p]).argmax(1)


class Boot:
    """Bootstrap theo target bằng ma trận nhầm lẫn từng target (nhanh, đúng bằng lấy lại mẫu cả target)."""
    def __init__(self, gold, tg, seed=0):
        self.gold = gold; self.keys, self.t = np.unique(tg, return_inverse=True); n = len(self.keys)
        rng = np.random.default_rng(seed)
        self.W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)]).astype(float)
        self.W = np.vstack([np.ones(n), self.W])            # dòng 0 = tập gốc

    def f1(self, pred):
        n = len(self.keys); C = np.zeros((n, 3, 3)); np.add.at(C, (self.t, self.gold, pred), 1)
        K = np.tensordot(self.W, C, 1); tp = np.einsum('bii->bi', K)
        return 100 * (2 * tp / np.maximum(K.sum(1) + K.sum(2), 1e-9)).mean(1)

    def auc(self, s):
        n = len(self.keys); y = self.gold != 2; o = np.argsort(s, kind='stable')
        # số cặp (dương ở target a) thắng (âm ở target b), hoà tính 0.5
        A = np.zeros((n, n)); below = np.zeros(n); i = 0; so, yo, to = s[o], y[o], self.t[o]
        while i < len(o):
            j = i
            while j < len(o) and so[j] == so[i]:
                j += 1
            neg = np.bincount(to[i:j][~yo[i:j]], minlength=n)
            for a in to[i:j][yo[i:j]]:
                A[a] += below + 0.5 * neg
            below += neg; i = j
        pos = np.bincount(self.t[y], minlength=n); ne = np.bincount(self.t[~y], minlength=n)
        return 100 * ((self.W @ A) * self.W).sum(1) / ((self.W @ pos) * (self.W @ ne))


def fmt(d):
    lo, hi = np.percentile(d[1:], [2.5, 97.5])
    return f'{d[0]:+.2f} [{lo:+.2f}, {hi:+.2f}]', lo


def run(ds):
    L, M, gold, tg, m1seeds = load(ds); C = CFG[ds]; main = list(C['main']); y = {sp: (gold[sp] != 2).astype(int) for sp in gold}
    boot = {sp: Boot(gold[sp], tg[sp]) for sp in gold}; coefs = {}

    def system(s, other, cw='balanced', tag=None):
        """other: list điểm bổ sung {dev, test} (rỗng = chỉ hiệu chỉnh LRKF). -> dict F1 (bootstrap) dev/test, AUC test, pred."""
        ft = {sp: np.column_stack([logit(1 - L[s][sp][:, 2])] + [logit(o[sp]) for o in other]) for sp in gold}
        pd_, pt, co = combine(ft['dev'], ft['test'], y['dev'], tg['dev'], cw)
        if tag:
            coefs[(s, tag)] = co
        pr = {'dev': soft_plug(L[s]['dev'], pd_), 'test': soft_plug(L[s]['test'], pt)}
        return dict(dev=boot['dev'].f1(pr['dev']), test=boot['test'].f1(pr['test']), auc=boot['test'].auc(pt), pred=pr['test'])

    S = {}
    for s in main + list(C['extra']):
        for sp in gold:                                          # ghép với chính nó phải = argmax (trừ bài hoà do làm tròn)
            srt = np.sort(L[s][sp], 1); tie = srt[:, 2] - srt[:, 1] < 1e-9
            assert (soft_plug(L[s][sp], 1 - L[s][sp][:, 2]) == L[s][sp].argmax(1))[~tie].all()
        q = {o: {sp: 1 - L[o][sp][:, 2] for sp in gold} for o in main if o != s}
        S[s] = {
            'LRKF argmax': dict(dev=boot['dev'].f1(L[s]['dev'].argmax(1)), test=boot['test'].f1(L[s]['test'].argmax(1)),
                                auc=boot['test'].auc(1 - L[s]['test'][:, 2]), pred=L[s]['test'].argmax(1)),
            'LRKF hiệu chỉnh (không M1)': system(s, []),
            'LRKF ⊕ M1': system(s, [M[(C['var'], 'ens')]], tag='M1'),
        }
        ctl = [system(s, [q[o]], tag=f'LRKF{o}') for o in q]
        S[s]['LRKF ⊕ LRKF(seed khác)'] = {k: np.mean([c[k] for c in ctl], 0) for k in ('dev', 'test', 'auc')}
        S[s]['LRKF ⊕ TB LRKF còn lại'] = system(s, [{sp: np.mean([q[o][sp] for o in q], 0) for sp in gold}])
        one = [system(s, [M[(C['var'], k)]]) for k in m1seeds]
        S[s]['LRKF ⊕ 1 seed M1 (TB 3)'] = {k: np.mean([c[k] for c in one], 0) for k in ('dev', 'test', 'auc')}
        S[s]['LRKF ⊕ M1, LogReg không cân lớp'] = system(s, [M[(C['var'], 'ens')]], cw=None)
        S[s]['LRKF ⊕ LRKF khác, không cân lớp'] = {k: np.mean([system(s, [q[o]], cw=None)[k] for o in q], 0) for k in ('dev', 'test', 'auc')}
        for v in ('tgt+par', 'ctx-all', 'chain'):
            if v != C['var']:
                S[s][f'LRKF ⊕ M1 {v}'] = system(s, [M[(v, 'ens')]])

    print('=' * 122); print(f'{ds}: M1 = {C["var"]} (ensemble 3 seed) | LRKF seed {main} (patience 3) | test {len(gold["test"])} mẫu, {len(boot["test"].keys)} target')
    names = list(S[main[0]])
    print(f'  {"Macro-F1 3 lớp TEST":<34}' + ''.join(f'{"seed " + str(s):>11}' for s in main) + f'{"TB":>9} | {"TB dev":>7} | {"TB AUC":>7} | Δ Macro-F1 so LRKF argmax (TB)')
    avg = {n: {k: np.mean([S[s][n][k] for s in main], 0) for k in ('dev', 'test', 'auc')} for n in names}
    for n in names:
        print(f'  {n:<34}' + ''.join(f'{S[s][n]["test"][0]:11.2f}' for s in main) + f'{avg[n]["test"][0]:9.2f} | {avg[n]["dev"][0]:7.2f} | {avg[n]["auc"][0]:7.2f} | '
              + ('' if n == names[0] else fmt(avg[n]['test'] - avg[names[0]]['test'])[0]))
    print('  Hệ số LogReg (logit LRKF, logit bổ sung, hằng số, C):')
    for (s, t), co in coefs.items():
        print(f'    seed {s} ⊕ {t:<9}' + '  '.join(f'{c:+.3f}' for c in co[:-1]) + f'  C={co[-1]}')
    A, Mx, Ct = 'LRKF argmax', 'LRKF ⊕ M1', 'LRKF ⊕ LRKF(seed khác)'
    d1, lo1 = fmt(avg[Mx]['test'] - avg[A]['test']); d2, lo2 = fmt(avg[Mx]['test'] - avg[Ct]['test'])
    print(f'  TỪNG SEED  LRKF ⊕ M1 − LRKF argmax: ' + ' | '.join(f'{s}: {fmt(S[s][Mx]["test"] - S[s][A]["test"])[0]}' for s in main))
    print(f'  (a) LRKF ⊕ M1 − LRKF argmax            : {d1}')
    print(f'  (b) LRKF ⊕ M1 − LRKF ⊕ LRKF(seed khác) : {d2}')
    print(f'      tham khảo: ⊕ M1 − hiệu chỉnh không M1  : {fmt(avg[Mx]["test"] - avg["LRKF hiệu chỉnh (không M1)"]["test"])[0]}')
    print(f'      tham khảo: ⊕ 1 seed M1 − ⊕ LRKF khác   : {fmt(avg["LRKF ⊕ 1 seed M1 (TB 3)"]["test"] - avg[Ct]["test"])[0]}')
    print(f'      tham khảo: ⊕ M1 − ⊕ TB LRKF còn lại    : {fmt(avg[Mx]["test"] - avg["LRKF ⊕ TB LRKF còn lại"]["test"])[0]}')
    print(f'      độ nhạy, LogReg không cân lớp: ⊕ M1 − ⊕ LRKF khác {fmt(avg["LRKF ⊕ M1, LogReg không cân lớp"]["test"] - avg["LRKF ⊕ LRKF khác, không cân lớp"]["test"])[0]}')
    print(f'  AUC "có lập trường": ⊕ M1 − LRKF {fmt(avg[Mx]["auc"] - avg[A]["auc"])[0]} | ⊕ M1 − ⊕ LRKF khác {fmt(avg[Mx]["auc"] - avg[Ct]["auc"])[0]}')
    if ds == 'stance':
        print(f'  ==> HC1: vế 1 (cận dưới CI > 0) {"ĐẠT" if lo1 > 0 else "TRƯỢT"} ; vế 2 (TB > đối chứng) '
              f'{"ĐẠT" if (avg[Mx]["test"] - avg[Ct]["test"])[0] > 0 else "TRƯỢT"}{" chắc chắn" if lo2 > 0 else " (CI chứa 0)" }'
              f' => HC1 {"ĐẠT" if lo1 > 0 and (avg[Mx]["test"] - avg[Ct]["test"])[0] > 0 else "TRƯỢT"}')
    else:
        print(f'  ==> HC2 (cận dưới CI > −1): {"ĐẠT" if lo1 > -1 else "TRƯỢT"}')
        for s in C['extra']:
            print(f'  Riêng seed {s} (không rõ patience, KHÔNG gộp): argmax {S[s][A]["test"][0]:.2f} | ⊕ M1 {S[s][Mx]["test"][0]:.2f} | Δ {fmt(S[s][Mx]["test"] - S[s][A]["test"])[0]}')
    # vì sao: những bài bị đổi quyết định Neutral
    g = gold['test']
    for s in main:
        a, b = S[s][A]['pred'], S[s][Mx]['pred']; up, dn = (a == 2) & (b != 2), (a != 2) & (b == 2)
        ok = lambda m: 100 * (b[m & (g != 2)] == g[m & (g != 2)]).mean() if (m & (g != 2)).any() else float('nan')
        print(f'  seed {s}: N -> có LT {up.sum():4d} bài (thật có LT {100 * (g[up] != 2).mean():.1f}%, trong đó đúng hướng {ok(up):.1f}%) | '
              f'có LT -> N {dn.sum():4d} bài (thật N {100 * (g[dn] == 2).mean():.1f}%)')


if __name__ == '__main__':
    for ds in ('stance', 'zscsd'):
        run(ds)
