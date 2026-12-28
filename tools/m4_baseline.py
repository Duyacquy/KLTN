# -*- coding: utf-8 -*-
"""MỐC B3, B4 CỦA M4, chấm trên ĐÚNG cách phát biểu + ĐÚNG phần chia chéo mà M4 dùng (docs/M4_THIET_KE.txt mục 6).
  B3 điền khuyết zero-shot: PLM chưa huấn luyện điền [MASK] (ZS 支持 − 反对, Stance true − false).
  B4 PLM đông cứng + hồi quy logistic trên đặc trưng của chính câu điền khuyết đó.
Chỉ đọc train + dev. Không cần GPU (4 phần chạy song song khoảng 3 phút).
  python -X utf8 tools/m4_baseline.py emb zscsd <phần> <số phần> <thư mục tạm>     (chạy đủ các phần; stance tương tự)
  python -X utf8 tools/m4_baseline.py fit zscsd <thư mục tạm>                      -> results/m4_dump/m4_base_zscsd.json
"""
import glob, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, 'nbgen'))
import m4_data as M

mode, ds = sys.argv[1:3]
TR, DV = (M.pick_phrasing(M.load_split(ds, 'train')), M.load_split(ds, 'dev'))
S = [('train', e) for e in TR if e['y'] < 2] + [('dev', e) for e in DV if e['y'] < 2]
if mode == 'emb':
    import torch
    from transformers import AutoTokenizer, AutoModelForMaskedLM
    sh, ns, out = int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; torch.set_num_threads(3)
    n = M.CFG_ALL[ds]['model']; tk = AutoTokenizer.from_pretrained(n); m = AutoModelForMaskedLM.from_pretrained(n).eval(); K = tk.mask_token
    head = m.cls if hasattr(m, 'cls') else m.lm_head
    zh = ds == 'zscsd'

    def prompt(e):                                         # cùng câu hỏi với tools/m4_pretest/0_emb.py
        if zh:
            return f"{e['child'][:70]}。总之，我{K}{K}{e['target'][:24]}。"
        return ' '.join(e['child'].split()[:40]) + f" . So I think it is {K} that {' '.join(e['target'].split()[:20])}"
    ix = sorted(range(len(S)), key=lambda i: len(prompt(S[i][1])))[sh::ns]
    Z, F, t0 = np.zeros(len(ix)), np.zeros((len(ix), 1536), 'f4'), time.time()
    with torch.inference_mode():
        for b in range(0, len(ix), 16):
            q = ix[b:b + 16]; enc = tk([prompt(S[i][1]) for i in q], padding=True, truncation=True, max_length=128, return_tensors='pt')
            h = m.base_model(**enc, output_hidden_states=True).hidden_states; a = enc['attention_mask'][..., None].float()
            F[b:b + len(q), :768] = ((h[-2] * a).sum(1) / a.sum(1)).numpy()
            for j in range(len(q)):
                p = (enc['input_ids'][j] == tk.mask_token_id).nonzero()[:, 0]
                if len(p) < (2 if zh else 1):              # câu quá dài, [MASK] bị cắt -> để 0
                    continue
                F[b + j, 768:] = h[-2][j, p[0]].numpy(); lp = head(h[-1][j, p][None])[0].log_softmax(-1); t = tk.convert_tokens_to_ids
                Z[b + j] = float(lp[0, t('支')] + lp[1, t('持')] - lp[0, t('反')] - lp[1, t('对')]) if zh else float(lp[0, t('true')] - lp[0, t('false')])
    np.savez(os.path.join(out, f'm4base_{ds}_{sh}.npz'), ix=ix, Z=Z, F=F); print(ds, sh, 'xong', len(ix), f'{time.time() - t0:.0f}s')
else:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    P = [np.load(f) for f in sorted(glob.glob(os.path.join(sys.argv[3], f'm4base_{ds}_*.npz')))]
    ix = np.concatenate([p['ix'] for p in P]); assert sorted(ix) == list(range(len(S))), 'thiếu phần'
    o = np.argsort(ix); Z = np.concatenate([p['Z'] for p in P])[o]; F = np.concatenate([p['F'] for p in P])[o]
    tr = np.array([s == 'train' for s, _ in S]); t = np.array([e['target'] for _, e in S]); d = np.array([1 if e['y'] == 0 else -1 for _, e in S])
    fold = M.make_folds(TR); fo = np.array([fold.get(x, -1) for x in t]); rng = np.random.default_rng(0)
    fit = np.zeros(len(S), bool)                           # học trên ≤ 10 bài mỗi phe mỗi chủ đề như phép thử trước
    for x in np.unique(t[tr]):
        for s in (1, -1):
            fit[rng.permutation(np.where((t == x) & (d == s))[0])[:10]] = True
    C = {'zscsd': 1e-3, 'stance': 1e-4}[ds]; g = np.zeros(len(S))
    for k in range(M.N_FOLDS):
        a = fit & (fo != k) & (fo >= 0); sc = StandardScaler().fit(F[a]); lr = LogisticRegression(C=C, max_iter=500, fit_intercept=False).fit(sc.transform(F[a]), d[a])
        g[fo == k] = lr.decision_function(sc.transform(F[fo == k])); g[~tr] += lr.decision_function(sc.transform(F[~tr])) / M.N_FOLDS
    r = lambda v, s: [round(float(x), 5) for x in v[s]]; out = os.path.join(HERE, '..', 'results', 'm4_dump', f'm4_base_{ds}.json'); os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({'dataset': ds, **{s: dict(idx=[e['idx'] for q, e in S if q == s], dien_khuyet=r(Z, sel), dong_cung=r(g, sel)) for s, sel in (('train', tr), ('dev', ~tr))}}, open(out, 'w'))
    print('đã ghi', os.path.normpath(out))
