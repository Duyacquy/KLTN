# -*- coding: utf-8 -*-
"""ĐIỀN KHUYẾT ZERO-SHOT CHO MỌI BÀI DEV (kể cả trung lập) — bản của tools/m4_baseline.py chỉ khác tập bài được chấm.
  HF_HUB_OFFLINE=1 python -X utf8 tools/gp_cloze.py emb zscsd|stance <phần> <số phần> <thư mục tạm>   (4 phần, khoảng 100 giây)
  thêm chữ 'train' ở cuối: chấm MỌI bài train (mỗi nhóm chủ đề 1 cách phát biểu), dùng cho bậc N4 - N5 của docs/BAC_THANG_THIET_KE.txt.
  python -X utf8 tools/gp_cloze.py gop zscsd|stance <thư mục tạm> train   -> results/gp_dump/cloze_train_<dataset>.json
  chữ 'test' ở cuối (cả emb lẫn gop): như trên cho bài test -> cloze_test_<dataset>.json. Chỉ dùng CÂU và CHỦ ĐỀ, không dùng nhãn, không in điểm nào.
Cột Z của các file .npz, xếp lại theo ix -> results/gp_dump/cloze_dev_<dataset>.json. Trên bài F/A trùng khớp B3 trong m4_base_*.json."""
import glob, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, 'nbgen'))
import m4_data as M

mode, ds = sys.argv[1:3]
TRAIN, TEST = sys.argv[-1] == 'train', sys.argv[-1] == 'test'
S = [('train', e) for e in M.pick_phrasing(M.load_split(ds, 'train'))] if TRAIN else [(sp, {k: v for k, v in e.items() if k != 'y'}) for sp in ['test' if TEST else 'dev'] for e in M.load_split(ds, sp)]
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
if mode == 'gop':
    assert TRAIN or TEST, 'chế độ gop chỉ dùng cho train, test'
    z = np.full(len(S), np.nan)
    for f in glob.glob(f'{sys.argv[3]}/m4base_{ds}_*.npz'):
        d = np.load(f); z[d['ix']] = d['Z']
    assert not np.isnan(z).any(), 'thiếu phần'
    if TEST:
        json.dump(dict(dataset=ds, split='test', mo_ta='log(ủng hộ) - log(phản đối) của câu điền khuyết, PLM chưa huấn luyện; không dùng nhãn', idx=[e['idx'] for _, e in S], dien_khuyet=[round(float(v), 5) for v in z]),
                  open(os.path.join(HERE, '..', 'results', 'gp_dump', f'cloze_test_{ds}.json'), 'w', encoding='utf-8'), ensure_ascii=False); print(ds, 'test: đã ghi', len(z), 'bài'); sys.exit()
    old = json.load(open(os.path.join(HERE, '..', 'results', 'm4_dump', f'm4_base_{ds}.json'), encoding='utf-8'))['train']; pos = {e['idx']: i for i, (_, e) in enumerate(S)}
    gap = np.abs(z[[pos[i] for i in old['idx']]] - np.array(old['dien_khuyet'])).max(); print(f'{ds}: {len(z)} bài; lệch lớn nhất so với B3 của M4 trên bài F/A: {gap:.4f}'); assert gap < .02
    json.dump(dict(dataset=ds, split='train', mo_ta='log(ủng hộ) - log(phản đối) của câu điền khuyết, PLM chưa huấn luyện; mọi bài train sau pick_phrasing', idx=[e['idx'] for _, e in S], dien_khuyet=[round(float(v), 5) for v in z]),
              open(os.path.join(HERE, '..', 'results', 'gp_dump', f'cloze_train_{ds}.json'), 'w', encoding='utf-8'), ensure_ascii=False)
