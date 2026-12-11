# -*- coding: utf-8 -*-
"""Sinh notebook baseline Stanceosaurus (Zheng et al., EMNLP 2022) — tái hiện theo bài báo, không chỉnh theo dataset.
Code chung: tools/nbgen/stbase_cell.py (giống hệt ở mọi notebook; chỉ cell cài đặt khác: dataset + seed).
Chạy (từ gốc repo): python -X utf8 tools/nbgen/make_stbase.py
-> notebooks/00_baselines/stbase-{zscsd,stance}-seed{42,1234,2025}.ipynb (6 notebook, chạy song song được)
-> stbase_dump_*.json -> results/stbase_dump/ -> node tools/baseline_seeds.js results/stbase_dump
Siêu tham số CỐ ĐỊNH (2026-12-10, không chỉnh trên dev của đề tài; bài gốc không công bố giá trị đã chọn):
  LR 3e-5 (Stanceosaurus 2.0, phụ lục E), β 0.9999 và γ 1.0 (code CB focal của Baheti / ToxiChat).
"""
import json
import os
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'notebooks', '00_baselines')
CELL = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stbase_cell.py'), encoding='utf-8').read()
SEEDS = [42, 1234, 2025]

LR, BETA, GAMMA = 3e-5, 0.9999, 1.0
NAME = {'zscsd': 'ZS-CSD', 'stance': 'Stanceosaurus'}
DATA_NOTE = {'zscsd': 'dataset ZS-CSD (train_data.json, dev_data.json, test_data.json)',
             'stance': 'dataset Stanceosaurus reconstructed (train_conversations.json, …)'}
TIME = {'zscsd': '~1 giờ (ước đoán, T4, FP32)', 'stance': '~15–20 phút (ước đoán, T4, FP32)'}


def lines(t):
    L = t.split('\n')
    return [l + '\n' for l in L[:-1]] + ([L[-1]] if L[-1] else [])


def cell(kind, text):
    c = dict(cell_type=kind, id=uuid.uuid4().hex[:8], metadata={}, source=lines(text.rstrip('\n')))
    if kind == 'code':
        c.update(execution_count=None, outputs=[])
    return c


def md(ds, seed):
    return (
        f'# Baseline Stanceosaurus — {NAME[ds]} — seed {seed}\n\n'
        '**Tái hiện phương pháp của bài Stanceosaurus (Zheng et al., EMNLP 2022, §4.1–4.3), không chỉnh theo dataset:** '
        'phân loại cặp câu `[CLS] claim [SEP] text` (text = bài cần đoán + bài cha + tiêu đề URL), thay @tên/URL bằng '
        '`@USER`/`HTTPURL`, **class-balanced focal loss** (Cui et al. 2019), 10 epoch, Adam, batch 8, '
        'chọn checkpoint theo Macro-F1 dev, không early stopping (ngoại lệ của quy ước patience 3 của đề tài). '
        'Chi tiết bài không nêu (cách cài CB focal, lịch LR, clip) lấy theo code của nhóm tác giả (Baheti et al. 2021, ToxiChat).\n\n'
        + ('Backbone `vinai/bertweet-base`, max_len 128 (đúng chú thích 8 của bài cho BERTweet-base; bài có báo cáo cấu hình này ở Table 5). '
           if ds == 'stance' else
           'ZS-CSD tiếng Trung: backbone `hfl/chinese-roberta-wwm-ext` (kiến trúc BERT, cùng backbone với LRKF / SITPCL), '
           'max_len 256 ("as in BERT" theo bài). Mọi thứ khác giữ y như bản Stanceosaurus. ')
        + '\n\n'
        '**Siêu tham số cố định, không chỉnh trên dữ liệu của đề tài** (bài gốc chỉ nêu lưới tìm, không công bố giá trị chọn): '
        'LR = 3e-5 (Stanceosaurus 2.0 cùng nhóm, arXiv 2402.03642, phụ lục E: lấy từ cấu hình tốt nhất của mô hình gốc); '
        'β = 0.9999, γ = 1.0 (giá trị trong code CB focal của Baheti, đồng tác giả).\n\n'
        f'**Seed = {seed}**, một trong 3 seed {{42, 1234, 2025}}. Thời gian: {TIME[ds]}.\n\n'
        '**Cần lấy:** dòng `TEST ...` cuối notebook + **tải file `stbase_dump_*.json`** (tab Output) về '
        '`results/stbase_dump/`, rồi chạy `node tools/baseline_seeds.js results/stbase_dump` để có TB ± ĐLC qua 3 seed.\n\n'
        '**Chạy thử trước:** đặt `SMOKE = True` (48 mẫu mỗi tập, 1 epoch) để kiểm tra, rồi đặt lại `False` và Save & Run All.\n\n'
        f'**Cài đặt Kaggle:** GPU (T4/P100), Internet ON (tải backbone), thêm {DATA_NOTE[ds]}.'
    )


def setup(ds, seed):
    return ('!pip install -q emoji\n' if ds == 'stance' else '') + (
        f"DATASET = '{ds}'\nSEED = {seed}\n"
        "SMOKE = False      # True = chạy thử nhỏ (48 mẫu, 1 epoch)\n"
        "USE_AMP = False    # False = FP32 như code nhóm tác giả\n"
        f"LR, BETA, GAMMA = {LR!r}, {BETA!r}, {GAMMA!r}   # cố định: LR theo Stanceosaurus 2.0; β, γ theo code Baheti (ToxiChat)\n")


def notebook(ds, seed):
    return dict(cells=[cell('markdown', md(ds, seed)), cell('code', setup(ds, seed)), cell('code', CELL)],
                metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                              language_info=dict(name='python')),
                nbformat=4, nbformat_minor=5)


def save(name, nb):
    p = os.path.join(OUT, name)
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
        f.write('\n')
    print('wrote', os.path.relpath(p, ROOT))


for ds in ('zscsd', 'stance'):
    for s in SEEDS:
        save(f'stbase-{ds}-seed{s}.ipynb', notebook(ds, s))
