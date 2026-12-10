# -*- coding: utf-8 -*-
"""Sinh notebook SITPCL cho các seed còn lại từ bản mẫu seed 42 (người dùng viết, 2026-12-09).
Bản mẫu: notebooks/00_baselines/sitpcl-{zscsd,stance}-seed42.ipynb. Bản sinh ra CHỈ khác ở seed
(tiêu đề, dòng "**Seed = ...**", dòng SEED = ... ở cell cài đặt) và không mang output của lần chạy mẫu.
Chạy (từ gốc repo): python -X utf8 tools/nbgen/make_sitpcl_seeds.py
"""
import copy
import json
import os

DIR = os.path.join('notebooks', '00_baselines')
SEEDS = [1234, 2025]          # seed 42 là bản mẫu; tập seed chung {42, 1234, 2025}


def sub_once(text, a, b, where):
    n = text.count(a)
    if n != 1:
        raise SystemExit(f'"{a}" xuất hiện {n} lần trong {where} (cần đúng 1)')
    return text.replace(a, b)


def lines(t):
    L = t.split('\n')
    return [l + '\n' for l in L[:-1]] + ([L[-1]] if L[-1] else [])


for ds in ('zscsd', 'stance'):
    src = os.path.join(DIR, f'sitpcl-{ds}-seed42.ipynb')
    base = json.load(open(src, encoding='utf-8'))
    for seed in SEEDS:
        nb = copy.deepcopy(base)
        md, setup = nb['cells'][0], nb['cells'][1]
        t = ''.join(md['source'])
        t = sub_once(t, ' — seed 42\n', f' — seed {seed}\n', 'tiêu đề')
        t = sub_once(t, '**Seed = 42**', f'**Seed = {seed}**', 'markdown')
        md['source'] = lines(t)
        t = ''.join(setup['source'])
        t = sub_once(t, 'SEED = 42\n', f'SEED = {seed}\n', 'cell cài đặt')
        setup['source'] = lines(t)
        for c in nb['cells']:                     # bỏ output của lần chạy mẫu
            if c['cell_type'] == 'code':
                c['outputs'], c['execution_count'] = [], None
            c.get('metadata', {}).pop('execution', None)
            c.get('metadata', {}).pop('papermill', None)
        nb['metadata'].pop('papermill', None)
        nb['metadata'].pop('widgets', None)
        out = os.path.join(DIR, f'sitpcl-{ds}-seed{seed}.ipynb')
        with open(out, 'w', encoding='utf-8') as f:
            json.dump(nb, f, ensure_ascii=False, indent=1)
            f.write('\n')
        print('wrote', out)
