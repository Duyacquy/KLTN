"""Sinh notebook ABLATION của LRKF: bỏ lần lượt từng luồng trong 3 luồng tri thức (LKL / CRL / LRL).

Dùng đúng 2 notebook của BẢNG CHÍNH (TONG_HOP_KLTN_LRKF.txt mục 0 CHỐT, 9.1), đúng seed cố định của từng dataset:
  ZS-CSD        : notebooks/04_scd/scd-zscsd-seed1234.ipynb          (LRKF 45.61)
  Stanceosaurus : notebooks/04_scd/scd-stance-unified-seed42.ipynb   (LRKF thống nhất 58.98)
-> 6 notebook notebooks/05_ablation/lrkf-ablation-{zscsd-seed1234,stance-seed42}-no{LKL,CRL,LRL}.ipynb

Bỏ luồng như thế nào (thay đổi DUY NHẤT so với bản đầy đủ):
  - config thêm drop_stream in {'lkl', 'crl', 'lrl'}.
  - forward: luồng bị bỏ KHÔNG được tính (không có gradient tới module đó); vector của luồng đó trong vector ghép
    [s_LKL ; s_CRL ; s_LRL] (3x768) bị NHÂN 0 trước bộ phân loại -> mô hình thực chất chỉ dùng 2 luồng còn lại.
    (Multi-hop fusion cập nhật từng luồng độc lập với nhau, nên bỏ 1 luồng không làm đổi cách tính 2 luồng kia.)
  - VẪN khởi tạo đủ mọi module và giữ bộ phân loại 3x768 -> khởi tạo của các module còn lại, thứ tự xáo dữ liệu
    và mặt nạ dropout dùng đúng chuỗi số ngẫu nhiên như bản đầy đủ: khác biệt chỉ đến từ việc bỏ luồng
    (còn nhiễu không tất định của GPU thì vẫn có, như mọi lần chạy).
  - Giữ nguyên mọi siêu tham số, dữ liệu, early stopping patience 3, chọn checkpoint theo dev.
  - Bỏ cell SCD (báo cáo môn chỉ dùng LRKF), thay bằng cell lưu xác suất dev/test
    -> abl_dump_{zh,en}_no{LKL,CRL,LRL}_seed{S}_p3.json (tải về results/ablation_dump/).
Tổng hợp: node tools/lrkf_ablation.js  (so với dump LRKF đầy đủ của bảng chính, Δ + bootstrap theo target).

Chạy: py -X utf8 tools/nbgen/make_lrkf_ablation.py
"""
import json
import os
import random

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.path.join(ROOT, 'notebooks', '05_ablation')
STREAMS = [('lkl', 'LKL', 'CNN 1D theo chuỗi lượt — ngữ cảnh cục bộ'),
           ('crl', 'CRL', 'GCN trên đồ thị trả lời — quan hệ ngữ cảnh'),
           ('lrl', 'LRL', 'R-GCN theo 4 loại quan hệ logic gán bằng luật từ nối')]
FULL = {'zh': 45.61, 'en': 58.98}   # LRKF đầy đủ, bảng chính 9.1


def to_src(t):
    L = t.rstrip('\n').split('\n')
    return [l + '\n' for l in L[:-1]] + [L[-1]]


def src(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


def sub1(text, a, b):
    n = text.count(a)
    if n != 1:
        raise ValueError(f'"{a[:70]}" khớp {n} lần (cần đúng 1)')
    return text.replace(a, b)


def code_cell(t):
    return dict(cell_type='code', execution_count=None, id='%08x' % random.getrandbits(32), metadata={}, outputs=[],
                source=to_src(t))


def md_cell(t):
    return dict(cell_type='markdown', id='%08x' % random.getrandbits(32), metadata={}, source=to_src(t))


# ---- Sửa mô hình: chung cho 2 dataset (2 notebook có cùng thân forward) ----
INIT_ANCHOR = 'self.criterion = nn.CrossEntropyLoss()'
INIT_ADD = '''
        # [ABLATION] bỏ 1 luồng: luồng đó không được tính và phần của nó trong vector ghép 3x768 bị nhân 0.
        # Vẫn khởi tạo đủ module + bộ phân loại 3x768 để chuỗi số ngẫu nhiên giống hệt bản LRKF đầy đủ.
        assert config.drop_stream in ('lkl', 'crl', 'lrl'), config.drop_stream
        _k = {'lkl': 0, 'crl': 1, 'lrl': 2}[config.drop_stream]
        _keep = torch.ones(3 * dim)
        _keep[_k * dim:(_k + 1) * dim] = 0.0
        self.register_buffer('keep_mask', _keep)'''


def patch_model(t):
    # thêm mặt nạ ngay sau dòng criterion (giữ phần chú thích cuối dòng nếu có)
    i = t.index(INIT_ANCHOR)
    if t.count(INIT_ANCHOR) != 1:
        raise ValueError('criterion khớp nhiều lần')
    j = t.index('\n', i)
    t = t[:j] + INIT_ADD + t[j:]
    t = sub1(t, 'Hl = self.lkl(H)', "Hl = H if self.config.drop_stream == 'lkl' else self.lkl(H)")
    t = sub1(t, 'Hs = self.crl(H, adj)', "Hs = H if self.config.drop_stream == 'crl' else self.crl(H, adj)")
    t = sub1(t, 'Hr = self.lrl(H, rel_adjs)', "Hr = H if self.config.drop_stream == 'lrl' else self.lrl(H, rel_adjs)")
    t = sub1(t, 'fused = self.fusion(Hl, Hs, Hr, anchor_idx=n - 1)',
             'fused = self.fusion(Hl, Hs, Hr, anchor_idx=n - 1) * self.keep_mask')
    return t


HF_LOGIN = r'''
# --- Hugging Face: vinai/bertweet-base nay là GATED repo (lỗi 401 nếu không đăng nhập) ---
# Cần: (1) vào https://huggingface.co/vinai/bertweet-base bấm đồng ý điều khoản để được cấp quyền;
#      (2) tạo token "Read" ở https://huggingface.co/settings/tokens ;
#      (3) Kaggle: Add-ons -> Secrets -> thêm secret tên HF_TOKEN, bật cho notebook này.
# Token chỉ đọc từ Kaggle Secrets / biến môi trường, KHÔNG ghi vào notebook.
try:
    from kaggle_secrets import UserSecretsClient
    _hf_tok = UserSecretsClient().get_secret('HF_TOKEN')
except Exception:
    _hf_tok = os.environ.get('HF_TOKEN')
if _hf_tok:
    os.environ['HF_TOKEN'] = _hf_tok
    print('--> [HF] Dùng token từ secret HF_TOKEN.')
else:
    print('--> ⚠️ [HF] Không có secret HF_TOKEN: tải vinai/bertweet-base (gated) sẽ lỗi 401.')
del _hf_tok
'''

DUMP_CELL = r'''# ==============================================================================
# [ABLATION] Lưu xác suất dev/test của checkpoint tốt nhất (chọn trên dev) — thay cho cell SCD.
# Dùng adapter ở cell trên (scd_raw / scd_probs: chỉ đọc dữ liệu + chạy mô hình, không có SCD).
# ==============================================================================
from sklearn.metrics import f1_score as _f1, accuracy_score as _acc

ABL_P, ABL_RAW = {}, {}
for _m in ('dev', 'test'):
    ABL_RAW[_m], ABL_P[_m] = scd_raw(_m), scd_probs(_m)
    assert len(ABL_RAW[_m]) == len(ABL_P[_m]), _m

for _m in ('dev', 'test'):
    _y = np.array([x['label'] for x in ABL_RAW[_m]]); _p = ABL_P[_m].argmax(1)
    _pc = _f1(_y, _p, labels=[0, 1, 2], average=None, zero_division=0) * 100
    print(f"[{SCD_BASE}] {_m}: F1 từng nhãn {np.round(_pc, 2).tolist()} | Macro-F1 {_pc.mean():.2f} | Acc {100 * _acc(_y, _p):.2f}")
print(f"(LRKF đầy đủ, bảng chính, test Macro-F1: {ABL_FULL:.2f})")
_y = [x['label'] for x in ABL_RAW['test']]
scd_report(_y, ABL_P['test'].argmax(1).tolist(), [x['ttype'] for x in ABL_RAW['test']], f'{SCD_BASE} — BEST TEST')


def _abl_records(raw, P):
    out = []
    for i, x in enumerate(raw):
        r = dict(target=str(x['target']), label=int(x['label']), ttype=x['ttype'], P=[round(float(v), 6) for v in P[i]])
        if 'id' in x:
            r['id'] = x['id']
        out.append(r)
    return out


_seed = getattr(config, 'seed', 'na')
_pat = getattr(config, 'early_stop_patience', 'na')
ABL_DUMP = f"abl_dump_{SCD_LANG}_no{config.drop_stream.upper()}_seed{_seed}_p{_pat}.json"
with open(ABL_DUMP, 'w', encoding='utf-8') as _f:
    json.dump(dict(lang=SCD_LANG, base=SCD_BASE, drop=config.drop_stream, seed=_seed, patience=_pat,
                   dev=_abl_records(ABL_RAW['dev'], ABL_P['dev']),
                   test=_abl_records(ABL_RAW['test'], ABL_P['test'])), _f, ensure_ascii=False)
print(f'[ABLATION] Đã lưu {os.path.abspath(ABL_DUMP)} ({os.path.getsize(ABL_DUMP) / 1e6:.1f} MB) -> TẢI FILE NÀY VỀ (tab Output).')
'''


def markdown(lang, seed, code, name, desc, src_nb):
    ds = 'ZS-CSD' if lang == 'zh' else 'Stanceosaurus'
    HFNOTE = '' if lang == 'zh' else ('\n\n**Stanceosaurus: `vinai/bertweet-base` là gated repo** — trước khi chạy: đồng ý điều khoản ở trang mô hình trên '
              'Hugging Face, tạo token Read, thêm vào Kaggle Secrets với tên `HF_TOKEN` (Add-ons → Secrets, bật cho notebook).')
    return f'''# Ablation LRKF — bỏ luồng {name} — {ds} (seed {seed})

**Bỏ luồng {name}** ({desc}). LRKF còn 2 luồng kia; mọi thứ khác giữ **y hệt** notebook của bảng chính
`{src_nb}` (LRKF đầy đủ: test Macro-F1 **{FULL[lang]:.2f}**).

Cách bỏ (code: `tools/nbgen/make_lrkf_ablation.py`, không sửa tay notebook này):
- `drop_stream = '{code}'`: luồng {name} không được tính; phần của nó trong vector ghép 3×768 bị nhân 0 trước bộ phân loại.
- Vẫn khởi tạo đủ module và bộ phân loại 3×768 nên chuỗi số ngẫu nhiên (khởi tạo, xáo dữ liệu, dropout) giống hệt
  bản đầy đủ: khác biệt chỉ đến từ việc bỏ luồng (ngoài nhiễu không tất định của GPU).
- Cùng seed {seed}, cùng siêu tham số, early stopping patience 3, chọn checkpoint theo dev.
- Không chạy SCD. Cell cuối lưu `abl_dump_{lang}_no{name}_seed{seed}_p3.json` → tải về `results/ablation_dump/`,
  rồi chạy `node tools/lrkf_ablation.js`.

Kaggle: GPU, Internet ON (tải backbone). Thử nhanh: bật chế độ debug ở cell cấu hình.{HFNOTE}'''


def build(src_rel, lang, seed, out_stub):
    nb = json.load(open(os.path.join(ROOT, src_rel), encoding='utf-8'))
    cells = nb['cells']
    texts = [src(c) for c in cells]
    i_model = next(i for i, t in enumerate(texts) if 'class MultiHopAttentionFusion' in t)
    i_adapter = next(i for i, t in enumerate(texts) if '[SCD] ADAPTER' in t)
    i_scd = next(i for i, t in enumerate(texts) if 'SCD — SOCIAL-CONSISTENCY DECODING' in t)
    assert i_scd == len(cells) - 1 and i_adapter == i_scd - 1, 'bố cục notebook nguồn đã đổi'
    i_cfg = 2
    for code, name, desc in STREAMS:
        random.seed(f'{out_stub}-{code}')
        new = [md_cell(markdown(lang, seed, code, name, desc, src_rel))]
        for i in range(1, i_scd):
            t = texts[i]
            if i == i_cfg:
                t = t.rstrip("\n") + "\n"
                if lang == 'zh':
                    t = sub1(t, f'    "seed": {seed},', f'    "seed": {seed},\n    "drop_stream": "{code}",   # [ABLATION] luồng bị bỏ')
                    t = sub1(t, '"model_type": "LRKFv1_SCD"', f'"model_type": "LRKF_no{name}"')
                    t += f"SCD_BASE = 'LRKF no{name}'   # tên trong bảng / file dump\n"
                else:
                    t = sub1(t, "    'seed': SEED,", f"    'seed': SEED,\n    'drop_stream': '{code}',   # [ABLATION] luồng bị bỏ")
                    t = sub1(t, "'./best_lrkf_unified_stanceosaurus.pt'", f"'./best_lrkf_unified_no{name}_stanceosaurus.pt'")
                    t = sub1(t, "SCD_BASE = 'LRKF unified'", f"SCD_BASE = 'LRKF no{name}'")
                t += f"ABL_FULL = {FULL[lang]}   # LRKF đầy đủ (bảng chính) để đối chiếu\n"
                t += f"print(f'--> [ABLATION] BỎ LUỒNG {name}: drop_stream={{config.drop_stream}}')\n"
                assert f'"seed": {seed}' in t or f'SEED = {seed}' in t, 'seed nguồn không đúng'
            if i == 1 and lang == 'en':
                t = t.rstrip('\n') + '\n' + HF_LOGIN
            if i == i_model:
                t = patch_model(t)
            if lang == 'en' and "model_name = f'LRKF thống nhất (seed {config.seed})'" in t:
                t = sub1(t, "model_name = f'LRKF thống nhất (seed {config.seed})'",
                         f"model_name = f'LRKF thống nhất bỏ {name} (seed {{config.seed}})'")
                t = t.replace('stanceosaurus_lrkf_unified_seed', f'stanceosaurus_lrkf_no{name}_seed')
            c = code_cell(t) if cells[i]['cell_type'] == 'code' else md_cell(t)
            new.append(c)
        new.append(code_cell(DUMP_CELL))
        out = dict(nb, cells=new)
        os.makedirs(OUT, exist_ok=True)
        fn = os.path.join(OUT, f'{out_stub}-no{name}.ipynb')
        with open(fn, 'w', encoding='utf-8') as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
            f.write('\n')
        print('->', os.path.relpath(fn, ROOT))


build('notebooks/04_scd/scd-zscsd-seed1234.ipynb', 'zh', 1234, 'lrkf-ablation-zscsd-seed1234')
build('notebooks/04_scd/scd-stance-unified-seed42.ipynb', 'en', 42, 'lrkf-ablation-stance-seed42')
