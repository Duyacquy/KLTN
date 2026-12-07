# ==============================================================================
# [NLI] BẰNG CHỨNG CHIỀU TỪ MÔ HÌNH SUY DIỄN NGÔN NGỮ (NLI) ĐA NGÔN NGỮ — zero-shot, KHÔNG fine-tune, không phải LLM.
#   e_v = [P(kéo theo | "我支持{target}。") − P(mâu thuẫn | "我支持…") − P(kéo theo | "我反对{target}。") + P(mâu thuẫn | "我反对…")] / 2
#   Lý do: chiều Favor/Against của mô hình chính ≈ tung đồng xu trên target mới. NLI học quan hệ kéo theo / mâu thuẫn
#   từ dữ liệu NLI lớn, không phụ thuộc target -> một nguồn bằng chứng chiều ĐỘC LẬP với LRKF, gộp vào hướng của cây ở cell COD.
#   Nếu không tải được mô hình NLI, cell COD vẫn chạy (không có μ).
# ==============================================================================
!pip install -q sentencepiece
from transformers import AutoTokenizer as _NliTok, AutoModelForSequenceClassification as _NliModel

NLI_CANDIDATES = ['MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7', 'joeddav/xlm-roberta-large-xnli']
HYP = ('我支持{}。', '我反对{}。')


def load_nli():
    for name in NLI_CANDIDATES:
        try:
            tok = _NliTok.from_pretrained(name)
            mdl = _NliModel.from_pretrained(name).to(config.device).eval()
            lab = {str(v).lower(): int(k) for k, v in mdl.config.id2label.items()}
            ent = next(i for k, i in lab.items() if k.startswith('entail'))
            con = next(i for k, i in lab.items() if k.startswith('contra'))
            print(f'[NLI] Dùng {name} | nhãn {mdl.config.id2label}')
            return tok, mdl, ent, con
        except Exception as ex:
            print(f'[NLI] Không tải được {name}: {type(ex).__name__}: {ex}')
    return None


@torch.no_grad()
def nli_evidence(raw, tok, mdl, ent, con, bs=32):
    pairs = sorted({(x['target'], x['sentences'][-1]) for x in raw})
    cache = {}
    for b in tqdm(range(0, len(pairs), bs), desc='NLI'):
        chunk = pairs[b:b + bs]
        sc = []
        for h in HYP:
            enc = tok([s for _, s in chunk], [h.format(t) for t, _ in chunk], truncation='only_first',
                      max_length=256, padding=True, return_tensors='pt').to(config.device)
            with torch.autocast('cuda', enabled=torch.cuda.is_available()):
                pr = mdl(**enc).logits.float().softmax(-1)
            sc.append((pr[:, ent] - pr[:, con]).cpu().numpy())
        for pair, f, a in zip(chunk, sc[0], sc[1]):
            cache[pair] = float(f - a) / 2
    return np.array([cache[(x['target'], x['sentences'][-1])] for x in raw])


_nli = load_nli()
if _nli is not None:
    NLI_EVID = {}
    for _mode in ('dev', 'test'):
        _raw = json.load(open(getattr(config, f'{_mode}_path'), 'r', encoding='utf-8'))
        _raw = _raw[:30] if config.debug else _raw
        NLI_EVID[_mode] = nli_evidence(_raw, *_nli)
        _y = np.array([x['label'] for x in _raw])
        _pol = np.isin(_y, [0, 1])
        _e = NLI_EVID[_mode]
        _ok = (np.sign(_e + 1e-12) == np.where(_y == 0, 1, -1))
        print(f'[NLI] {_mode}: chiều F/A đúng {100 * _ok[_pol].mean():.1f}% trên {_pol.sum()} nút có nhãn F/A (zero-shot, chỉ để đo)')
        for lo, hi in ((0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.01)):
            sel = _pol & (np.abs(_e) >= lo) & (np.abs(_e) < hi)
            if sel.sum():
                print(f'        |e| ∈ [{lo}, {min(hi, 1)}): {sel.sum():>5} nút | chiều đúng {100 * _ok[sel].mean():.1f}%')
    del _nli
    torch.cuda.empty_cache()