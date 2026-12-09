# ==============================================================================
# SCD — SOCIAL-CONSISTENCY DECODING (dùng CHUNG, y hệt nhau cho ZS-CSD và Stanceosaurus)
# Chạy lúc dự đoán trên checkpoint LRKF v1 tốt nhất (không train lại). Chi phí 0 đồng, không LLM.
# Cell adapter của từng dataset (chạy trước) chỉ cung cấp dữ liệu theo một định dạng chung:
#   SCD_LANG               : 'zh' | 'en'  (chỉ để viết câu giả thuyết NLI bằng đúng ngôn ngữ)
#   scd_raw(mode)          : list dict {target, text, user, parent_user (None nếu bài gốc), prefix_key, key, label, ttype}
#   scd_probs(mode)        : xác suất 3 lớp của LRKF v1 (N×3), CÙNG thứ tự với scd_raw(mode)
#   scd_report(y, p, types, title) : in bảng kết quả theo chuẩn của dataset
#   Nhãn: 0 = Favor/Supporting, 1 = Against/Refuting, 2 = Neutral/Other.
#
# Ý tưởng: lập trường của một bài không chỉ nằm trong câu chữ của nó mà còn trong NGƯỜI viết và VỊ TRÍ XÃ HỘI của người đó
# trong hội thoại. SCD gộp 3 nguồn bằng chứng về CHIỀU lập trường (Favor vs Against):
#   (1) bài v       : d_v = p_F − p_A (LRKF v1)  +  μ·e_v  (NLI zero-shot, độc lập với target đã thấy khi train)
#   (2) người viết u: h_u = Σ_{v của u trong cùng target} d_v           (nhất quán của người dùng)
#   (3) mạng trả lời: m_u = tanh(h_u + γ·Σ_b J·n_ub·m_b)                 (trường trung bình Ising trên đồ thị người dùng)
#       J = atanh(ρ_reply), ρ_reply = tương quan chiều giữa 2 người trả lời nhau, ĐO TRÊN TRAIN (không giả định trước):
#       hội thoại đối đầu (trả lời = phản bác) cho J < 0, hội thoại đồng thuận cho J > 0, không quan hệ cho J ≈ 0.
#   Chiều cuối: sign(d_v + κ·m_u).  Neutral/Other giữ nguyên theo LRKF v1.
#   Mọi siêu tham số (μ, kiểu NLI, γ, κ) chọn trên DEV; có lựa chọn "base" = LRKF v1. Nhãn test chỉ để đo.
# Tiền lệ cần trích dẫn: collective stance classification (Murakami & Raymond 2010; Walker et al. 2012;
#   Sridhar et al. 2015). Khác: zero-shot hội thoại, PLM + NLI zero-shot làm bằng chứng nút, coupling học từ dữ liệu.
# ==============================================================================
!pip install -q sentencepiece
import collections
import itertools

SCD_BASE = globals().get('SCD_BASE', 'LRKF v1')   # tên mô hình nền (giai đoạn 1) in trong bảng; adapter có thể đặt trước

SCD_LN = ['Favor', 'Against', 'Neutral']
SCD_GAMMAS = [0.0, 0.5, 1.0, 2.0]
SCD_KAPPAS = [0.5, 1.0, 2.0, 100.0]
SCD_MUS = [0.5, 1.0, 2.0]
SCD_NLI_MODES = ['stance', 'claim', 'mean']


# ---------------- (0) Thống kê xã hội trên TRAIN ----------------
def scd_social_stats(train):
    lab = {x['key']: x['label'] for x in train}
    same = same_n = rep = rep_n = 0
    for x in train:
        if x['parent_user'] is None or x['label'] == 2:
            continue
        pl = lab.get(x['prefix_key'])
        if pl is None or pl == 2:
            continue
        if x['parent_user'] == x['user']:
            same += int(pl == x['label']); same_n += 1
        else:
            rep += int(pl == x['label']); rep_n += 1
    U = collections.defaultdict(list)
    for x in train:
        if x['label'] < 2:
            U[(x['target'], x['user'])].append(x['label'])
    cons = sum(max(L.count(0), L.count(1)) for L in U.values() if len(L) > 1)
    cons_n = sum(len(L) for L in U.values() if len(L) > 1)
    p_rep = (rep + 1) / (rep_n + 2)
    rho = 2 * p_rep - 1
    J = float(np.arctanh(np.clip(rho, -0.95, 0.95)))
    print('\n' + '=' * 104)
    print('[SCD] THỐNG KÊ XÃ HỘI ĐO TRÊN TRAIN (chỉ các cặp đều có lập trường F/A)')
    print(f'  Người dùng giữ cùng chiều trong 1 target : {100 * cons / max(cons_n, 1):.1f}% ({cons_n} bài của user có ≥2 bài)')
    print(f'  Trả lời người khác -> CÙNG chiều          : {100 * p_rep:.1f}% ({rep_n} cặp) -> ρ_reply = {rho:+.3f}, J = {J:+.3f}')
    print(f'  Trả lời chính mình -> cùng chiều          : {100 * same / max(same_n, 1):.1f}% ({same_n} cặp)')
    return J


# ---------------- (1) Bằng chứng NLI zero-shot ----------------
from transformers import AutoTokenizer as _NliTok, AutoModelForSequenceClassification as _NliModel
NLI_NAME = 'MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7'


def _hyp(t, kind):
    t = str(t).strip()
    if SCD_LANG == 'zh':
        return {'pos': f'我支持{t}。', 'neg': f'我反对{t}。', 'claim': t if t.endswith('。') else t + '。'}[kind]
    tl = t[0].lower() + t[1:] if len(t) > 1 and not t[1].isupper() else t
    return {'pos': f'I agree that {tl}', 'neg': f'I disagree that {tl}', 'claim': t}[kind]


@torch.no_grad()
def scd_nli(raws, bs=32):
    """e[mode] = {'stance': (s(pos) − s(neg))/2, 'claim': s(claim)} với s(h) = P(kéo theo) − P(mâu thuẫn), tiền đề = bài v."""
    try:
        tok = _NliTok.from_pretrained(NLI_NAME)
        mdl = _NliModel.from_pretrained(NLI_NAME).to(config.device).eval()
    except Exception as ex:
        print(f'[SCD] Không tải được NLI ({type(ex).__name__}: {ex}) -> chạy SCD không có NLI (μ = 0)')
        return None
    lab = {str(v).lower(): int(k) for k, v in mdl.config.id2label.items()}
    ent = next(i for k, i in lab.items() if k.startswith('entail'))
    con = next(i for k, i in lab.items() if k.startswith('contra'))
    pairs = sorted({(x['target'], x['text']) for raw in raws.values() for x in raw})
    cache = {}
    for b in tqdm(range(0, len(pairs), bs), desc='NLI'):
        chunk = pairs[b:b + bs]
        sc = {}
        for kind in ('pos', 'neg', 'claim'):
            enc = tok([s for _, s in chunk], [_hyp(t, kind) for t, _ in chunk], truncation='only_first',
                      max_length=256, padding=True, return_tensors='pt').to(config.device)
            with torch.autocast('cuda', enabled=torch.cuda.is_available()):
                pr = mdl(**enc).logits.float().softmax(-1)
            sc[kind] = (pr[:, ent] - pr[:, con]).cpu().numpy()
        for j, pair in enumerate(chunk):
            cache[pair] = (float(sc['pos'][j] - sc['neg'][j]) / 2, float(sc['claim'][j]))
    del mdl
    torch.cuda.empty_cache()
    out = {}
    for mode, raw in raws.items():
        st = np.array([cache[(x['target'], x['text'])][0] for x in raw])
        cl = np.array([cache[(x['target'], x['text'])][1] for x in raw])
        out[mode] = {'stance': st, 'claim': cl, 'mean': (st + cl) / 2}
    return out


# ---------------- (2)+(3) Giải mã ----------------
def scd_build(mode, J, nli):
    raw = scd_raw(mode)
    P = scd_probs(mode)
    assert len(P) == len(raw), f'{mode}: {len(P)} xác suất vs {len(raw)} mẫu'
    groups = collections.defaultdict(list)
    for i, x in enumerate(raw):
        groups[x['target']].append(i)
    G = {}
    for t, idx in groups.items():
        users = sorted({raw[i]['user'] for i in idx} | {raw[i]['parent_user'] for i in idx if raw[i]['parent_user'] is not None},
                       key=str)
        ix = {u: k for k, u in enumerate(users)}
        A = np.zeros((len(users), len(users)))
        for i in idx:
            u, pu = raw[i]['user'], raw[i]['parent_user']
            if pu is not None and pu != u:
                A[ix[u], ix[pu]] += J
                A[ix[pu], ix[u]] += J
        G[t] = (ix, A)
    return dict(raw=raw, P=P, groups=groups, G=G, E=None if nli is None else nli[mode],
                y=np.array([x['label'] for x in raw]), types=[x['ttype'] for x in raw])


def scd_decode(S, gamma=0.0, kappa=0.0, mu=0.0, nli='stance'):
    P = S['P']
    pred = P.argmax(1).copy()
    d = P[:, 0] - P[:, 1]
    if mu and S['E'] is not None:
        d = d + mu * S['E'][nli]
    for t, idx in S['groups'].items():
        ix, A = S['G'][t]
        h = np.zeros(len(ix))
        for i in idx:
            h[ix[S['raw'][i]['user']]] += d[i]
        m = np.tanh(h)
        if gamma:
            for _ in range(60):
                m = 0.5 * m + 0.5 * np.tanh(h + gamma * (A @ m))
        for i in idx:
            if pred[i] != 2:
                pred[i] = 0 if d[i] + kappa * m[ix[S['raw'][i]['user']]] >= 0 else 1
    return pred


def scd_f1(y, p):
    return 100 * f1_score(y, p, labels=[0, 1, 2], average='macro', zero_division=0)


def scd_fmt(kw):
    return f'base ({SCD_BASE})' if not kw else ' '.join(f'{k}={v}' for k, v in kw.items())


# ---------------- Chạy ----------------
SCD_J = scd_social_stats(scd_raw('train'))
SCD_NLI = scd_nli({'dev': scd_raw('dev'), 'test': scd_raw('test')})
SCD_DEV, SCD_TEST = scd_build('dev', SCD_J, SCD_NLI), scd_build('test', SCD_J, SCD_NLI)

mus = [0.0] + (SCD_MUS if SCD_NLI is not None else [])
grid = [{}]
for mu in mus:
    for nm in (SCD_NLI_MODES if mu else ['stance']):
        e = {} if not mu else {'mu': mu, 'nli': nm}
        if mu:
            grid.append({'kappa': 0.0, **e})                      # chỉ NLI ở mức bài, không gộp theo người
        for g, k in itertools.product(SCD_GAMMAS, SCD_KAPPAS):
            grid.append({'gamma': g, 'kappa': k, **e})
rows = [(kw, scd_f1(SCD_DEV['y'], scd_decode(SCD_DEV, **kw)), scd_f1(SCD_TEST['y'], scd_decode(SCD_TEST, **kw))) for kw in grid]

ABL = [(f'{SCD_BASE} (nền)', lambda kw: not kw),
       ('+ NLI ở mức bài (κ = 0)', lambda kw: kw.get('kappa', 1) == 0),
       ('+ nhất quán người dùng (γ = 0, μ = 0)', lambda kw: kw and kw.get('gamma', 1) == 0 and not kw.get('mu') and kw['kappa'] > 0),
       ('+ người dùng + mạng trả lời (μ = 0)', lambda kw: kw and not kw.get('mu') and kw['kappa'] > 0),
       ('+ người dùng + NLI (γ = 0)', lambda kw: kw and kw.get('gamma', 1) == 0 and kw['kappa'] > 0),
       ('SCD đầy đủ', lambda kw: True)]
print('\n' + '=' * 104)
print(f'[SCD] {len(rows)} cấu hình. ABLATION — mỗi dòng chọn cấu hình tốt nhất TRÊN DEV trong nhóm của nó (cùng checkpoint):')
print(f"{'Biến thể':<40} | {'Dev F1':>7} | {'Test F1':>7} | cấu hình")
print('-' * 104)
for nm, ok in ABL:
    cand = [r for r in rows if ok(r[0])]
    if cand:
        b = max(cand, key=lambda r: r[1])                       # hoà -> cấu hình đứng trước (đơn giản hơn)
        print(f'{nm:<40} | {b[1]:7.2f} | {b[2]:7.2f} | {scd_fmt(b[0])}')
print('-' * 104)

best = max(rows, key=lambda r: r[1])
kw = best[0]
y = SCD_TEST['y']
final, base = scd_decode(SCD_TEST, **kw), scd_decode(SCD_TEST)
ch = final != base
helped, hurt = int(((final == y) & ch).sum()), int(((base == y) & ch).sum())
print(f'[SCD] Chọn trên dev: {scd_fmt(kw)}')
print(f'[SCD] So với {SCD_BASE} (cùng checkpoint) trên test: đổi {int(ch.sum())} mẫu -> sửa đúng {helped}, làm sai {hurt}, '
      f'sai->sai {int(ch.sum()) - helped - hurt}')

print('\n' + '=' * 104)
print(f'KẾT QUẢ SCD (báo cáo được) — {scd_fmt(kw)}')
for nm, p in ((SCD_BASE + '+SCD', final), (SCD_BASE, base)):
    g = f1_score(y, p, labels=[0, 1, 2], average=None, zero_division=0) * 100
    print(f'  {nm:<12}: ' + ' | '.join(f'{SCD_LN[c]} {g[c]:.2f}' for c in range(3))
          + f' | Macro-F1 {g.mean():.2f} | Accuracy {100 * (p == y).mean():.2f}')
print('=' * 104)
scd_report(y, final, SCD_TEST['types'], SCD_BASE + ' + SCD')

# ---------------- Chẩn đoán (nhãn test chỉ để ĐO) ----------------
print('[SCD] CHẨN ĐOÁN TRÊN TEST')
pol = np.isin(y, [0, 1])
gd = np.where(y == 0, 1, -1)
d0 = SCD_TEST['P'][:, 0] - SCD_TEST['P'][:, 1]
print(f'  Chiều F/A đúng (mọi nút có nhãn F/A, {pol.sum()} nút): {SCD_BASE} {100 * (np.sign(d0 + 1e-12)[pol] == gd[pol]).mean():.1f}%'
      + ('' if SCD_TEST['E'] is None else ''.join(
          f" | NLI-{m} {100 * (np.sign(SCD_TEST['E'][m] + 1e-12)[pol] == gd[pol]).mean():.1f}%" for m in SCD_NLI_MODES)))
pb, pm = np.isin(base, [0, 1]) & pol, np.isin(final, [0, 1]) & pol
print(f'  Trên nút có nhãn F/A và được đoán F/A: {SCD_BASE} {100 * (base[pb] == y[pb]).mean():.1f}% -> SCD {100 * (final[pm] == y[pm]).mean():.1f}%')
cnt = collections.Counter((SCD_TEST['raw'][i]['target'], SCD_TEST['raw'][i]['user']) for i in range(len(y)))
multi = np.array([cnt[(x['target'], x['user'])] > 1 for x in SCD_TEST['raw']])
s = pb & multi
print(f'  Nút có bài khác của cùng người trong target: {100 * multi[pol].mean():.1f}% nút F/A | chiều đúng {SCD_BASE} '
      f'{100 * (base[s] == y[s]).mean():.1f}% -> SCD {100 * (final[s] == y[s]).mean():.1f}%')

# ---------------- Lưu xác suất + NLI ra file để thử biến thể SCD trên máy local (CPU, không cần train lại) ----------------
def _scd_records(raw, P=None, E=None):
    pos = {x['key']: i for i, x in enumerate(raw)}
    out = []
    for i, x in enumerate(raw):
        r = dict(target=str(x['target']), user=str(x['user']),
                 parent_user=None if x['parent_user'] is None else str(x['parent_user']),
                 parent=pos.get(x['prefix_key'], -1), label=int(x['label']), ttype=x['ttype'])
        if 'id' in x:
            r['id'] = x['id']
        if P is not None:
            r['P'] = [round(float(v), 6) for v in P[i]]
        if E is not None:
            r['nli_stance'], r['nli_claim'] = round(float(E['stance'][i]), 6), round(float(E['claim'][i]), 6)
        out.append(r)
    return out


import re as _re
_seed = getattr(config, 'seed', 'na')
_pat = getattr(config, 'early_stop_patience', 'na')   # ghi vào tên file để không đè dump cũ (patience khác)
SCD_DUMP = f"scd_dump_{SCD_LANG}_{_re.sub(r'[^A-Za-z0-9]+', '', SCD_BASE)}_seed{_seed}_p{_pat}.json"
with open(SCD_DUMP, 'w', encoding='utf-8') as _f:
    json.dump(dict(lang=SCD_LANG, base=SCD_BASE, seed=_seed, patience=_pat, J=SCD_J, best=scd_fmt(kw),
                   train=_scd_records(scd_raw('train')),
                   dev=_scd_records(SCD_DEV['raw'], SCD_DEV['P'], SCD_DEV['E']),
                   test=_scd_records(SCD_TEST['raw'], SCD_TEST['P'], SCD_TEST['E'])), _f, ensure_ascii=False)
print(f'[SCD] Đã lưu {os.path.abspath(SCD_DUMP)} ({os.path.getsize(SCD_DUMP) / 1e6:.1f} MB) -> TẢI FILE NÀY VỀ (tab Output).')
