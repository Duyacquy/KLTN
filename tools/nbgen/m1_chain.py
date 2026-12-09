# ==============================================================================
# M1 v2 — BƯỚC 1: "CÓ LẬP TRƯỜNG" VỚI TRÍ NHỚ ĐỌC CẢ CHUỖI (nhắm R2: kế thừa qua hội thoại + trôi chủ đề)
# Thiết kế + lý do: docs/M1V2_DE_XUAT.txt, docs/M1V2_BUOC1.txt. Phân tích dẫn tới: docs/M1_PHAN_TICH.txt mục 10.
# Nhãn: y = 1 nếu Favor/Against, 0 nếu Neutral. Train -> học; dev -> chọn epoch/biến thể/ngưỡng; test -> CHỈ để chấm.
# 3 biến thể, mỗi biến thể khác M1 cũ ĐÚNG 1 điểm (cùng chạy lại trong notebook này để so công bằng):
#   'tgt+par' : M1 cũ.  A = [chủ đề | trả lời: cha], B = [bài cuối]                     (mốc, chạy lại)
#   'ctx-all' : + chữ của các lượt CŨ HƠN cha ghép vào cuối A (mới -> cũ, bị cắt từ cũ nhất)   (thêm THÔNG TIN)
#   'chain'   : + GRU một chiều chạy qua CẢ CHUỖI; mỗi lượt mã hoá y hệt 'tgt+par'           (thêm TRÍ NHỚ)
#   -> 'ctx-all' vs 'chain' tách: lợi ích đến từ "thấy nhiều chữ hơn" hay từ "trí nhớ theo lượt".
# Mô hình 'chain' nhân quả (lượt i chỉ thấy lượt ≤ i) -> dự đoán ở lượt k của 1 chuỗi dài = dự đoán khi chạy riêng
#   mẫu kết thúc ở lượt k. Vì thế train trên các CHUỖI LÁ (mỗi lượt có nhãn được chấm loss đúng 1 lần) chính là train
#   trên mọi mẫu như M1 cũ, chỉ rẻ hơn (mã hoá chung tiền tố).
# ==============================================================================
import os, glob, json, random, time, collections
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import transformers
transformers.logging.set_verbosity_error()
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, roc_auc_score

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SMOKE = globals().get('SMOKE', False)
CFG = {
    # chars: số KÝ TỰ tối đa từng phần trước khi tokenize. old = mỗi lượt cũ hơn cha, old_total = tổng các lượt cũ.
    # tpb = số LƯỢT tối đa mỗi batch của 'chain' (≈ batch 16 mẫu của M1 cũ về số bước tối ưu mỗi epoch).
    'zscsd': dict(model='hfl/chinese-roberta-wwm-ext', files=('train_data.json', 'dev_data.json', 'test_data.json'),
                  max_len=256, chars=dict(tgt=40, par=120, old=50, old_total=100, child=150), bs=16, tpb=32, tpb_eval=96,
                  lr=2e-5, lr_new=1e-4, gru=384, epochs=4, seeds=[1234, 1235, 1236], lang='zh'),
    # Stance: epochs 5 -> 8 cho CẢ 3 biến thể (M1 cũ chọn epoch cuối 8/9 lần = chưa train đủ); max_len 128 là giới hạn BERTweet.
    'stance': dict(model='vinai/bertweet-base', files=('train_conversations.json', 'dev_conversations.json', 'test_conversations.json'),
                   max_len=128, chars=dict(tgt=160, par=200, old=100, old_total=200, child=280), bs=16, tpb=48, tpb_eval=128,
                   lr=2e-5, lr_new=1e-4, gru=384, epochs=8, seeds=[42, 43, 44], lang='en'),
}[DATASET]
DEFAULT_VARIANTS = ['tgt+par', 'ctx-all', 'chain']
VARIANTS = globals().get('VARIANTS', DEFAULT_VARIANTS)
if 'SEEDS' in globals():
    CFG['seeds'] = SEEDS
if SMOKE:
    CFG.update(epochs=1, seeds=CFG['seeds'][:1], bs=4, tpb=8, tpb_eval=16)
ZH = CFG['lang'] == 'zh'


def find(name):
    hits = glob.glob(f'/kaggle/input/**/{name}', recursive=True) + glob.glob(f'./**/{name}', recursive=True) + \
        glob.glob(f'D:/KLTN/**/{name}', recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


# ---------------- (1) Dữ liệu ----------------
def load_split(fname):
    data = json.load(open(find(fname), encoding='utf-8'))
    return [dict(idx=i, target=str(x['target']), sents=[str(s) for s in x['sentences']], y=int(int(x['label']) != 2))
            for i, x in enumerate(data)]


SPLITS = {name: load_split(f) for name, f in zip(['train', 'dev', 'test'], CFG['files'])}


def resolve_conflicts(ex):
    """CHỈ train: cùng chủ đề + cùng chuỗi chữ nhưng nhãn có/không LT khác nhau (Stance có 2 nhóm, 7 mẫu — có lẽ do
    dựng lại hội thoại gộp các tweet khác nhau thành cùng chữ). Một lượt của 'chain' chỉ mang được 1 nhãn -> áp quy tắc
    CHUNG cho mọi biến thể: lấy nhãn đa số, hoà thì bỏ cả nhóm. ZS không có trường hợp này."""
    g = collections.defaultdict(list)
    for e in ex:
        g[(e['target'], tuple(e['sents']))].append(e)
    out, n_fix, n_drop = [], 0, 0
    for es in g.values():
        ys = [e['y'] for e in es]
        if len(set(ys)) == 1:
            out += es; continue
        c1 = sum(ys)
        if 2 * c1 == len(ys):
            n_drop += len(es); continue
        maj = int(2 * c1 > len(ys)); n_fix += len(es)
        out += [dict(e, y=maj) for e in es]
    if n_fix or n_drop:
        print(f'[M1v2] train: nhãn xung đột cùng chủ đề + cùng chuỗi: {n_fix} mẫu lấy nhãn đa số, {n_drop} mẫu bị bỏ (hoà)')
    return sorted(out, key=lambda e: e['idx'])


SPLITS['train'] = resolve_conflicts(SPLITS['train'])
if SMOKE:
    SPLITS = {k: v[:120] for k, v in SPLITS.items()}
for name, ex in SPLITS.items():
    d = [len(e['sents']) - 1 for e in ex]
    print(f'[M1v2] {name:5s}: {len(ex)} mẫu | có lập trường {100 * np.mean([e["y"] for e in ex]):.1f}% | '
          f'độ sâu 0/1/2/≥3: {d.count(0)}/{d.count(1)}/{d.count(2)}/{sum(v >= 3 for v in d)}')


def text_a(target, prev):
    """Đoạn A của M1 cũ 'tgt+par': chủ đề + bài cha (prev = các lượt TRƯỚC, cũ -> mới; cha = prev[-1])."""
    c = CFG['chars']
    a = f'话题：{target[:c["tgt"]]}' if ZH else f'Topic: {target[:c["tgt"]]}'
    if prev:
        a += f'｜回复：{prev[-1][:c["par"]]}' if ZH else f' | Replying to: {prev[-1][:c["par"]]}'
    else:
        a += '｜原帖' if ZH else ' | Original post'
    return a


def text_a_all(target, prev):
    """'ctx-all' = A của 'tgt+par' + các lượt cũ hơn cha, xếp MỚI -> CŨ ở CUỐI A: nếu quá max_len thì
    tokenizer cắt từ phải sang = bỏ lượt cũ nhất trước, cha luôn còn nguyên như 'tgt+par'."""
    c, a = CFG['chars'], text_a(target, prev)
    budget, parts = c['old_total'], []
    for t in reversed(prev[:-1]):
        if budget <= 0:
            break
        s = t[:min(c['old'], budget)]
        parts.append(s)
        budget -= len(s)
    if parts:
        a += ('｜更早：' if ZH else ' | Earlier: ') + ' ‖ '.join(parts)
    return a


def dedup_samples(ex):
    """Train cho 'tgt+par'/'ctx-all': bỏ trùng theo (cả chuỗi câu, y) — khoá KHÔNG chứa chủ đề. ZS: 2 bản soi gương
    cùng chuỗi + cùng y -> giữ 1 bản chọn NGẪU NHIÊN (rng cố định 0) để chủ đề dạng phủ định vẫn có mặt."""
    groups = collections.OrderedDict()
    for e in ex:
        groups.setdefault((tuple(e['sents']), e['y']), []).append(e)
    rng = random.Random(0)
    return [g[rng.randrange(len(g))] for g in groups.values()]


def build_chains(ex, train):
    """Gom mẫu thành CHUỖI LÁ (chuỗi không là tiền tố của mẫu khác cùng chủ đề). Mỗi chuỗi:
         sents  : các lượt (cũ -> mới)
         y[j]   : nhãn có/không LT của lượt j nếu tiền tố sents[:j+1] là 1 mẫu, ngược lại -1 (Stance: lượt trung gian
                  không phải mẫu, vd bài báo gốc)
         idx[j] : chỉ số các mẫu (trong split) kết thúc đúng ở lượt j -> để trả dự đoán về đúng mẫu
         m[j]   : 1 nếu lượt j được tính loss (chỉ train)."""
    by_t = collections.OrderedDict()
    for e in ex:
        by_t.setdefault(e['target'], collections.OrderedDict()).setdefault(tuple(e['sents']), []).append(e)
    chains = []
    for t, m in by_t.items():
        pre = set(k[:j] for k in m for j in range(1, len(k)))
        for k in m:
            if k in pre:
                continue                                              # không phải lá
            ys, ids = [], []
            for j in range(1, len(k) + 1):
                ss = m.get(k[:j], [])
                ys.append(ss[0]['y'] if ss else -1)
                ids.append([s['idx'] for s in ss])
            chains.append(dict(target=t, sents=list(k), y=ys, idx=ids, m=[0] * len(k)))
    if not train:
        return chains
    # (a) soi gương: cùng chuỗi câu + cùng dãy nhãn ở 2 chủ đề -> giữ 1 bản ngẫu nhiên
    groups = collections.OrderedDict()
    for c in chains:
        groups.setdefault((tuple(c['sents']), tuple(c['y'])), []).append(c)
    rng = random.Random(0)
    chains = [g[rng.randrange(len(g))] for g in groups.values()]
    # (b) mỗi lượt có nhãn chỉ tính loss ĐÚNG 1 LẦN dù nằm trong nhiều lá; thứ tự xáo (rng 0) để bản được tính loss
    #     không thiên về chủ đề dạng thuận (file đặt dạng thuận trước). Khoá (tiền tố, y) giống dedup_samples.
    rng.shuffle(chains)
    seen = set()
    for c in chains:
        for j in range(len(c['sents'])):
            k = (tuple(c['sents'][:j + 1]), c['y'][j])
            if c['y'][j] >= 0 and k not in seen:
                seen.add(k)
                c['m'][j] = 1
    return [c for c in chains if sum(c['m'])]


def chain_batches(chains, max_turns, rng=None):
    order = list(range(len(chains)))
    if rng is not None:
        rng.shuffle(order)
    out, cur, n = [], [], 0
    for i in order:
        L = len(chains[i]['sents'])
        if cur and n + L > max_turns:
            out.append(cur); cur, n = [], 0
        cur.append(i); n += L
    if cur:
        out.append(cur)
    return out


TRAIN_S = dedup_samples(SPLITS['train'])
CHAINS = {'train': build_chains(SPLITS['train'], True), 'dev': build_chains(SPLITS['dev'], False),
          'test': build_chains(SPLITS['test'], False)}
for sp in ('dev', 'test'):                                           # mọi mẫu dev/test phải có mặt trong 1 chuỗi
    got = set(i for c in CHAINS[sp] for ids in c['idx'] for i in ids)
    assert got == set(range(len(SPLITS[sp]))), f'{sp}: {len(SPLITS[sp]) - len(got)} mẫu không nằm trong chuỗi nào'
_ct = CHAINS['train']
print(f'[M1v2] train sau bỏ trùng: {len(TRAIN_S)} mẫu (tgt+par/ctx-all) | {len(_ct)} chuỗi lá cho "chain", '
      f'{sum(len(c["sents"]) for c in _ct)} lượt phải mã hoá/epoch, {sum(sum(c["m"]) for c in _ct)} lượt tính loss '
      f'(phải = số mẫu), độ dài chuỗi TB {np.mean([len(c["sents"]) for c in _ct]):.2f}, max {max(len(c["sents"]) for c in _ct)}')
assert sum(sum(c['m']) for c in _ct) == len(TRAIN_S), 'số lượt tính loss của chain phải bằng số mẫu train'
if globals().get('DATA_ONLY'):
    raise SystemExit('DATA_ONLY: dừng sau phần dữ liệu')


# ---------------- (2) Đầu vào ----------------
tok = AutoTokenizer.from_pretrained(CFG['model'], use_fast=ZH)


def encode(A, B):
    return tok(A, [b[:CFG['chars']['child']] for b in B], truncation='longest_first', max_length=CFG['max_len'],
               padding=True, return_tensors='pt')


class SampleDS(Dataset):
    def __init__(self, ex, variant):
        f = text_a if variant == 'tgt+par' else text_a_all
        self.items = [(f(e['target'], e['sents'][:-1]), e['sents'][-1], e['y']) for e in ex]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate_samples(b):
    a, c, y = zip(*b)
    enc = encode(list(a), list(c))
    enc['labels'] = torch.tensor(y)
    return enc


def collate_chains(chs):
    """Trải mọi lượt của các chuỗi trong batch thành 1 lô cặp (A, B) cho BERT; ci/pi = chuỗi số mấy, lượt số mấy."""
    A, B, ci, pi, y, m = [], [], [], [], [], []
    for b, c in enumerate(chs):
        s = c['sents']
        for j in range(len(s)):
            A.append(text_a(c['target'], s[:j])); B.append(s[j])
            ci.append(b); pi.append(j); y.append(max(c['y'][j], 0)); m.append(c['m'][j])
    return (encode(A, B), torch.tensor(ci), torch.tensor(pi), torch.tensor(y), torch.tensor(m, dtype=torch.float),
            len(chs), max(len(c['sents']) for c in chs))


# ---------------- (3) Mô hình ----------------
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(CFG['model'])
        self.drop = nn.Dropout(0.1)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kw = dict(input_ids=input_ids, attention_mask=attention_mask)
        if token_type_ids is not None and self.enc.config.type_vocab_size > 1:
            kw['token_type_ids'] = token_type_ids
        return self.drop(self.enc(**kw).last_hidden_state[:, 0])           # [CLS] mỗi cặp


class SampleModel(nn.Module):                                              # 'tgt+par', 'ctx-all' (y hệt M1 cũ)
    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.head = nn.Linear(self.enc.enc.config.hidden_size, 2)

    def forward(self, **enc):
        return self.head(self.enc(**enc))


class ChainModel(nn.Module):
    """h_j = [CLS] của cặp (chủ đề | cha, lượt j)  — y hệt 'tgt+par'
       s_j = GRU một chiều (h_0..h_j)               — TRÍ NHỚ: cuộc tranh luận tới lượt j còn bám chủ đề không
       logit_j = Linear([h_j ; s_j])                — giữ h_j để mô hình luôn có thể quay về hành vi của M1 cũ."""
    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        H = self.enc.enc.config.hidden_size
        self.gru = nn.GRU(H, CFG['gru'], batch_first=True)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(H + CFG['gru'], 2)

    def forward(self, enc, ci, pi, nB, L):
        h = self.enc(**enc)                                                 # [số lượt, H]
        X = h.new_zeros(nB, L, h.size(-1))
        X[ci, pi] = h                                                       # xếp lại theo (chuỗi, lượt)
        S, _ = self.gru(X.float())                                          # đệm ở CUỐI chuỗi -> không ảnh hưởng lượt trước (nhân quả)
        return self.head(torch.cat([h.float(), self.drop(S[ci, pi].float())], -1))


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def metrics(ex, prob, th=0.5):
    y = np.array([e['y'] for e in ex]); yh = (prob >= th).astype(int)
    return dict(mf1=100 * f1_score(y, yh, average='macro', zero_division=0), f1N=100 * f1_score(y, yh, pos_label=0, zero_division=0),
                acc=100 * (y == yh).mean(), auc=100 * roc_auc_score(y, prob))


def to_dev(enc):
    return {k: v.to(DEVICE) for k, v in enc.items()}


@torch.no_grad()
def predict_samples(model, loader):
    model.eval(); out = []
    for b in loader:
        b = {k: v.to(DEVICE) for k, v in b.items() if k != 'labels'}
        with torch.autocast('cuda', enabled=DEVICE == 'cuda'):
            out.append(model(**b).float().softmax(-1)[:, 1].cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def predict_chains(model, chains, n):
    """Trả xác suất cho TỪNG MẪU của split (theo idx); một mẫu có thể nằm trong nhiều lá -> lấy lần đầu
    (nhân quả nên các lần đều như nhau)."""
    model.eval(); out = np.full(n, np.nan)
    for bi in chain_batches(chains, CFG['tpb_eval']):
        chs = [chains[i] for i in bi]
        enc, ci, pi, _, _, nB, L = collate_chains(chs)
        with torch.autocast('cuda', enabled=DEVICE == 'cuda'):
            p = model(to_dev(enc), ci.to(DEVICE), pi.to(DEVICE), nB, L).float().softmax(-1)[:, 1].cpu().numpy()
        k = 0
        for c in chs:
            for j in range(len(c['sents'])):
                for ix in c['idx'][j]:
                    if np.isnan(out[ix]):
                        out[ix] = p[k]
                k += 1
    assert not np.isnan(out).any()
    return out


# ---------------- (4) Huấn luyện ----------------
RESULTS, DUMP = collections.defaultdict(list), {}
ys = np.array([e['y'] for e in TRAIN_S])
W = torch.tensor(len(ys) / (2 * np.bincount(ys, minlength=2).clip(1)), dtype=torch.float, device=DEVICE)   # trọng số lớp
print(f'[M1v2] trọng số lớp (trung lập, có LT) = {W.tolist()}')
for variant in VARIANTS:
    if variant == 'chain':
        c0 = max(CHAINS['test'], key=lambda c: len(c['sents']))
        print(f'[M1v2] ví dụ chain (test, {len(c0["sents"])} lượt), lượt cuối: A = {text_a(c0["target"], c0["sents"][:-1])[:160]!r}')
    else:
        e0 = max(SPLITS['test'], key=lambda e: len(e['sents']))
        f = text_a if variant == 'tgt+par' else text_a_all
        print(f'[M1v2] ví dụ {variant}: A = {f(e0["target"], e0["sents"][:-1])[:260]!r}')
    for seed in CFG['seeds']:
        set_seed(seed); rng = random.Random(seed)
        if variant == 'chain':
            model = ChainModel().to(DEVICE)
            new = [p for n_, p in model.named_parameters() if not n_.startswith('enc.')]
            opt = torch.optim.AdamW([{'params': model.enc.parameters(), 'lr': CFG['lr']}, {'params': new, 'lr': CFG['lr_new']}],
                                    weight_decay=0.01)
            n_steps = len(chain_batches(CHAINS['train'], CFG['tpb'])) * CFG['epochs']
        else:
            model = SampleModel().to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=0.01)
            g = torch.Generator(); g.manual_seed(seed)
            tl = DataLoader(SampleDS(TRAIN_S, variant), batch_size=CFG['bs'], shuffle=True, collate_fn=collate_samples, generator=g)
            dl, tel = (DataLoader(SampleDS(SPLITS[s], variant), batch_size=64, shuffle=False, collate_fn=collate_samples) for s in ('dev', 'test'))
            n_steps = len(tl) * CFG['epochs']
        sch = get_linear_schedule_with_warmup(opt, int(0.1 * n_steps), n_steps)
        scaler = torch.cuda.amp.GradScaler(enabled=DEVICE == 'cuda')
        ce = nn.CrossEntropyLoss(weight=W, reduction='none')
        best, t0 = None, time.time()
        for ep in range(CFG['epochs']):
            model.train()
            if variant == 'chain':
                for bi in chain_batches(CHAINS['train'], CFG['tpb'], rng):
                    enc, ci, pi, y, m, nB, L = collate_chains([CHAINS['train'][i] for i in bi])
                    y, m = y.to(DEVICE), m.to(DEVICE)
                    with torch.autocast('cuda', enabled=DEVICE == 'cuda'):
                        logit = model(to_dev(enc), ci.to(DEVICE), pi.to(DEVICE), nB, L).float()
                    wy = W[y] * m                                          # chỉ lượt được tính loss
                    loss = (ce(logit, y) * m).sum() / wy.sum().clamp_min(1e-8)   # = CE có trọng số, trung bình như M1 cũ
                    opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
                pd_ = predict_chains(model, CHAINS['dev'], len(SPLITS['dev']))
            else:
                for b in tl:
                    y = b.pop('labels').to(DEVICE)
                    with torch.autocast('cuda', enabled=DEVICE == 'cuda'):
                        logit = model(**to_dev(b)).float()
                    loss = ce(logit, y).sum() / W[y].sum()
                    opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
                pd_ = predict_samples(model, dl)
            md = metrics(SPLITS['dev'], pd_)
            print(f'  [{variant} seed {seed}] epoch {ep + 1}: dev mF1 {md["mf1"]:.2f} F1-Neu {md["f1N"]:.2f} AUC {md["auc"]:.2f} ({time.time() - t0:.0f}s)')
            if best is None or md['mf1'] > best[0]:
                pt_ = predict_chains(model, CHAINS['test'], len(SPLITS['test'])) if variant == 'chain' else predict_samples(model, tel)
                best = (md['mf1'], ep + 1, pd_, pt_)
        _, ep, pd_, pt_ = best
        md, mt = metrics(SPLITS['dev'], pd_), metrics(SPLITS['test'], pt_)
        RESULTS[variant].append((seed, ep, md, mt))
        DUMP[f'{variant}|{seed}'] = dict(dev=[round(float(v), 5) for v in pd_], test=[round(float(v), 5) for v in pt_])
        print(f'  => [{variant} seed {seed}] best epoch {ep}/{CFG["epochs"]}: dev mF1 {md["mf1"]:.2f} | TEST mF1 {mt["mf1"]:.2f} '
              f'F1-Neu {mt["f1N"]:.2f} acc {mt["acc"]:.2f} AUC {mt["auc"]:.2f}')
        del model, opt
        torch.cuda.empty_cache()

# ---------------- (5) Bảng (ngưỡng 0.5). So sánh có ý nghĩa + trộn LRKF làm LOCAL: node tools/m1_local.js ----------------
print('\n' + '=' * 118)
print(f'M1 v2 BƯỚC 1 — CÓ LẬP TRƯỜNG vs TRUNG LẬP ({DATASET}), ngưỡng 0.5. Trung bình ± độ lệch chuẩn qua {len(CFG["seeds"])} seed.')
print(f"{'Biến thể':<24} | {'Dev mF1':>13} | {'Dev AUC':>13} | {'Test mF1':>13} | {'Test F1-Neu':>13} | {'Test AUC':>13}")
print('-' * 118)
ms = lambda v: f'{np.mean(v):6.2f} ± {np.std(v):4.2f}'
best_v = None
for variant, rs in RESULTS.items():
    d = [r[2]['mf1'] for r in rs]
    print(f'{variant:<24} | {ms(d)} | {ms([r[2]["auc"] for r in rs])} | {ms([r[3]["mf1"] for r in rs])} | '
          f'{ms([r[3]["f1N"] for r in rs])} | {ms([r[3]["auc"] for r in rs])}')
    if best_v is None or np.mean(d) > best_v[1]:
        best_v = (variant, np.mean(d))
print('-' * 118)
print(f'Biến thể chọn theo DEV (TB seed): {best_v[0]}   | best epoch từng lần chạy: ' +
      ', '.join(f'{v}:{[r[1] for r in rs]}' for v, rs in RESULTS.items()))
print('Mốc (test): M1 cũ ens AUC ZS 69.46 / St 81.70; LRKF ZS 73.73 / St 82.67; LRKF + quỹ đạo thô ZS 75.02 / St 82.24')
print('=' * 118)

# ---------------- (6) Lưu xác suất (dev/test, MỌI mẫu, theo idx) ----------------
meta = {s: [dict(idx=e['idx'], y=e['y'], depth=len(e['sents']) - 1) for e in SPLITS[s]] for s in ('dev', 'test')}
suffix = '' if VARIANTS == DEFAULT_VARIANTS else '_' + '_'.join(v.replace('+', '-') for v in VARIANTS)
fn = f'm1v2_dump_{DATASET}{suffix}.json'
json.dump(dict(dataset=DATASET, variants=VARIANTS, seeds=CFG['seeds'], best_variant=best_v[0], meta=meta, prob=DUMP,
               results={v: [dict(seed=r[0], epoch=r[1], dev=r[2], test=r[3]) for r in rs] for v, rs in RESULTS.items()}),
          open(fn, 'w', encoding='utf-8'))
print(f'[M1v2] Đã lưu {os.path.abspath(fn)} ({os.path.getsize(fn) / 1e6:.1f} MB) -> TẢI FILE NÀY VỀ (tab Output).')
