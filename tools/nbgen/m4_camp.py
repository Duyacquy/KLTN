# ==============================================================================
# M4 — HUẤN LUYỆN BỘ CHẤM HƯỚNG g(chủ đề, bài cha, bài). Thiết kế + tiêu chí: docs/M4_THIET_KE.txt (mục 4, 5, 7).
# Hai biến thể, CÙNG lô, CÙNG số bước, khác đúng 1 điểm:
#   'bai' : BCE trên từng bài (ủng hộ = 1, phản đối = 0)
#   'phe' : BCE như trên + softplus(−(G⁺ − G⁻)), G± = TB điểm 4 bài mỗi phe CÙNG chủ đề (thiên lệch theo chủ đề triệt tiêu)
# Mô hình phần k học 4 phần còn lại của TRAIN, chấm phần k (ngoài mẫu) + dev + test. Epoch CỐ ĐỊNH, lấy epoch cuối,
#   không chọn gì theo dev. Notebook KHÔNG đọc nhãn test, KHÔNG in số nào trên test: điểm test ghi ra file riêng.
# ==============================================================================
import os, time
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
transformers.logging.set_verbosity_error()
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SMOKE = globals().get('SMOKE', False)                      # chạy thử nhỏ trên CPU
VARIANTS = globals().get('VARIANTS', ['bai', 'phe'])
OUT = globals().get('OUT', '.')
CFG = dict(CFG_ALL[DATASET], topics_per_batch=2, per_camp=4, bs_eval=64)
assert set(VARIANTS) <= {'bai', 'phe'}
if SMOKE:
    CFG.update(epochs=1, max_len=48, bs_eval=16)

TRAIN = pick_phrasing(load_split(DATASET, 'train'))
DEV = load_split(DATASET, 'dev')
TEST = [dict(e, y=None) for e in load_split(DATASET, 'test')]              # bỏ nhãn test ngay từ đầu
if SMOKE:                                                  # 10 chủ đề train, 3 dev, 3 test; ≤ 5 bài mỗi (chủ đề, nhãn)
    def shrink(ex, n_topic, ok):
        ts, seen, out = [t for t in dict.fromkeys(e['target'] for e in ex) if t in ok][:n_topic], collections.Counter(), []
        for e in ex:
            if e['target'] in ts and seen[(e['target'], e['y'])] < 5:
                seen[(e['target'], e['y'])] += 1; out.append(e)
        return out
    TRAIN, DEV = shrink(TRAIN, 10, camps(TRAIN)), shrink(DEV, 3, camps(DEV))
    TEST = shrink(TEST, 3, {e['target'] for e in TEST})
FOLD = make_folds(TRAIN)
for name, ex in (('train', TRAIN), ('dev', DEV)):
    c = camps(ex)
    print(f'[M4] {name:5s}: {len({e["target"] for e in ex})} chủ đề, {len(ex)} bài, {sum(e["y"] < 2 for e in ex)} bài F/A | '
          f'chấm được hướng: {len(c)} chủ đề')
print(f'[M4] test : {len({e["target"] for e in TEST})} chủ đề, {len(TEST)} bài (không đọc nhãn)')
print(f'[M4] ví dụ đầu vào: A = {text_a(DEV[1], CFG)[:160]!r} | B = {DEV[1]["child"][:80]!r}')

tok = AutoTokenizer.from_pretrained(CFG['model'], use_fast=CFG['lang'] == 'zh')


def encode(ex):
    enc = tok([text_a(e, CFG) for e in ex], [e['child'][:CFG['chars'][2]] for e in ex], truncation='longest_first',
              max_length=CFG['max_len'], padding=True, return_tensors='pt')
    return {k: v.to(DEVICE) for k, v in enc.items()}


class Scorer(nn.Module):
    """[CLS] -> Dropout -> 1 số g. g > 0: bài nghiêng về ủng hộ chủ đề."""
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(CFG['model'])
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(self.enc.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kw = dict(input_ids=input_ids, attention_mask=attention_mask)
        if token_type_ids is not None and self.enc.config.type_vocab_size > 1:
            kw['token_type_ids'] = token_type_ids
        return self.head(self.drop(self.enc(**kw).last_hidden_state[:, 0])).squeeze(-1)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def sample_batches(ex, steps, seed):
    """Mỗi lô = 2 chủ đề khác nhau × (4 bài ủng hộ + 4 bài phản đối), xếp đúng thứ tự đó. Chủ đề quay vòng đều nhau.
    Chỉ phụ thuộc (ex, steps, seed) -> hai biến thể nhận CÙNG các lô."""
    rng, C, m = np.random.default_rng(seed), camps(ex), CFG['per_camp']
    ts, queue = list(C), []
    assert len(ts) >= CFG['topics_per_batch']
    for _ in range(steps):
        pick = []
        while len(pick) < CFG['topics_per_batch']:
            if not queue:
                queue = [ts[j] for j in rng.permutation(len(ts))]
            j = next((j for j, t in enumerate(queue) if t not in pick), None)
            if j is None:                                   # hàng đợi chỉ còn chủ đề đã chọn -> trộn vòng mới
                queue = [ts[j] for j in rng.permutation(len(ts))] + queue
                continue
            pick.append(queue.pop(j))
        yield [int(i) for t in pick for side in C[t] for i in rng.choice(side, m, replace=len(side) < m)]


def loss_fn(g, variant):
    G = g.view(CFG['topics_per_batch'], 2, CFG['per_camp'])              # [chủ đề, (ủng hộ, phản đối), bài]
    y = torch.zeros_like(G); y[:, 0] = 1.0
    bce = F.binary_cross_entropy_with_logits(G, y)
    if variant == 'bai':
        return bce
    m = G.mean(-1)
    return bce + F.softplus(-(m[:, 0] - m[:, 1])).mean()


@torch.no_grad()
def score(model, ex):
    model.eval()
    order = sorted(range(len(ex)), key=lambda i: len(ex[i]['parent'][:CFG['chars'][1]]) + len(ex[i]['child'][:CFG['chars'][2]]))
    g = np.zeros(len(ex))
    for b in range(0, len(order), CFG['bs_eval']):
        ix = order[b:b + CFG['bs_eval']]
        with torch.autocast('cuda', enabled=DEVICE == 'cuda'):
            g[ix] = model(**encode([ex[i] for i in ix])).float().cpu().numpy()
    return g


def show(g, ex):
    h = topic_hits(g, ex); fa = [i for i, e in enumerate(ex) if e['y'] < 2]
    acc = 100 * np.mean([(g[i] > 0) == (ex[i]['y'] == 0) for i in fa])
    return f'chủ đề đúng hướng {sum(h.values())}/{len(h)} | từng bài {acc:.1f}%'


def train_fold(variant, k):
    seed = CFG['seed'] + k
    tr, held = [e for e in TRAIN if FOLD[e['target']] != k], [e for e in TRAIN if FOLD[e['target']] == k]
    held_fa = [e for e in held if e['y'] < 2]
    size = 2 * CFG['topics_per_batch'] * CFG['per_camp']
    per_ep = 2 if SMOKE else max(1, round(sum(e['y'] < 2 for e in tr) / size)); steps = per_ep * CFG['epochs']
    set_seed(seed)
    model = Scorer().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.cuda.amp.GradScaler(enabled=DEVICE == 'cuda')
    t0, tot, log = time.time(), 0.0, []
    for i, ix in enumerate(sample_batches(tr, steps, seed), 1):
        model.train()
        b = encode([tr[j] for j in ix])
        with torch.autocast('cuda', enabled=DEVICE == 'cuda'):
            g = model(**b)
        loss = loss_fn(g.float(), variant)
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
        tot += loss.item()
        if i % per_ep == 0:                                  # chỉ để chẩn đoán; KHÔNG dùng để chọn epoch
            s = score(model, held_fa); log.append(dict(epoch=i // per_ep, loss=tot / per_ep, hits=sum(topic_hits(s, held_fa).values())))
            print(f'  [{variant} phần {k} seed {seed}] epoch {i // per_ep}/{CFG["epochs"]}: loss {tot / per_ep:.3f} | ngoài mẫu: {show(s, held_fa)} ({time.time() - t0:.0f}s)')
            tot = 0.0
    out = {name: score(model, ex) for name, ex in (('held', held), ('dev', DEV), ('test', TEST))}
    del model, opt
    torch.cuda.empty_cache()
    return held, out, log


r5 = lambda v: [round(float(x), 5) for x in v]
SUMMARY = []
for variant in VARIANTS:
    oof, gd, gt, logs = {}, [], [], []
    for k in range(N_FOLDS):
        held, out, log = train_fold(variant, k)
        oof.update({e['idx']: v for e, v in zip(held, out['held'])})
        gd.append(out['dev']); gt.append(out['test']); logs.append(log)
    g_tr = np.array([oof[e['idx']] for e in TRAIN]); assert len(oof) == len(TRAIN)
    h1, h2 = topic_hits(g_tr, TRAIN), topic_hits(np.mean(gd, 0), DEV)
    SUMMARY.append((variant, h1, h2, [sum(topic_hits(g, DEV).values()) for g in gd]))
    tail = f'{DATASET}_{variant}' + ('_smoke' if SMOKE else '')
    head = dict(dataset=DATASET, variant=variant, seeds=[CFG['seed'] + k for k in range(N_FOLDS)], epochs=CFG['epochs'], smoke=SMOKE)
    json.dump(dict(head, folds=FOLD, log=logs, train=dict(idx=[e['idx'] for e in TRAIN], y=[e['y'] for e in TRAIN], g=r5(g_tr)),
                   dev=dict(idx=[e['idx'] for e in DEV], y=[e['y'] for e in DEV], g=[r5(g) for g in gd])),
              open(os.path.join(OUT, f'm4_dump_{tail}.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    json.dump(dict(head, test=dict(idx=[e['idx'] for e in TEST], g=[r5(g) for g in gt])),
              open(os.path.join(OUT, f'm4_test_{tail}.json'), 'w', encoding='utf-8'))
    print(f'[M4] đã lưu m4_dump_{tail}.json và m4_test_{tail}.json')

# ---------------- Bảng tóm tắt (train ngoài mẫu + dev). Cổng G0 chính thức: python -X utf8 tools/m4_local.py ----------------
pc = lambda h: f'{sum(h.values())}/{len(h)} = {100 * np.mean(list(h.values())):.1f}%'
print('\n' + '=' * 112)
print(f'M4 — % CHỦ ĐỀ ĐÚNG HƯỚNG, phe thật ({DATASET}). Train = chấm ngoài mẫu; dev = TB điểm {N_FOLDS} mô hình. Không có số test.')
print(f"{'Biến thể':<10} | {'Train ngoài mẫu':>20} | {'Dev':>18} | {'GỘP (dùng cho G0)':>20} | dev từng mô hình")
print('-' * 112)
for v, a, b, each in SUMMARY:
    print(f'{v:<10} | {pc(a):>20} | {pc(b):>18} | {pc({**a, **b}):>20} | {each}')
print('-' * 112)
print('Mốc không huấn luyện hướng (cùng chủ đề, gộp): ZS 87/134 (điền khuyết), Stance 107/123 (PLM đông cứng). Cổng G0: ZS ≥ 88/134, Stance ≥ 108/123.')
print('TẢI VỀ (tab Output) tất cả file m4_dump_*.json và m4_test_*.json -> đặt vào results/m4_dump/')
print('=' * 112)
