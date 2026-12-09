# ==============================================================================
# M2 — QUAN HỆ TƯƠNG ĐỐI GIỮA HAI BÌNH LUẬN: CÙNG PHE hay KHÁC PHE (không cần hiểu chủ đề)
# Cặp = (bình luận cha, bình luận con trả lời nó), hai người KHÁC nhau (tự trả lời mình do M3 xử lý bằng danh tính).
# Nhãn cặp SUY RA từ nhãn lập trường có sẵn của 2 bình luận (cả hai đều Favor/Against):
#   cùng nhãn -> 0 'cùng phe' ; khác nhãn -> 1 'khác phe'. Cặp có bình luận Neutral: không có nhãn cặp (vẫn được DỰ ĐOÁN để dump).
# Nhãn train -> học; nhãn dev -> chọn epoch/biến thể; nhãn test -> CHỈ để chấm. Không dùng nhãn khi dự đoán.
# Biến thể (mỗi biến thể chạy 3 seed):
#   'pair'        : [cha] [SEP] [con]                        (thuần quan hệ, không thấy chủ đề -> chuyển giao zero-shot)
#   'pair+target' : [chủ đề : cha] [SEP] [con]
#   'pair+ctx'    : [ông : cha] [SEP] [con]                   (thêm bình luận mà cha đang trả lời)
# Mốc phải vượt (cặp trả lời người khác, test): luật 'luôn khác phe' ; suy từ dự đoán LRKF (ZS 48.8% / Stance 56.0% acc).
# ==============================================================================
import os, glob, json, random, copy, time, collections
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import transformers
transformers.logging.set_verbosity_error()
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, roc_auc_score

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SMOKE = globals().get('SMOKE', False)                      # chạy thử nhỏ trên CPU
CFG = {
    'zscsd': dict(model='hfl/chinese-roberta-wwm-ext', files=('train_data.json', 'dev_data.json', 'test_data.json'),
                  max_len=256, chars=150, bs=16, lr=2e-5, epochs=4, seeds=[1234, 1235, 1236], lang='zh'),
    'stance': dict(model='vinai/bertweet-base', files=('train_conversations.json', 'dev_conversations.json', 'test_conversations.json'),
                   max_len=128, chars=300, bs=16, lr=2e-5, epochs=8, seeds=[42, 43, 44], lang='en'),
}[DATASET]
VARIANTS = globals().get('VARIANTS', ['pair', 'pair+target', 'pair+ctx'])
if SMOKE:
    CFG.update(epochs=1, seeds=CFG['seeds'][:1], bs=4)


def find(name):
    hits = glob.glob(f'/kaggle/input/**/{name}', recursive=True) + glob.glob(f'./**/{name}', recursive=True) + \
        glob.glob(f'D:/KLTN/**/{name}', recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


# ---------------- (1) Tách cặp từ dữ liệu gốc ----------------
def load_split(fname):
    data = json.load(open(find(fname), encoding='utf-8'))
    lab = {(x['target'], tuple(x['sentences'])): int(x['label']) for x in data}
    pairs = []
    for i, x in enumerate(data):
        s = x['sentences']
        us = x.get('raw_usernames') or x['speakers']
        if len(s) < 2 or str(us[-1]) == str(us[-2]):
            continue
        pl = lab.get((x['target'], tuple(s[:-1])))
        cl = int(x['label'])
        y = None if (pl is None or pl == 2 or cl == 2) else int(pl != cl)
        pairs.append(dict(idx=i, id=x.get('id', i), target=x['target'], parent=s[-2], child=s[-1],
                          gp=s[-3] if len(s) > 2 else '', y=y))
    return data, pairs


SPLITS = {}
for name, fname in zip(['train', 'dev', 'test'], CFG['files']):
    SPLITS[name] = load_split(fname)
    if SMOKE:
        SPLITS[name] = (SPLITS[name][0], [p for p in SPLITS[name][1] if p['y'] is not None][:64])
for name, (data, pairs) in SPLITS.items():
    lab = [p['y'] for p in pairs if p['y'] is not None]
    print(f'[M2] {name:5s}: {len(data)} mẫu | cặp trả lời người khác {len(pairs)} | có nhãn cặp {len(lab)} '
          f'(khác phe {100 * np.mean(lab):.1f}%)')


def text_a(p, variant):
    c = CFG['chars']
    a = p['parent'][:c]
    if variant == 'pair+target':
        a = (f'话题：{p["target"]}。' if CFG['lang'] == 'zh' else f'Topic: {p["target"]}. ') + a
    elif variant == 'pair+ctx' and p['gp']:
        a = p['gp'][:c // 2] + (' ‖ ' if CFG['lang'] == 'en' else '‖') + a
    return a


class PairDS(Dataset):
    def __init__(self, pairs, variant, tok, train=False):
        if train:                                   # bỏ trùng (cặp soi gương ở ZS cho cùng một cặp với cùng nhãn)
            # Khoá KHÔNG phụ thuộc biến thể (không chứa chủ đề) -> cả 3 biến thể học CÙNG một tập cặp, chỉ khác đầu vào.
            # (Bản cũ dùng text_a(p, variant): với 'pair+target' hai bản soi gương 'X' / '反对X' khác khoá nên không bị bỏ
            #  -> pair+target học ~2 lần số cặp của pair/pair+ctx, so sánh biến thể bị lệch.)
            seen, uniq = set(), []
            for p in pairs:
                k = (p['parent'], p['child'], p['gp'], p['y'])
                if p['y'] is not None and k not in seen:
                    seen.add(k); uniq.append(p)
            pairs = uniq
            print(f'[M2] {variant}: {len(pairs)} cặp train sau bỏ trùng')
        self.pairs, self.variant, self.tok = pairs, variant, tok

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        p = self.pairs[i]
        return text_a(p, self.variant), p['child'][:CFG['chars']], -1 if p['y'] is None else p['y']


def collate(tok):
    def f(b):
        a, c, y = zip(*b)
        enc = tok(list(a), list(c), truncation='longest_first', max_length=CFG['max_len'], padding=True, return_tensors='pt')
        enc['labels'] = torch.tensor(y)
        return enc
    return f


class PairModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(CFG['model'])
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(self.enc.config.hidden_size, 2)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kw = dict(input_ids=input_ids, attention_mask=attention_mask)
        if token_type_ids is not None and self.enc.config.type_vocab_size > 1:
            kw['token_type_ids'] = token_type_ids
        h = self.enc(**kw).last_hidden_state[:, 0]
        return self.head(self.drop(h))


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    out = []
    for b in loader:
        b = {k: v.to(DEVICE) for k, v in b.items() if k != 'labels'}
        with torch.autocast('cuda', enabled=DEVICE == 'cuda'):
            out.append(model(**b).float().softmax(-1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def metrics(pairs, prob):
    m = np.array([p['y'] is not None for p in pairs])
    y = np.array([p['y'] for p in pairs if p['y'] is not None]); pr = prob[m]; yh = (pr >= 0.5).astype(int)
    auc = roc_auc_score(y, pr) if len(set(y)) > 1 else float('nan')
    return dict(mf1=100 * f1_score(y, yh, average='macro', zero_division=0), acc=100 * (y == yh).mean(), auc=100 * auc)


tok = AutoTokenizer.from_pretrained(CFG['model'], use_fast=CFG['lang'] == 'zh')
COL = collate(tok)
RESULTS, DUMP = collections.defaultdict(list), {}
for variant in VARIANTS:
    tr = PairDS(SPLITS['train'][1], variant, tok, train=True)
    dv, te = PairDS(SPLITS['dev'][1], variant, tok), PairDS(SPLITS['test'][1], variant, tok)
    ys = np.array([p['y'] for p in tr.pairs])
    w = torch.tensor(len(ys) / (2 * np.bincount(ys, minlength=2).clip(1)), dtype=torch.float, device=DEVICE)
    for seed in CFG['seeds']:
        set_seed(seed)
        g = torch.Generator(); g.manual_seed(seed)
        tl = DataLoader(tr, batch_size=CFG['bs'], shuffle=True, collate_fn=COL, generator=g)
        dl, tel = (DataLoader(d, batch_size=64, shuffle=False, collate_fn=COL) for d in (dv, te))
        model = PairModel().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=0.01)
        steps = len(tl) * CFG['epochs']
        sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        scaler = torch.cuda.amp.GradScaler(enabled=DEVICE == 'cuda')
        lossf = nn.CrossEntropyLoss(weight=w)
        best, t0 = None, time.time()
        for ep in range(CFG['epochs']):
            model.train()
            for b in tl:
                y = b.pop('labels').to(DEVICE)
                b = {k: v.to(DEVICE) for k, v in b.items()}
                with torch.autocast('cuda', enabled=DEVICE == 'cuda'):
                    loss = lossf(model(**b).float(), y)
                opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
            pd_ = predict(model, dl)
            md = metrics(dv.pairs, pd_)
            print(f'  [{variant} seed {seed}] epoch {ep + 1}: dev mF1 {md["mf1"]:.2f} acc {md["acc"]:.2f} AUC {md["auc"]:.2f} '
                  f'({time.time() - t0:.0f}s)')
            if best is None or md['mf1'] > best[0]:
                best = (md['mf1'], ep + 1, pd_, predict(model, tel))
        _, ep, pd_, pt_ = best
        md, mt = metrics(dv.pairs, pd_), metrics(te.pairs, pt_)
        RESULTS[variant].append((seed, ep, md, mt))
        DUMP[f'{variant}|{seed}'] = dict(dev=[round(float(v), 5) for v in pd_], test=[round(float(v), 5) for v in pt_])
        print(f'  => [{variant} seed {seed}] best epoch {ep}: dev mF1 {md["mf1"]:.2f} | TEST mF1 {mt["mf1"]:.2f} '
              f'acc {mt["acc"]:.2f} AUC {mt["auc"]:.2f}')
        del model, opt
        torch.cuda.empty_cache()

# ---------------- (2) Bảng kết quả ----------------
print('\n' + '=' * 110)
print(f'M2 — CẶP TRẢ LỜI NGƯỜI KHÁC, CÓ NHÃN CẶP ({DATASET}). Trung bình ± độ lệch chuẩn qua {len(CFG["seeds"])} seed.')
print(f"{'Phương pháp':<26} | {'Dev mF1':>13} | {'Test mF1':>13} | {'Test Acc':>13} | {'Test AUC':>13}")
print('-' * 110)
yd =np.array([p['y'] for p in SPLITS['dev'][1] if p['y'] is not None])
yt = np.array([p['y'] for p in SPLITS['test'][1] if p['y'] is not None])
maj = int(np.mean([p['y'] for p in SPLITS['train'][1] if p['y'] is not None]) >= 0.5)
print(f"{'Luật: luôn ' + ('khác phe' if maj else 'cùng phe') + ' (đa số train)':<26} | "
      f"{100 * f1_score(yd, np.full_like(yd, maj), average='macro'):13.2f} | {100 * f1_score(yt, np.full_like(yt, maj), average='macro'):13.2f} | "
      f"{100 * (yt == maj).mean():13.2f} | {'50.00':>13}")
ms = lambda v: f'{np.mean(v):6.2f} ± {np.std(v):4.2f}'
best_v = None
for variant, rs in RESULTS.items():
    d = [r[2]['mf1'] for r in rs]
    print(f'{variant:<26} | {ms(d)} | {ms([r[3]["mf1"] for r in rs])} | {ms([r[3]["acc"] for r in rs])} | {ms([r[3]["auc"] for r in rs])}')
    if best_v is None or np.mean(d) > best_v[1]:
        best_v = (variant, np.mean(d))
print('-' * 110)
print(f'Biến thể chọn theo DEV (TB 3 seed): {best_v[0]}')
print('Mốc ngoài notebook (tính local từ dự đoán LRKF v1, cùng tập cặp test): ZS acc 48.8 / mF1 44.2 ; Stance acc 56.0 / mF1 55.9')
print('=' * 110)

# ---------------- (3) Lưu xác suất 'khác phe' cho M3 (thử local) ----------------
meta = {s: [dict(idx=p['idx'], id=p['id'], y=p['y']) for p in SPLITS[s][1]] for s in ('dev', 'test')}
fn = f'm2_dump_{DATASET}.json'
json.dump(dict(dataset=DATASET, variants=VARIANTS, seeds=CFG['seeds'], best_variant=best_v[0], meta=meta, prob=DUMP,
               results={v: [dict(seed=r[0], epoch=r[1], dev=r[2], test=r[3]) for r in rs] for v, rs in RESULTS.items()}),
          open(fn, 'w', encoding='utf-8'))
print(f'[M2] Đã lưu {os.path.abspath(fn)} ({os.path.getsize(fn) / 1e6:.1f} MB) -> TẢI FILE NÀY VỀ (tab Output).')
