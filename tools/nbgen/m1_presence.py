# ==============================================================================
# M1 — PHÁT HIỆN CÓ LẬP TRƯỜNG: bài cuối CÓ đứng về một phía với chủ đề (Favor/Against) hay TRUNG LẬP?
# Thiết kế + lý do: docs/M1_THIET_KE.txt ; phân tích dữ liệu dẫn tới thiết kế: docs/M1_PHAN_TICH.txt.
# Nhãn: y = 1 nếu nhãn gốc là Favor/Against, 0 nếu Neutral (có sẵn cho MỌI mẫu). Nhãn train -> học;
#   dev -> chọn epoch/biến thể; test -> CHỈ để chấm. Lúc dự đoán chỉ dùng văn bản (không nhãn bài cha).
# Biến thể (mỗi biến thể 3 seed) — mỗi bước thêm đúng 1 nguồn thông tin, ứng với 1 giả thuyết:
#   'tgt'        : [chủ đề] [SEP] [con]                       S1/N1/N2: liên quan + bày tỏ, đọc riêng bài con
#   'tgt+par'    : [chủ đề | trả lời: cha] [SEP] [con]         S2/N3: lập trường qua hội thoại, tiếp nối chuỗi trung lập
#   'tgt+par+gp' : [chủ đề | ngữ cảnh: ông | trả lời: cha] [SEP] [con]   luận điểm của cha có phải điểm lập trường?
# Bất biến với cặp soi gương (ZS train): 'X' / 'X đảo nghĩa' cho CÙNG nhãn có/không lập trường (5541/5541 nhóm) -> bỏ trùng
#   train, giữ 1 bản chọn NGẪU NHIÊN trong nhóm (để chủ đề dạng phủ định vẫn có mặt như ở dev/test).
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
SMOKE = globals().get('SMOKE', False)                      # chạy thử nhỏ trên CPU
CFG = {
    # chars = số KÝ TỰ tối đa mỗi phần trước khi tokenize: (chủ đề, ông, cha, con)
    'zscsd': dict(model='hfl/chinese-roberta-wwm-ext', files=('train_data.json', 'dev_data.json', 'test_data.json'),
                  max_len=256, chars=(40, 60, 120, 150), bs=16, lr=2e-5, epochs=4, seeds=[1234, 1235, 1236], lang='zh'),
    'stance': dict(model='vinai/bertweet-base', files=('train_conversations.json', 'dev_conversations.json', 'test_conversations.json'),
                   max_len=128, chars=(160, 100, 200, 280), bs=16, lr=2e-5, epochs=5, seeds=[42, 43, 44], lang='en'),
}[DATASET]
DEFAULT_VARIANTS = ['tgt', 'tgt+par', 'tgt+par+gp']
VARIANTS = globals().get('VARIANTS', DEFAULT_VARIANTS)
if 'SEEDS' in globals():
    CFG['seeds'] = SEEDS
if SMOKE:
    CFG.update(epochs=1, seeds=CFG['seeds'][:1], bs=4)


def find(name):
    hits = glob.glob(f'/kaggle/input/**/{name}', recursive=True) + glob.glob(f'./**/{name}', recursive=True) + \
        glob.glob(f'D:/KLTN/**/{name}', recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


# ---------------- (1) Mẫu: bài cuối + ngữ cảnh, nhãn có/không lập trường ----------------
def load_split(fname):
    data = json.load(open(find(fname), encoding='utf-8'))
    out = []
    for i, x in enumerate(data):
        s = x['sentences']
        out.append(dict(idx=i, target=x['target'], child=s[-1], parent=s[-2] if len(s) > 1 else '',
                        gp=s[-3] if len(s) > 2 else '', depth=len(s) - 1, y=int(int(x['label']) != 2)))
    return out


SPLITS = {name: load_split(f) for name, f in zip(['train', 'dev', 'test'], CFG['files'])}
if SMOKE:
    SPLITS = {k: v[:64] for k, v in SPLITS.items()}
for name, ex in SPLITS.items():
    print(f'[M1] {name:5s}: {len(ex)} mẫu | có lập trường {100 * np.mean([e["y"] for e in ex]):.1f}% | '
          f'độ sâu 0/1/≥2: {sum(e["depth"] == 0 for e in ex)}/{sum(e["depth"] == 1 for e in ex)}/{sum(e["depth"] >= 2 for e in ex)}')


def text_a(e, variant):
    ct, cg, cp, _ = CFG['chars']
    zh = CFG['lang'] == 'zh'
    a = (f'话题：{e["target"][:ct]}' if zh else f'Topic: {e["target"][:ct]}')
    if variant in ('tgt+par+gp',) and e['gp']:
        a += (f'｜上文：{e["gp"][:cg]}' if zh else f' | Context: {e["gp"][:cg]}')
    if variant in ('tgt+par', 'tgt+par+gp'):
        if e['parent']:
            a += (f'｜回复：{e["parent"][:cp]}' if zh else f' | Replying to: {e["parent"][:cp]}')
        else:
            a += ('｜原帖' if zh else ' | Original post')        # bài gốc: không có bài cha
    return a


class DS(Dataset):
    def __init__(self, ex, variant, train=False):
        if train:
            # Khoá bỏ trùng KHÔNG phụ thuộc biến thể (không chứa chủ đề) -> mọi biến thể học CÙNG một tập mẫu.
            # ZS: cặp soi gương (cùng câu, chủ đề 'X' / 'X đảo nghĩa' như 反对X, X不好, 讨厌X) có cùng nhãn có/không
            # lập trường -> giữ 1 bản. Chọn bản NGẪU NHIÊN (rng cố định 0, giống nhau mọi biến thể/seed), KHÔNG giữ bản
            # đầu: file train luôn đặt dạng thuận trước -> giữ bản đầu thì chủ đề dạng phủ định chỉ còn 2% (dev/test 29-36%).
            groups = collections.OrderedDict()
            for e in ex:
                groups.setdefault((e['child'], e['parent'], e['gp'], e['y']), []).append(e)
            rng = random.Random(0)
            ex = [g[rng.randrange(len(g))] for g in groups.values()]
            print(f'[M1] {variant}: {len(ex)} mẫu train sau bỏ trùng ({sum(len(g) > 1 for g in groups.values())} nhóm ≥2 bản, chọn ngẫu nhiên 1)')
        self.ex, self.variant = ex, variant

    def __len__(self):
        return len(self.ex)

    def __getitem__(self, i):
        e = self.ex[i]
        return text_a(e, self.variant), e['child'][:CFG['chars'][3]], e['y']


def collate(tok):
    def f(b):
        a, c, y = zip(*b)
        enc = tok(list(a), list(c), truncation='longest_first', max_length=CFG['max_len'], padding=True, return_tensors='pt')
        enc['labels'] = torch.tensor(y)
        return enc
    return f


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(CFG['model'])
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(self.enc.config.hidden_size, 2)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kw = dict(input_ids=input_ids, attention_mask=attention_mask)
        if token_type_ids is not None and self.enc.config.type_vocab_size > 1:
            kw['token_type_ids'] = token_type_ids
        return self.head(self.drop(self.enc(**kw).last_hidden_state[:, 0]))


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
    return np.concatenate(out)                                   # xác suất CÓ lập trường


def metrics(ex, prob, th=0.5):
    y = np.array([e['y'] for e in ex]); yh = (prob >= th).astype(int)
    return dict(mf1=100 * f1_score(y, yh, average='macro', zero_division=0), f1N=100 * f1_score(y, yh, pos_label=0, zero_division=0),
                acc=100 * (y == yh).mean(), auc=100 * roc_auc_score(y, prob))


tok = AutoTokenizer.from_pretrained(CFG['model'], use_fast=CFG['lang'] == 'zh')
COL = collate(tok)
RESULTS, DUMP = collections.defaultdict(list), {}
for variant in VARIANTS:
    tr = DS(SPLITS['train'], variant, train=True)
    dv, te = DS(SPLITS['dev'], variant), DS(SPLITS['test'], variant)
    if variant == VARIANTS[0]:
        e0 = SPLITS['test'][min(5, len(SPLITS['test']) - 1)]
        print(f'[M1] ví dụ đầu vào ({variant}): A = {text_a(e0, variant)[:200]!r} | B = {e0["child"][:100]!r}')
    ys = np.array([e['y'] for e in tr.ex])
    w = torch.tensor(len(ys) / (2 * np.bincount(ys, minlength=2).clip(1)), dtype=torch.float, device=DEVICE)
    for seed in CFG['seeds']:
        set_seed(seed)
        g = torch.Generator(); g.manual_seed(seed)
        tl = DataLoader(tr, batch_size=CFG['bs'], shuffle=True, collate_fn=COL, generator=g)
        dl, tel = (DataLoader(d, batch_size=64, shuffle=False, collate_fn=COL) for d in (dv, te))
        model = Model().to(DEVICE)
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
            md = metrics(dv.ex, pd_)
            print(f'  [{variant} seed {seed}] epoch {ep + 1}: dev mF1 {md["mf1"]:.2f} F1-Neu {md["f1N"]:.2f} AUC {md["auc"]:.2f} ({time.time() - t0:.0f}s)')
            if best is None or md['mf1'] > best[0]:
                best = (md['mf1'], ep + 1, pd_, predict(model, tel))
        _, ep, pd_, pt_ = best
        md, mt = metrics(dv.ex, pd_), metrics(te.ex, pt_)
        RESULTS[variant].append((seed, ep, md, mt))
        DUMP[f'{variant}|{seed}'] = dict(dev=[round(float(v), 5) for v in pd_], test=[round(float(v), 5) for v in pt_])
        print(f'  => [{variant} seed {seed}] best epoch {ep}/{CFG["epochs"]}: dev mF1 {md["mf1"]:.2f} | TEST mF1 {mt["mf1"]:.2f} '
              f'F1-Neu {mt["f1N"]:.2f} acc {mt["acc"]:.2f} AUC {mt["auc"]:.2f}')
        del model, opt
        torch.cuda.empty_cache()

# ---------------- (2) Bảng kết quả (ngưỡng 0.5; ngưỡng chọn trên dev + ghép vào LRKF làm local: node tools/m1_local.js) ----------------
print('\n' + '=' * 118)
print(f'M1 — CÓ LẬP TRƯỜNG vs TRUNG LẬP ({DATASET}), ngưỡng 0.5. Trung bình ± độ lệch chuẩn qua {len(CFG["seeds"])} seed.')
print(f"{'Phương pháp':<24} | {'Dev mF1':>13} | {'Test mF1':>13} | {'Test F1-Neu':>13} | {'Test Acc':>13} | {'Test AUC':>13}")
print('-' * 118)
yd = np.array([e['y'] for e in SPLITS['dev']]); yt = np.array([e['y'] for e in SPLITS['test']])
print(f"{'Luật: luôn có lập trường':<24} | {100 * f1_score(yd, np.ones_like(yd), average='macro'):13.2f} | "
      f"{100 * f1_score(yt, np.ones_like(yt), average='macro'):13.2f} | {0:13.2f} | {100 * yt.mean():13.2f} | {50:13.2f}")
ms = lambda v: f'{np.mean(v):6.2f} ± {np.std(v):4.2f}'
best_v = None
for variant, rs in RESULTS.items():
    d = [r[2]['mf1'] for r in rs]
    print(f'{variant:<24} | {ms(d)} | {ms([r[3]["mf1"] for r in rs])} | {ms([r[3]["f1N"] for r in rs])} | '
          f'{ms([r[3]["acc"] for r in rs])} | {ms([r[3]["auc"] for r in rs])}')
    if best_v is None or np.mean(d) > best_v[1]:
        best_v = (variant, np.mean(d))
print('-' * 118)
print(f'Biến thể chọn theo DEV (TB seed): {best_v[0]}   | best epoch từng lần chạy: ' +
      ', '.join(f'{v}:{[r[1] for r in rs]}' for v, rs in RESULTS.items()))
print('Mốc (tính local, cùng test): LRKF v1 tách Neutral — ZS AUC 73.73 / mF1 66.98 (argmax); Stance AUC 82.67 / mF1 74.36 (argmax)')
print('=' * 118)

# ---------------- (3) Lưu xác suất 'có lập trường' (dev/test, MỌI mẫu) cho phân tích local ----------------
meta = {s: [dict(idx=e['idx'], y=e['y'], depth=e['depth']) for e in SPLITS[s]] for s in ('dev', 'test')}
suffix = '' if VARIANTS == DEFAULT_VARIANTS else '_' + '_'.join(v.replace('+', '-') for v in VARIANTS)
fn = f'm1_dump_{DATASET}{suffix}.json'
json.dump(dict(dataset=DATASET, variants=VARIANTS, seeds=CFG['seeds'], best_variant=best_v[0], meta=meta, prob=DUMP,
               results={v: [dict(seed=r[0], epoch=r[1], dev=r[2], test=r[3]) for r in rs] for v, rs in RESULTS.items()}),
          open(fn, 'w', encoding='utf-8'))
print(f'[M1] Đã lưu {os.path.abspath(fn)} ({os.path.getsize(fn) / 1e6:.1f} MB) -> TẢI FILE NÀY VỀ (tab Output).')
