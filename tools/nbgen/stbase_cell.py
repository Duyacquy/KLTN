# ==============================================================================
# BASELINE STANCEOSAURUS (Zheng et al., EMNLP 2022, §4.1–4.3) — TÁI HIỆN THEO BÀI BÁO, KHÔNG CHỈNH THEO DATASET
# Cell trước đặt: DATASET = 'zscsd' | 'stance' ; SEED ; LR, BETA, GAMMA (cố định, xem dưới)
# Tuỳ chọn: SMOKE = False (True = 48 mẫu/tập, 1 epoch) ; USE_AMP = False
#
# THEO BÀI BÁO (trích §4.1–4.3):
#   - "sentence-pair classification ... [CLS] claim [SEP] text", text = bài cần đoán NỐI với ngữ cảnh (bài cha + tiêu đề
#     HTML trích từ URL). Ở dữ liệu dựng lại, tiêu đề là lượt "[Article Title]: ..." ở vị trí 0 -> text = bài cuối + bài cha
#     + tiêu đề (nếu có và chưa nằm trong 2 lượt kia), nối bằng dấu cách.
#   - "replace usernames and URLs with special tokens" -> @USER, HTTPURL (quy ước của BERTweet).
#   - "truncate or pad the input to a sequence length of 256 as in BERT and BERTweet" (chú thích 8: 128 cho BERTweet-base)
#     -> Stance (vinai/bertweet-base): 128 ; ZS-CSD (hfl/chinese-roberta-wwm-ext, kiến trúc BERT): 256.
#   - "trained for 10 epochs and optimized with the Adam optimizer", batch 8,
#     "select the best checkpoint that achieves the highest Macro F1 on the development set".
#   - Class-balanced focal loss (Cui et al., 2019; Baheti et al., 2021):
#       CBfoc(s, y) = − (1−β)/(1−β^{n_y}) · Σ_m (1 − p_m)^γ · log p_m ,  p_m = sigmoid(z'_m), z'_m = z_m nếu m = y, −z_m nếu không.
# BÀI BÁO KHÔNG NÓI -> LẤY THEO CODE CỦA NHÓM TÁC GIẢ (Baheti et al. 2021, github abaheti95/ToxiChat, cùng tác giả Baheti):
#   - CB focal: trọng số (1−β)/(1−β^n) KHÔNG chuẩn hoá, sigmoid một-chọi-phần-còn-lại, CỘNG qua batch (không lấy TB);
#     mặc định β = 0.9999, γ = 1.0.
#   - AdamW(eps 1e-8, weight_decay 0 = Adam), lịch tuyến tính không warmup, clip grad 1.0, FP32.
#   - Đầu phân loại chuẩn: AutoModelForSequenceClassification (3 lớp).
# SIÊU THAM SỐ CỐ ĐỊNH, KHÔNG CHỈNH TRÊN DỮ LIỆU CỦA ĐỀ TÀI (quyết định 2026-12-10). Bài gốc chỉ nêu lưới
#   (LR ∈ {1e-5,3e-5,5e-5,7e-5,9e-5}, β ∈ [0.1,1), γ ∈ [0.1,1.1], chọn trên dev của họ), không công bố giá trị chọn:
#   - LR = 3e-5: Stanceosaurus 2.0 (cùng nhóm, arXiv 2402.03642, phụ lục E): "Learning Rate: 3e-5", siêu tham số
#     "chosen based off of best performing hyper parameters in the original Stanceosaurus model".
#   - β = 0.9999, γ = 1.0: giá trị viết cứng trong code CB focal của Baheti (ToxiChat), đồng tác giả Stanceosaurus.
#   3 seed {42, 1234, 2025}.
# KHÁC BÀI BÁO (bắt buộc / do dữ liệu): dữ liệu 3 lớp (bài báo chính là 5 lớp, có bảng 3 lớp); ZS-CSD tiếng Trung
#   -> backbone hfl/chinese-roberta-wwm-ext (cùng backbone với LRKF / SITPCL); padding động (cùng kết quả với pad cố định).
# ==============================================================================
import os, re, glob, json, random, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
import transformers
transformers.logging.set_verbosity_error()
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, accuracy_score

SMOKE = globals().get('SMOKE', False)
USE_AMP = globals().get('USE_AMP', False)
assert DATASET in ('zscsd', 'stance')

CFG = {
    'zscsd': dict(lang='zh', bert_dir='hfl/chinese-roberta-wwm-ext', max_len=256, fast=True,
                  files=('train_data.json', 'dev_data.json', 'test_data.json'), labels=['Favor', 'Against', 'Neutral']),
    'stance': dict(lang='en', bert_dir='vinai/bertweet-base', max_len=128, fast=False,
                   files=('train_conversations.json', 'dev_conversations.json', 'test_conversations.json'),
                   labels=['Supporting', 'Refuting', 'Other']),
}[DATASET]
HP = dict(epochs=10, batch=8, adam_eps=1e-8, weight_decay=0.0, warmup=0, max_grad_norm=1.0, max_len=CFG['max_len'])
if SMOKE:
    HP['epochs'] = 1
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


def find(name):
    hits = glob.glob(f'/kaggle/input/**/{name}', recursive=True) + glob.glob(f'./**/{name}', recursive=True) + \
        glob.glob(f'D:/KLTN/**/{name}', recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


# ---------------- (1) Dữ liệu: [CLS] claim [SEP] (bài cuối + bài cha + tiêu đề) ----------------
URL_RE = re.compile(r'https?://\S+|www\.\S+')
USER_RE = re.compile(r'@(?!USER\b)[^\s@:：,，。;；!！?？()（）\[\]]+')


def norm(t):
    """Thay URL -> HTTPURL, @tên -> @USER (bài báo §4.3). Áp dụng giống nhau cho cả 2 dataset."""
    return USER_RE.sub('@USER', URL_RE.sub('HTTPURL', t)).strip()


TITLE = '[Article Title]'


def build_text(sents):
    last = len(sents) - 1
    parts = [sents[last]]
    if last >= 1:
        parts.append(sents[last - 1])                                   # bài cha
    titles = [i for i, s in enumerate(sents) if s.startswith(TITLE) and i not in (last, last - 1)]
    parts += [sents[i] for i in titles]                                  # tiêu đề HTML (nếu có)
    return ' '.join(norm(p) for p in parts)


def load(split_file):
    raw = json.load(open(find(split_file), encoding='utf-8'))
    out = []
    for i, x in enumerate(raw):
        out.append(dict(idx=i, id=x.get('id', i), target=x['target'], ttype=x.get('target_type', ''),
                        claim=norm(x['target']), text=build_text(list(x['sentences'])), label=int(x['label'])))
    return out


DATA = {k: load(f) for k, f in zip(('train', 'dev', 'test'), CFG['files'])}
if SMOKE:
    DATA = {k: v[:48] for k, v in DATA.items()}
print(f'[STBASE] dataset={DATASET} seed={SEED} lr={LR:g} beta={BETA} gamma={GAMMA} amp={USE_AMP} smoke={SMOKE} device={DEVICE} | '
      + ' | '.join(f'{k} {len(v)}' for k, v in DATA.items()))
x0 = next((x for x in DATA['train'] if TITLE in x['text']), DATA['train'][0])
print('[STBASE] ví dụ đầu vào: claim =', x0['claim'][:120], '|| text =', x0['text'][:300])

tokenizer = AutoTokenizer.from_pretrained(CFG['bert_dir'], use_fast=CFG['fast'])
N_TRUNC = [0]


def collate(batch):
    enc = tokenizer([b['claim'] for b in batch], [b['text'] for b in batch], truncation=True,
                    max_length=HP['max_len'], padding=True, return_tensors='pt')
    return dict(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'],
                **({'token_type_ids': enc['token_type_ids']} if 'token_type_ids' in enc else {}),
                labels=torch.tensor([b['label'] for b in batch]))


full = [len(tokenizer(x['claim'], x['text'])['input_ids']) for x in DATA['train']]
print(f'[STBASE] train: {100 * np.mean(np.array(full) > HP["max_len"]):.1f}% mẫu bị cắt ở max_len {HP["max_len"]}')
COUNTS = [sum(x['label'] == c for x in DATA['train']) for c in range(3)]


# ---------------- (2) Class-balanced focal loss (y hệt code nhóm tác giả, ToxiChat) ----------------
def cb_weights(counts, beta):
    n = np.array(counts, dtype=np.float64)
    return torch.tensor((1 - beta) / (1 - np.power(beta, n)), dtype=torch.float)   # không chuẩn hoá


def cb_focal(logits, target, w, gamma):
    z = -logits.float()
    z[torch.arange(len(target)), target] *= -1                         # z'_m = z_m nếu m = y, −z_m nếu không
    log_p = F.logsigmoid(z)                                            # log p_m, p_m = sigmoid(z'_m)
    first = torch.sigmoid(-z) ** gamma                                 # (1 − p_m)^γ
    per = (first * log_p).sum(1)                                       # Σ_m (1 − p_m)^γ log p_m
    return -(w.to(logits.device)[target] * per).sum()                  # cộng qua batch như code gốc


# ---------------- (3) Huấn luyện 1 cấu hình ----------------
def metrics(y, pred, ttype):
    y, pred, ttype = np.array(y), np.array(pred), np.array(ttype)
    r = {'per_class': (100 * f1_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)).round(2).tolist(),
         'macro_f1': 100 * f1_score(y, pred, labels=[0, 1, 2], average='macro', zero_division=0),
         'acc': round(100 * accuracy_score(y, pred), 2)}
    for name, code in [('noun', 'n'), ('claim', 'c')]:
        m = ttype == code
        r[name] = round(100 * f1_score(y[m], pred[m], labels=[0, 1, 2], average='macro', zero_division=0), 2) if m.any() else None
    return r


def evaluate(model, split):
    model.eval()
    loader = DataLoader(DATA[split], batch_size=32, shuffle=False, collate_fn=collate)
    P = []
    with torch.no_grad():
        for b in loader:
            b = {k: v.to(DEVICE) for k, v in b.items() if k != 'labels'}
            with torch.cuda.amp.autocast(enabled=USE_AMP):
                P.append(torch.softmax(model(**b).logits.float(), -1).cpu().numpy())
    P = np.concatenate(P)
    return metrics([x['label'] for x in DATA[split]], P.argmax(1), [x['ttype'] for x in DATA[split]]), P


def train_one(lr, beta, gamma, seed, with_test=True):
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(CFG['bert_dir'], num_labels=3).to(DEVICE)
    loader = DataLoader(DATA['train'], batch_size=HP['batch'], shuffle=True, collate_fn=collate)
    opt = AdamW(model.parameters(), lr=lr, eps=HP['adam_eps'], weight_decay=HP['weight_decay'])
    sch = get_linear_schedule_with_warmup(opt, num_warmup_steps=HP['warmup'], num_training_steps=HP['epochs'] * len(loader))
    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)
    w = cb_weights(COUNTS, beta)
    best, log, t0 = None, [], time.time()
    for ep in range(HP['epochs']):
        model.train()
        tot = 0.0
        for b in loader:
            b = {k: v.to(DEVICE) for k, v in b.items()}
            y = b.pop('labels')
            with torch.cuda.amp.autocast(enabled=USE_AMP):
                logits = model(**b).logits
            loss = cb_focal(logits, y, w, gamma)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), HP['max_grad_norm'])
            scaler.step(opt); scaler.update(); sch.step()
            tot += loss.item()
        dev_m, dev_P = evaluate(model, 'dev')
        rec = dict(epoch=ep + 1, train_loss=round(tot / len(loader), 5), dev=dev_m)
        msg = f'  epoch {ep + 1:2d}/{HP["epochs"]} | loss {tot / len(loader):.5f} | dev mF1 {dev_m["macro_f1"]:.2f}'
        if best is None or dev_m['macro_f1'] > best['dev']['macro_f1']:      # checkpoint dev Macro-F1 cao nhất
            best = dict(epoch=ep + 1, dev=dev_m, dev_P=dev_P)
            if with_test:                                                  # chấm test tại checkpoint đó
                best['test'], best['test_P'] = evaluate(model, 'test')
            msg += ' *'
        log.append(rec)
        el = time.time() - t0
        print(msg + f' | {el / 60:.1f} phút, còn ~{el / (ep + 1) * (HP["epochs"] - ep - 1) / 60:.0f} phút', flush=True)
    del model, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best, log


TAG = f'{CFG["lang"]}_seed{SEED}'
L = CFG['labels']

# ---------------- (4) Chạy: 1 seed, siêu tham số cố định ----------------
best, log = train_one(LR, BETA, GAMMA, SEED, with_test=True)
t = best['test']
fmt2 = lambda v: '-' if v is None else f'{v:.2f}'
print('\n' + '=' * 100)
print(f'STANCEOSAURUS BASELINE | {DATASET} | seed {SEED} | lr={LR:g} beta={BETA} gamma={GAMMA} | '
      f'epoch chọn theo dev: {best["epoch"]} (dev mF1 {best["dev"]["macro_f1"]:.2f})')
print(f'TEST  {L[0]} {t["per_class"][0]:.2f} | {L[1]} {t["per_class"][1]:.2f} | {L[2]} {t["per_class"][2]:.2f} | '
      f'Macro-F1 {t["macro_f1"]:.2f} | Acc {t["acc"]:.2f}' +
      (f' | Noun {fmt2(t["noun"])} | Claim {fmt2(t["claim"])}' if CFG['lang'] == 'zh' else ''))
print('=' * 100)

def rows_of(split, P):
    return [dict(idx=x['idx'], id=x['id'], target=x['target'], ttype=x['ttype'], label=x['label'],
                 P=[round(float(p), 6) for p in P[i]]) for i, x in enumerate(DATA[split])]

dump = dict(lang=CFG['lang'], model='Stanceosaurus-baseline', loss=f'cbfoc(b={BETA},g={GAMMA})', lr=LR, rep='-',
            amp=USE_AMP, smoke=SMOKE, seed=SEED, hp=HP, best_epoch=best['epoch'], best_dev=best['dev'],
            best_test=best['test'], log=log, dev=rows_of('dev', best['dev_P']), test=rows_of('test', best['test_P']))
fn = f'stbase_dump_{TAG}.json' if not SMOKE else f'smoke_stbase_dump_{TAG}.json'
json.dump(dump, open(fn, 'w', encoding='utf-8'), ensure_ascii=False)
print('[STBASE] đã ghi', fn, '-> tải về results/stbase_dump/')
