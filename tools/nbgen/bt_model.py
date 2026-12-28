# ==============================================================================
# BẬC THANG N0 - N3: HUẤN LUYỆN. Thiết kế + tiêu chí chốt trước: docs/BAC_THANG_THIET_KE.txt.
# 6 lần huấn luyện cho mỗi phần chia chéo (RUN):
#   N0   đọc riêng + trộn vector, 1 PLM, softmax 3 lớp                      -> mốc
#   N1E  đọc riêng + trộn vector, PLM riêng cho câu "có lập trường không?"  | N1 = N1E + N1D
#   N1D  đọc riêng + trộn vector, PLM riêng cho câu "nghiêng về đâu?"       |
#   N2D  = N1D + dạy trực tiếp quan hệ cùng / khác phe qua cổng ρ             N2 = N1E + N2D
#   N3E  đọc chung [chủ đề | cha | lượt cũ] + bài, câu "có lập trường không?" | N3 = N3E + N3D
#   N3D  đọc chung, hai đầu: hướng + quan hệ                                 |
# Mọi RUN nhận CÙNG các lô (cùng bài, cùng thứ tự), cùng số lượt tính loss, cùng seed.
# Mô hình phần k học 4 phần còn lại của TRAIN; chấm phần k (ngoài mẫu), dev, test. Dev chọn epoch (patience 3), mỗi câu hỏi một epoch.
# Notebook KHÔNG đọc nhãn test, KHÔNG in số nào trên test: dự đoán test ghi ra file riêng bt_test_*.json.
# N4, N5 không cần GPU: tools/bt_local.py.
# ==============================================================================
import os, time, zipfile
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from sklearn.metrics import f1_score, roc_auc_score
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
transformers.logging.set_verbosity_error()

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SMOKE = globals().get('SMOKE', False)                      # chạy thử nhỏ trên CPU
ALL_RUNS = ['N0', 'N1E', 'N1D', 'N2D', 'N3E', 'N3D']
PARTS = {'A': ['N0', 'N1E', 'N1D'], 'B': ['N2D', 'N3E', 'N3D']}
RUNS = globals().get('RUNS', PARTS[PART])
FOLDS = globals().get('FOLDS', list(range(N_FOLDS)))
OUT = globals().get('OUT', '.')
QUESTIONS = {'N0': ['3L'], 'N1E': ['E'], 'N3E': ['E'], 'N1D': ['O'], 'N2D': ['O', 'R'], 'N3D': ['O', 'R']}   # câu hỏi -> tự chọn epoch
CFG = dict(CFG_ALL[DATASET], bs=16, bs_eval=64, turns_eval=128, lr_new=1e-4, patience=3, epochs={'zscsd': 8, 'stance': 10}[DATASET],
           old={'zscsd': (50, 100), 'stance': (100, 200)}[DATASET])   # old = ký tự tối đa mỗi lượt cũ hơn cha, tổng các lượt cũ (như M1 v2)
assert set(RUNS) <= set(ALL_RUNS)
if SMOKE:
    CFG.update(epochs=2, max_len=48, bs=6, bs_eval=16, turns_eval=24)
ZH = CFG['lang'] == 'zh'


# ---------------- (1) Dữ liệu (hàm dựng nút, chuỗi lá: cell bt_data) ----------------
TRAIN = add_names(pick_phrasing(load_split(DATASET, 'train')), 'train', DATASET)
DEV = add_names(load_split(DATASET, 'dev'), 'dev', DATASET)
TEST = [dict(e, y=None) for e in add_names(load_split(DATASET, 'test'), 'test', DATASET)]        # bỏ nhãn test ngay từ đầu
FOLD = make_folds(TRAIN)
if SMOKE:                                                  # 2 chủ đề mỗi phần, 3 chủ đề dev / test, ít bài
    def shrink(ex, topics, n=10):
        c, out = collections.Counter(), []
        for e in ex:
            if e['target'] in topics and c[e['target']] < n:
                c[e['target']] += 1; out.append(e)
        return out
    TRAIN = shrink(TRAIN, {t for k in range(N_FOLDS) for t in [t for t in sorted(FOLD) if FOLD[t] == k][:2]})
    DEV, TEST = (shrink(ex, set(list(dict.fromkeys(e['target'] for e in ex))[:3]), 30) for ex in (DEV, TEST))


NODES = {'train': build_nodes(TRAIN, 'train'), 'dev': build_nodes(DEV, 'dev'), 'test': build_nodes(TEST, 'test')}


def fold_data(k):
    tr = {key: n for key, n in NODES['train'].items() if FOLD[key[0]] != k}
    held = {key: n for key, n in NODES['train'].items() if FOLD[key[0]] == k}
    assert not {a[0] for a in tr} & {a[0] for a in held}
    return tr, held


def make_batches(chains, nodes, bs, seed, epoch):
    """Lô = các chuỗi lá, gom tới khi đủ bs nút CÓ NHÃN. Chỉ phụ thuộc (dữ liệu, seed, epoch) -> mọi RUN nhận cùng các lô."""
    rng = np.random.default_rng(seed * 1000 + epoch); out, cur, n = [], [], 0
    for i in rng.permutation(len(chains)):
        m = sum(1 for key in chains[i]['own'] if key and nodes[key]['y'] is not None)
        if not m:
            continue
        cur.append(chains[i]); n += m
        if n >= bs:
            out.append(cur); cur, n = [], 0
    if cur:
        out.append(cur)
    return out


def n_steps(chains, nodes, bs, seed, epochs):
    return sum(len(make_batches(chains, nodes, bs, seed, ep)) for ep in range(epochs))


# ---------------- (2) Đầu vào ----------------
tok = AutoTokenizer.from_pretrained(CFG['model'], use_fast=ZH)


def text_sep(target):
    return f'话题：{target[:CFG["chars"][0]]}' if ZH else f'Topic: {target[:CFG["chars"][0]]}'


def text_joint(target, sents):
    """= 'ctx-all' của M1 v2: chủ đề | bài cha | các lượt cũ hơn (MỚI -> CŨ ở cuối, nên bị cắt thì mất lượt cũ nhất trước)."""
    e = dict(target=target, parent=sents[-2] if len(sents) > 1 else '')
    a, left, parts = text_a(e, CFG), CFG['old'][1], []
    for t in reversed(sents[:-2]):
        if left <= 0:
            break
        parts.append(t[:min(CFG['old'][0], left)]); left -= len(parts[-1])
    return a + (('｜更早：' if ZH else ' | Earlier: ') + ' ‖ '.join(parts) if parts else '')


def encode(A, B):
    enc = tok(A, [b[:CFG['chars'][2]] for b in B], truncation='longest_first', max_length=CFG['max_len'], padding=True, return_tensors='pt')
    return {k: v.to(DEVICE) for k, v in enc.items()}


def is_cut(key):                                           # đọc chung có bị cắt vì quá dài không (rủi ro R2 của thiết kế)
    return int(len(tok(text_joint(key[0], key[1]), key[1][-1][:CFG['chars'][2]])['input_ids']) > CFG['max_len'])


# ---------------- (3) Mô hình ----------------
class PLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(CFG['model'])
        if SMOKE and SMOKE != 'day_du':                    # chạy thử: giữ 1 lớp cho nhanh
            self.enc.encoder.layer = self.enc.encoder.layer[:1]
        self.drop = nn.Dropout(0.1)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kw = dict(input_ids=input_ids, attention_mask=attention_mask)
        if token_type_ids is not None and self.enc.config.type_vocab_size > 1:
            kw['token_type_ids'] = token_type_ids
        return self.drop(self.enc(**kw).last_hidden_state[:, 0])


def mlp(i):
    return nn.Sequential(nn.Linear(i, 128), nn.GELU(), nn.Linear(128, 1))


class SepModel(nn.Module):
    """ĐỌC RIÊNG rồi TRỘN: s_j = LN(h_j + ρ_j·U s_{j-1} + κ_j·V s_{lượt trước của chính người đó}),
       ρ_j = 1 − 2σ(r_j) ∈ (−1, 1) = cổng quan hệ có dấu; σ(r_j) đọc là xác suất KHÁC phe với bài cha.
       N0, N1: r_j chỉ học qua loss cuối. N2: r_j được dạy bằng nhãn cặp. Kiến trúc và số tham số giống hệt nhau."""
    def __init__(self, n_out):
        super().__init__()
        self.plm = PLM(); H = self.plm.enc.config.hidden_size
        self.rel, self.spk = mlp(3 * H), mlp(2 * H)
        self.U, self.V, self.norm, self.drop = nn.Linear(H, H), nn.Linear(H, H), nn.LayerNorm(H), nn.Dropout(0.1)
        self.head = nn.Linear(H, n_out)

    def forward(self, chains):
        A, B, ci, pi, prev = [], [], [], [], []
        L = max(len(c['sents']) for c in chains)
        for b, c in enumerate(chains):
            for j, s in enumerate(c['sents']):
                A.append(text_sep(c['target'])); B.append(s); ci.append(b); pi.append(j)
            u = c['names']; last = [next((q for q in range(j - 1, -1, -1) if u[q] == u[j]), -1) for j in range(len(u))]
            prev.append(last + [-1] * (L - len(last)))
        with torch.autocast('cuda', enabled=DEVICE == 'cuda'):
            h = self.plm(**encode(A, B))
        h = h.float(); X = h.new_zeros(len(chains), L, h.size(-1)); X[ci, pi] = h
        prev = torch.tensor(prev, device=h.device); rows = torch.arange(len(chains), device=h.device)
        S, Rl = [self.norm(X[:, 0])], [h.new_zeros(len(chains))]
        for j in range(1, L):
            hp, hj = X[:, j - 1], X[:, j]
            r = self.rel(torch.cat([hp, hj, hp * hj], -1)).squeeze(-1); rho = 1 - 2 * torch.sigmoid(r)
            has = (prev[:, j] >= 0).float()[:, None]; q = prev[:, j].clamp_min(0)
            kap = torch.sigmoid(self.spk(torch.cat([X[rows, q], hj], -1))) * has
            sp = torch.stack(S, 1)[rows, q]
            S.append(self.norm(hj + rho[:, None] * self.U(S[-1]) + kap * self.V(sp))); Rl.append(r)
        out, Rl = self.head(self.drop(torch.stack(S, 1))), torch.stack(Rl, 1)
        pick = [(b, j) for b, c in enumerate(chains) for j, k in enumerate(c['own']) if k]
        b, j = map(list, zip(*pick))
        return out[b, j], Rl[b, j]                                        # theo đúng thứ tự keys_of(chains)


class JointModel(nn.Module):
    """ĐỌC CHUNG: [CLS] của (chủ đề | cha | lượt cũ ; bài). Không trộn vector. Đầu 1 = câu hỏi chính, đầu 2 = quan hệ với bài cha."""
    def __init__(self, n_out):
        super().__init__()
        self.plm = PLM(); H = self.plm.enc.config.hidden_size
        self.head, self.rel = nn.Linear(H, n_out), nn.Linear(H, 1)

    def forward(self, chains):
        ks = keys_of(chains)
        with torch.autocast('cuda', enabled=DEVICE == 'cuda'):
            h = self.plm(**encode([text_joint(k[0], k[1]) for k in ks], [k[1][-1] for k in ks]))
        h = h.float()
        return self.head(h), self.rel(h).squeeze(-1)


def keys_of(chains):
    return [k for c in chains for k in c['own'] if k]


def build(run):
    return (JointModel if run[:2] == 'N3' else SepModel)(3 if run == 'N0' else 1).to(DEVICE)


# ---------------- (4) Loss và điểm dev ----------------
def loss_fn(run, out, r, nodes, ks):
    """Mỗi số hạng = TB trên các nút có nhãn của câu hỏi đó trong lô. Không trọng số lớp, mọi số hạng hệ số 1."""
    ys = [nodes[k]['y'] for k in ks]; ix = [i for i, v in enumerate(ys) if v is not None]; fa = [i for i in ix if ys[i] < 2]
    pr = [i for i in ix if nodes[ks[i]]['pair'] is not None]; T = lambda v, d=torch.float: torch.tensor(v, dtype=d, device=out.device)
    if run == 'N0':
        return F.cross_entropy(out[ix], T([ys[i] for i in ix], torch.long))
    if run[2] == 'E':
        return F.binary_cross_entropy_with_logits(out[ix, 0], T([float(ys[i] < 2) for i in ix]))
    loss = out.sum() * 0 + r.sum() * 0
    if fa:
        loss = loss + F.binary_cross_entropy_with_logits(out[fa, 0], T([float(ys[i] == 0) for i in fa]))
    if run in ('N2D', 'N3D') and pr:
        loss = loss + F.binary_cross_entropy_with_logits(r[pr], T([float(nodes[ks[i]]['pair']) for i in pr]))
    return loss


@torch.no_grad()
def predict(model, chains):
    """-> {nút: (đầu ra, r)}"""
    model.eval(); res, cur, n = {}, [], 0
    joint = isinstance(model, JointModel); size = lambda c: sum(1 for k in c['own'] if k) if joint else len(c['sents'])
    lim = CFG['bs_eval'] if joint else CFG['turns_eval']

    def flush(cs):
        o, r = model(cs)
        for k, a, b in zip(keys_of(cs), o.float().cpu().numpy(), r.float().cpu().numpy()):
            res[k] = (a, float(b))
    for c in sorted(chains, key=lambda c: (len(c['sents']), max(map(len, c['sents'])))):
        if not any(c['own']):
            continue
        if cur and n + size(c) > lim:
            flush(cur); cur, n = [], 0
        cur.append(c); n += size(c)
    if cur:
        flush(cur)
    return res


def auc(y, s):
    y = np.asarray(y); return 100 * roc_auc_score(y, s) if 0 < y.mean() < 1 else 50.0


def dev_scores(run, pred):
    ks = [k for k, n in NODES['dev'].items() if n['y'] is not None]; y = np.array([NODES['dev'][k]['y'] for k in ks])
    o, r = np.array([pred[k][0] for k in ks]), np.array([pred[k][1] for k in ks]); s = {}
    if run == 'N0':
        s['3L'] = 100 * f1_score(y, o.argmax(1), average='macro', labels=[0, 1, 2], zero_division=0)
    elif run[2] == 'E':
        s['E'] = auc(y < 2, o[:, 0])
    else:
        t = np.unique([k[0] for k in ks], return_inverse=True)[1]; g = o[:, 0] - (np.bincount(t, o[:, 0]) / np.bincount(t))[t]; fa = y < 2
        s['O'] = auc(y[fa] == 0, g[fa])
        if 'R' in QUESTIONS[run]:
            p = [i for i, k in enumerate(ks) if NODES['dev'][k]['pair'] is not None]; s['R'] = auc([NODES['dev'][ks[i]]['pair'] for i in p], r[p])
    return s


# ---------------- (5) Huấn luyện một RUN trên một phần ----------------
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


CH = {sp: leaf_chains(NODES[sp]) for sp in ('dev', 'test')}
r5 = lambda v: [round(float(x), 5) for x in np.ravel(v)]


def flat(pred, nodes):
    """Trả về theo từng BÀI (idx gốc), không theo nút."""
    rows = sorted((i, k) for k, n in nodes.items() for i in n['idx'])
    return dict(idx=[i for i, _ in rows], out=[r5(pred[k][0]) for _, k in rows], r=[round(pred[k][1], 5) for _, k in rows])


def train_run(run, k):
    seed = CFG['seed'] + k; tr, held = fold_data(k); ctr, che = leaf_chains(tr), leaf_chains(held)
    set_seed(seed); model = build(run); steps = n_steps(ctr, tr, CFG['bs'], seed, CFG['epochs'])
    new = [p for n, p in model.named_parameters() if not n.startswith('plm.')]
    opt = torch.optim.AdamW([{'params': model.plm.parameters(), 'lr': CFG['lr']}, {'params': new, 'lr': CFG['lr_new']}], weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps); scaler = torch.cuda.amp.GradScaler(enabled=DEVICE == 'cuda')
    best, log, t0 = {}, [], time.time()
    for ep in range(CFG['epochs']):
        model.train(); tot, bs_ = 0.0, make_batches(ctr, tr, CFG['bs'], seed, ep)
        for cs in bs_:
            out, r = model(cs); loss = loss_fn(run, out, r, tr, keys_of(cs))
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step(); tot += loss.item()
        pd_ = predict(model, CH['dev']); s = dev_scores(run, pd_); log.append(dict(epoch=ep + 1, loss=round(tot / len(bs_), 4), **{q: round(v, 2) for q, v in s.items()}))
        up = [q for q in s if q not in best or s[q] > best[q]['score']]
        if up:                                             # câu hỏi nào tăng thì giữ trọng số epoch này cho câu hỏi đó (dùng chung 1 bản sao)
            sd = {n: v.detach().cpu().clone() for n, v in model.state_dict().items()}
            for q in up:
                best[q] = dict(score=s[q], epoch=ep + 1, sd=sd, dev=pd_)
        print(f'  [{run} phần {k} seed {seed}] epoch {ep + 1}: loss {tot / len(bs_):.3f} | dev ' + ' '.join(f'{q} {v:.2f}{"*" if q in up else ""}' for q, v in s.items()) + f' ({time.time() - t0:.0f}s)')
        if ep + 1 - max(b['epoch'] for b in best.values()) >= CFG['patience']:
            break
    res = dict(dataset=DATASET, run=run, fold=k, seed=seed, smoke=SMOKE, max_epochs=CFG['epochs'], patience=CFG['patience'], log=log, q={})
    tst = dict(dataset=DATASET, run=run, fold=k, smoke=SMOKE, q={}); done = {}
    for q, b in best.items():
        if b['epoch'] not in done:
            model.load_state_dict(b['sd']); done[b['epoch']] = (flat(predict(model, che), held), flat(predict(model, CH['test']), NODES['test']))
        res['q'][q] = dict(epoch=b['epoch'], score=round(b['score'], 3), held=done[b['epoch']][0], dev=flat(b['dev'], NODES['dev'])); tst['q'][q] = dict(epoch=b['epoch'], test=done[b['epoch']][1])
    if run == 'N3E':
        res['cut'] = {sp: {str(i): c for key, n in nd.items() for c in [is_cut(key)] for i in n['idx']} for sp, nd in (('held', held), ('dev', NODES['dev']))}
    del model, opt, best
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    return res, tst


# ---------------- (6) Chạy hết, lưu sau mỗi lần, bỏ qua phần đã có ----------------
def have(name):
    """File đã có trong thư mục chạy, hoặc trong Output cũ gắn làm Input -> chép về và bỏ qua."""
    if os.path.exists(os.path.join(OUT, name)):
        return True
    for f in sorted(glob.glob(f'/kaggle/input/**/{name}', recursive=True)):
        d = json.load(open(f, encoding='utf-8'))
        if not d.get('smoke'):
            json.dump(d, open(os.path.join(OUT, name), 'w', encoding='utf-8')); return True
    return False


JOBS = [(run, k) for k in FOLDS for run in RUNS]; T_RUN = []
for n_done, (run, k) in enumerate(JOBS):
    a, b = f'bt_{DATASET}_{run}_{k}.json', f'bt_test_{DATASET}_{run}_{k}.json'
    if have(a) and have(b):
        print(f'[BT] {run} phần {k}: đã có file, bỏ qua'); continue
    t0 = time.time(); res, tst = train_run(run, k)
    json.dump(tst, open(os.path.join(OUT, b), 'w', encoding='utf-8')); json.dump(res, open(os.path.join(OUT, a), 'w', encoding='utf-8'))
    T_RUN.append(time.time() - t0); left = len(JOBS) - n_done - 1
    print(f'[BT] xong {run} phần {k} ({n_done + 1}/{len(JOBS)}) trong {T_RUN[-1] / 60:.1f} phút | còn {left} lần, khoảng {left * np.mean(T_RUN) / 3600:.1f} giờ nữa')

zf = os.path.join(OUT, f'bt_{DATASET}_{"".join(k for k, v in PARTS.items() if v == RUNS) or "rieng"}.zip')
with zipfile.ZipFile(zf, 'w', zipfile.ZIP_DEFLATED) as z:
    for run, k in JOBS:
        for f in (f'bt_{DATASET}_{run}_{k}.json', f'bt_test_{DATASET}_{run}_{k}.json'):
            z.write(os.path.join(OUT, f), f)
print('\n' + '=' * 100)
print(f'BẬC THANG ({DATASET}) — epoch được chọn và điểm DEV của từng câu hỏi. Không có số test. Chấm N0 - N5: python -X utf8 tools/bt_local.py')
print('=' * 100)
for run in RUNS:
    rs = [json.load(open(os.path.join(OUT, f'bt_{DATASET}_{run}_{k}.json'), encoding='utf-8')) for k in FOLDS]
    for q in QUESTIONS[run]:
        v = [r['q'][q]['score'] for r in rs]; print(f'{run:<4} {q:<3} dev {np.mean(v):6.2f} ± {np.std(v):4.2f} | epoch {[r["q"][q]["epoch"] for r in rs]} / tối đa {CFG["epochs"]}')
print('=' * 100)
print(f'TẢI VỀ (tab Output) đúng 1 file: {os.path.basename(zf)}  -> để nguyên file .zip vào results/bt_dump/')
