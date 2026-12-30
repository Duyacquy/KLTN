# ==============================================================================
# G4 — MỖI CÂU LÀ MỘT CHỦ ĐỀ. Thiết kế + tiêu chí chốt trước: docs/G4_CAU_LAM_CHU_DE.txt.
# Một mạng ĐỌC CHUNG [chủ đề | bài cha] + bài -> ủng hộ / phản đối / trung lập (cùng PLM với baseline). Hai nhánh, CÙNG lô, CÙNG số bước, CÙNG seed:
#   goc : chỉ học trên chủ đề thật                                                              (đối chứng)
#   cau : như trên, thêm: ô chủ đề được thay bằng một CÂU CÓ LẬP TRƯỜNG khác trong cùng cây; nhãn suy từ nhãn train:
#         cùng phe -> ủng hộ, khác phe -> phản đối, bài trung lập -> trung lập. Một nửa số lần thêm chữ phủ định trước câu đó và đảo nhãn.
# Không dữ liệu ngoài. Dev chọn epoch (patience 3) theo Macro-F1 trên chủ đề THẬT, như mọi mạng khác. KHÔNG đọc file test.
# ==============================================================================
import os, zipfile
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from sklearn.metrics import f1_score, roc_auc_score
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
transformers.logging.set_verbosity_error()

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SMOKE = globals().get('SMOKE', False)                      # chạy thử nhỏ trên CPU
OUT = globals().get('OUT', '.')
GIO = globals().get('GIO', 11)                             # tự dừng trước giờ này để kịp ra file zip
ARMS = ['goc', 'cau']
CFG = dict(CFG_ALL[DATASET], bs=16, bs_eval=64, lr_new=1e-4, patience=3, epochs={'zscsd': 8, 'stance': 10}[DATASET], ct_cau={'zscsd': 80, 'stance': 110}[DATASET])
if SMOKE:
    CFG.update(epochs=2, max_len=48, bs=6, bs_eval=16)
ZH = CFG['lang'] == 'zh'

# ---------------- (1) Dữ liệu: train + dev. Cùng cách chọn phát biểu, cùng 5 phần với bậc thang và giải pháp 2 ----------------
TRAIN = add_names(pick_phrasing(load_split(DATASET, 'train')), 'train', DATASET)
DEV = add_names(load_split(DATASET, 'dev'), 'dev', DATASET)
FOLD = make_folds(TRAIN); assert not {e['target'] for e in TRAIN} & {e['target'] for e in DEV}
if SMOKE:
    def shrink(ex, topics, n):
        c, out = collections.Counter(), []
        for e in ex:
            if e['target'] in topics and c[e['target']] < n:
                c[e['target']] += 1; out.append(e)
        return out
    TRAIN = shrink(TRAIN, {t for k in range(N_FOLDS) for t in [t for t in sorted(FOLD) if FOLD[t] == k][:2]}, 10)
    DEV = shrink(DEV, set(list(dict.fromkeys(e['target'] for e in DEV))[:3]), 20)
ND = {'train': list(build_nodes(TRAIN, 'train').values()), 'dev': list(build_nodes(DEV, 'dev').values())}
stance_by = lambda nodes: {t: [n for n in nodes if n['target'] == t and n['y'] in (0, 1)] for t in dict.fromkeys(n['target'] for n in nodes)}
phu_dinh = lambda s: ('反对：' if ZH else 'It is not true that: ') + s


def item(n, a=None, dao=False):
    """a = None: chủ đề thật. a = chuỗi: câu đóng vai chủ đề. dao: thêm chữ phủ định phía trước."""
    t, ct = (n['target'], CFG['chars'][0]) if a is None else (a, CFG['ct_cau'])
    e = dict(target=(phu_dinh(t[:ct]) if dao else t[:ct]), parent=n['sents'][-2] if len(n['sents']) > 1 else '')
    return text_a(e, dict(CFG, chars=(ct + 30,) + tuple(CFG['chars'][1:]))), n['sents'][-1][:CFG['chars'][2]]


def nhan_cau(b, a, dao):
    """Nhãn của bài b đối với câu a (a có lập trường, cùng cây)."""
    y = 2 if b['y'] == 2 else int(b['y'] != a['y'])
    return y if y == 2 or not dao else 1 - y


def lo_cau(batch, pool, rng):
    """Mỗi bài trong lô được ghép với 1 câu có lập trường khác chữ, bốc ngẫu nhiên trong cùng cây."""
    X, Y = [], []
    for b in batch:
        c = [a for a in pool.get(b['target'], []) if a['sents'][-1] != b['sents'][-1]]
        if c:
            a, dao = c[rng.integers(len(c))], bool(rng.random() < 0.5); X.append(item(b, a['sents'][-1], dao)); Y.append(nhan_cau(b, a, dao))
    return X, Y


# ---------------- (2) Mạng ----------------
tok = AutoTokenizer.from_pretrained(CFG['model'], use_fast=ZH)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.plm = AutoModel.from_pretrained(CFG['model'])
        if SMOKE:
            self.plm.encoder.layer = self.plm.encoder.layer[:1]
        self.drop, self.head = nn.Dropout(0.1), nn.Linear(self.plm.config.hidden_size, 3)

    def forward(self, X):
        enc = tok([x[0] for x in X], [x[1] for x in X], truncation='longest_first', max_length=CFG['max_len'], padding=True, return_tensors='pt').to(DEVICE)
        if self.plm.config.type_vocab_size <= 1:
            enc.pop('token_type_ids', None)
        with torch.autocast('cuda', enabled=DEVICE == 'cuda'):
            h = self.plm(**enc).last_hidden_state[:, 0]
        return self.head(self.drop(h.float()))


@torch.no_grad()
def predict(model, X):
    model.eval(); o = np.zeros((len(X), 3)); ix = sorted(range(len(X)), key=lambda i: len(X[i][0]) + len(X[i][1]))
    for b in range(0, len(ix), CFG['bs_eval']):
        j = ix[b:b + CFG['bs_eval']]; o[j] = model([X[i] for i in j]).float().cpu().numpy()
    return o


# ---------------- (3) Điểm ----------------
def auc(y, s):
    y = np.asarray(y, bool); return 100 * roc_auc_score(y, s) if len(y) and 0 < y.mean() < 1 else 50.0


def diem(nodes, o):
    """3L = Macro-F1; phe = AUC ủng hộ / phản đối trên bài có lập trường; LT = AUC có lập trường; cd = số chủ đề đúng hướng."""
    m = np.array([n['y'] is not None for n in nodes]); y = np.array([n['y'] for n in nodes if n['y'] is not None]); q = o[m]; s = y < 2; g = q[:, 0] - q[:, 1]
    h = topic_hits(g, [dict(target=n['target'], y=n['y']) for n in nodes if n['y'] is not None])
    return {'3L': 100 * f1_score(y, q.argmax(1), average='macro', labels=[0, 1, 2], zero_division=0), 'phe': auc(y[s] == 0, g[s]), 'LT': auc(s, np.logaddexp(q[:, 0], q[:, 1]) - q[:, 2]), 'cd': sum(h.values()), 'n_cd': len(h)}


r5 = lambda v: [round(float(x), 5) for x in v]


def do_het(model, nodes):
    """Mọi thứ cần để phân tích trên máy mà không phải chạy lại. Mỗi dòng ứng với một nút; idx = các bài gốc của nút."""
    pool, rng = stance_by(nodes), np.random.default_rng(5); cap = []
    for i, b in enumerate(nodes):                          # một cặp cố định cho mỗi bài có lập trường: đọc được "đồng ý hay không" ở cây LẠ không?
        c = [a for a in pool[b['target']] if a['sents'][-1] != b['sents'][-1]] if b['y'] in (0, 1) else []
        if c:
            cap.append((i, c[rng.integers(len(c))]))
    con = [i for i, n in enumerate(nodes) if len(n['sents']) > 1]; O = {'chu_de': predict(model, [item(n) for n in nodes]), 'chu_de_dao': predict(model, [item(n, None, True) for n in nodes])}
    oc, op = predict(model, [item(nodes[i], a['sents'][-1]) for i, a in cap]), predict(model, [item(nodes[i], nodes[i]['sents'][-2]) for i in con])
    d = diem(nodes, O['chu_de']); d['cap'] = auc([nodes[i]['y'] == a['y'] for i, a in cap], oc[:, 0] - oc[:, 1])
    p = [(j, i) for j, i in enumerate(con) if nodes[i]['pair'] is not None]; d['cha_con'] = auc([nodes[i]['pair'] == 0 for _, i in p], np.array([op[j, 0] - op[j, 1] for j, _ in p]))
    return d, dict(idx=[n['idx'] for n in nodes], y=[n['y'] for n in nodes], **{k: [r5(x) for x in v] for k, v in O.items()},
                   cap=[[nodes[i]['idx'][0], a['idx'][0], int(nodes[i]['y'] == a['y'])] + r5(x) for (i, a), x in zip(cap, oc)], cha=[[nodes[i]['idx'][0]] + r5(x) for i, x in zip(con, op)])


# ---------------- (4) Huấn luyện một mạng ----------------
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def train_one(arm, k, seed):
    """k = 0..4: học 4 phần, chấm phần k. k = -1: học toàn bộ train (chỉ chấm dev)."""
    tr = [n for n in ND['train'] if k < 0 or FOLD[n['target']] != k]; held = [n for n in ND['train'] if k >= 0 and FOLD[n['target']] == k]
    assert not {n['target'] for n in tr} & {n['target'] for n in held}
    pool = stance_by(tr); tr = [n for n in tr if n['y'] is not None]; bs = CFG['bs']; per = (len(tr) + bs - 1) // bs; steps = per * CFG['epochs']
    set_seed(seed); model = Net().to(DEVICE); new = list(model.head.parameters())
    opt = torch.optim.AdamW([{'params': model.plm.parameters(), 'lr': CFG['lr']}, {'params': new, 'lr': CFG['lr_new']}], weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps); scaler = torch.cuda.amp.GradScaler(enabled=DEVICE == 'cuda')
    p = np.bincount([n['y'] for n in tr], minlength=3) / len(tr); H = float(-(p[p > 0] * np.log(p[p > 0])).sum()); Xd = [item(n) for n in ND['dev']]; best, log, t0 = None, [], time.time()
    for ep in range(CFG['epochs']):
        model.train(); order, rng, tot = np.random.default_rng([seed, ep]).permutation(len(tr)), np.random.default_rng([seed, ep, 9]), np.zeros(2)
        for b in range(0, len(tr), bs):
            batch = [tr[i] for i in order[b:b + bs]]; parts = [([item(n) for n in batch], [n['y'] for n in batch])] + ([lo_cau(batch, pool, rng)] if arm == 'cau' else [])
            opt.zero_grad()
            for j, (X, Y) in enumerate(parts):             # loss = trung bình hai phần; tính lần lượt cho đỡ tốn bộ nhớ
                if X:
                    l = F.cross_entropy(model(X), torch.tensor(Y, device=DEVICE)); scaler.scale(l / len(parts)).backward(); tot[j] += l.item()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
        s = diem(ND['dev'], predict(model, Xd)); log.append(dict(epoch=ep + 1, loss=round(tot[0] / per, 4), loss_cau=round(tot[1] / per, 4), **{q: round(float(v), 2) for q, v in s.items()})); up = best is None or s['3L'] > best['3L']
        if up:
            best = {'3L': s['3L'], 'epoch': ep + 1, 'sd': {n: v.detach().cpu().clone() for n, v in model.state_dict().items()}}
        print(f"  [{arm} phần {k} seed {seed}] epoch {ep + 1}: loss {tot[0] / per:.3f}" + (f" / câu {tot[1] / per:.3f}" if arm == 'cau' else '') + f" | dev F1 {s['3L']:.2f}{'*' if up else ''} phe {s['phe']:.1f} LT {s['LT']:.1f} đúng hướng {s['cd']}/{s['n_cd']} ({time.time() - t0:.0f}s)", flush=True)
        if ep + 1 - best['epoch'] >= CFG['patience']:
            break
    model.load_state_dict(best['sd']); res = dict(dataset=DATASET, arm=arm, fold=k, seed=seed, smoke=SMOKE, epoch=best['epoch'], max_epochs=CFG['epochs'], hoc=sorted({n['target'] for n in tr}), log=log, sap=bool(min(e['loss'] for e in log) > 0.97 * H), diem={}, out={})
    for sp, nodes in (('held', held), ('dev', ND['dev'])):
        if nodes:
            res['diem'][sp], res['out'][sp] = do_het(model, nodes)
    del model, opt, best
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    return res


# ---------------- (5) Chạy hết: lưu sau mỗi mạng, bỏ qua phần đã có, tự dừng trước khi hết giờ ----------------
def have(name):
    if os.path.exists(os.path.join(OUT, name)):
        return True
    for f in sorted(glob.glob(f'/kaggle/input/**/{name}', recursive=True)):
        d = json.load(open(f, encoding='utf-8'))
        if not d.get('smoke'):
            json.dump(d, open(os.path.join(OUT, name), 'w', encoding='utf-8')); return True
    return False


VONG = [(k, 0) for k in range(N_FOLDS)] + [(-1, s) for s in (42, 1234, 2025)] + [(k, v) for v in (1, 2) for k in range(N_FOLDS)]      # xếp theo mức quan trọng; hai nhánh luôn đi cặp
VONG = globals().get('CHI_CHAY') or VONG; JOBS = [(arm, k, v) for k, v in VONG for arm in ARMS]; KEEP, T_RUN, xong = [], [], 0
for i, (arm, k, v) in enumerate(JOBS):
    ten = f'{arm}_day_du_s{v}' if k < 0 else f'{arm}_{k}_v{v}'; goc = v if k < 0 else CFG['seed'] + k + 100 * v; du = False
    for lan, them in (('', 0), ('_lai', 1000)):
        f = f'g4_{DATASET}_{ten}{lan}.json'
        if have(f):
            print(f'[G4] {ten}{lan}: đã có file, bỏ qua')
        else:
            if T_RUN and time.time() - T0 + 1.3 * max(T_RUN) > GIO * 3600:
                print(f'[G4] sắp hết {GIO} giờ, dừng trước {ten}{lan}'); break
            t0 = time.time(); res = train_one(arm, k, goc + them); json.dump(res, open(os.path.join(OUT, f), 'w', encoding='utf-8')); T_RUN.append(time.time() - t0); left = len(JOBS) - i - 1
            print(f'[G4] xong {ten}{lan} ({i + 1}/{len(JOBS)}) trong {T_RUN[-1] / 60:.1f} phút | còn {left} mạng, khoảng {left * np.mean(T_RUN) / 3600:.1f} giờ nữa', flush=True)
        KEEP.append(f); sap = json.load(open(os.path.join(OUT, f), encoding='utf-8'))['sap']
        if not sap:
            du = True; break
        print(f'[G4] {ten}{lan} BỊ SẬP (loss gần như không giảm)' + (' -> chạy lại 1 lần với seed + 1000' if not lan else ' LẦN NỮA, giữ cả hai file')); du = lan == '_lai'
    if not du:
        break
    xong += 1

zf = os.path.join(OUT, f'g4_{DATASET}_cau.zip')
with zipfile.ZipFile(zf, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in KEEP:
        z.write(os.path.join(OUT, f), f)
print('\n' + '=' * 118)
print(f'G4 ({DATASET}) — TB các mạng đã chạy, chỉ để xem nhanh. Không có số test. Kết luận theo tiêu chí ở docs/G4_CAU_LAM_CHU_DE.txt')
print(f"{'nhánh':<6}{'chấm trên':<34}{'số mạng':>8}{'Macro-F1':>10}{'AUC phe':>9}{'AUC có LT':>11}{'đúng hướng':>13}{'cặp câu lạ':>12}{'cha-con':>9}")
D = [json.load(open(os.path.join(OUT, f), encoding='utf-8')) for f in KEEP]
for sp, ten, dk in (('held', 'chủ đề train bị giữ lại', lambda d: d['fold'] >= 0), ('dev', 'dev, mạng học 4/5 train', lambda d: d['fold'] >= 0), ('dev', 'dev, mạng học toàn bộ train', lambda d: d['fold'] < 0)):
    for arm in ARMS:
        r = [d['diem'][sp] for d in D if d['arm'] == arm and dk(d) and not d['sap']]
        if r:
            a = lambda q: np.mean([x[q] for x in r]); print(f"{arm:<6}{ten:<34}{len(r):>8}{a('3L'):>10.2f}{a('phe'):>9.1f}{a('LT'):>11.1f}{100 * sum(x['cd'] for x in r) / max(1, sum(x['n_cd'] for x in r)):>12.1f}%{a('cap'):>12.1f}{a('cha_con'):>9.1f}")
print('=' * 118)
print(f'ĐỦ {xong} mạng.' if xong == len(JOBS) else f'CHƯA ĐỦ, mới {xong}/{len(JOBS)} mạng (vẫn dùng được: các cặp quan trọng chạy trước). Muốn chạy nốt: tạo phiên mới, gắn Output này làm Input rồi chạy lại.')
print(f'TẢI VỀ (tab Output) đúng 1 file: {os.path.basename(zf)}')
