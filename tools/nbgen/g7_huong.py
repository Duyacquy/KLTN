# ==============================================================================
# G7 — CÂU NÀY KHEN HAY CHÊ SỰ VIỆC GỐC? Thiết kế + tiêu chí chốt trước: docs/G7_DINH_HUONG_THEO_PHE.txt.
# Một mạng CHỈ ĐỌC BÀI ĐĂNG (không đọc tên chủ đề, không đọc bài cha) -> 1 điểm. Cùng PLM với baseline, không dữ liệu ngoài.
# Hai nhánh, cùng bài, cùng thứ tự, cùng seed, CHỈ KHÁC NHÃN:
#   cung_chieu : 1 = khen sự việc gốc, 0 = chê. Nhãn = nhãn thật, ĐẢO LẠI nếu tên chủ đề có số lẻ chữ phủ định ("反对X" -> hỏi về X).
#   nhu_cu     : 1 = ủng hộ chủ đề như đã viết, 0 = phản đối                                                                        (đối chứng)
# Chỉ học bài có lập trường. Mỗi (chủ đề, phía) có tổng trọng số gần như nhau, để mạng không học thuộc vài chủ đề lớn.
# Số epoch CỐ ĐỊNH (3), lấy epoch cuối. KHÔNG dùng dev để chọn bất cứ thứ gì, nên dev ở đây còn là tập kiểm. KHÔNG đọc file test.
# ==============================================================================
import os, re, zipfile
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
transformers.logging.set_verbosity_error()

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SMOKE = globals().get('SMOKE', False)                      # chạy thử nhỏ trên CPU
OUT = globals().get('OUT', '.')
GIO = globals().get('GIO', 11)                             # tự dừng trước giờ này để kịp ra file zip
ARMS = ['cung_chieu', 'nhu_cu']
CFG = dict(CFG_ALL[DATASET], bs=16, bs_eval=128, lr_new=1e-4, epochs=3)
if SMOKE:
    CFG.update(epochs=2, max_len=48, bs=6, bs_eval=16)
ZH = CFG['lang'] == 'zh'
# Danh sách ĐÓNG BĂNG: chỉ gồm chữ có trong tên chủ đề TRAIN. Không sửa sau khi đã chạy.
PHU_DINH = {'zscsd': r'不|没|反对|反感|讨厌|排斥|禁止|取消|消除|无用', 'stance': r'\b(?:not|fake|false|suspended|banned|refuses|stops)\b'}[DATASET]
lat = lambda t: len(re.findall(PHU_DINH, t, re.I)) % 2 == 1        # True: chủ đề viết ở dạng phủ định -> lật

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
    TRAIN = shrink(TRAIN, {t for k in range(N_FOLDS) for t in [t for t in sorted(FOLD) if FOLD[t] == k][:3]}, 14)
    DEV = shrink(DEV, set(list(dict.fromkeys(e['target'] for e in DEV))[:4]), 20)
ND = {'train': list(build_nodes(TRAIN, 'train').values()), 'dev': list(build_nodes(DEV, 'dev').values())}
chu = lambda n: n['sents'][-1][:CFG['chars'][2]]           # đầu vào DUY NHẤT của mạng
nhan = lambda n, arm: int((n['y'] == 0) != (arm == 'cung_chieu' and lat(n['target'])))
for sp in ('train', 'dev'):
    ts = {n['target'] for n in ND[sp]}; print(f'[G7] {sp}: {len(ts)} chủ đề, {sum(map(lat, ts))} chủ đề viết ở dạng phủ định')


def trong_so(tr):
    """1 / số bài của (chủ đề, phía), chặn ở 5 bài; TB = 1. Hai nhánh có cùng trọng số vì lật nhãn chỉ đổi tên hai phía."""
    c = collections.Counter((n['target'], n['y']) for n in tr); w = np.array([1 / max(c[n['target'], n['y']], 5) for n in tr]); return w / w.mean()


# ---------------- (2) Mạng ----------------
tok = AutoTokenizer.from_pretrained(CFG['model'], use_fast=ZH)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.plm = AutoModel.from_pretrained(CFG['model'])
        if SMOKE:
            self.plm.encoder.layer = self.plm.encoder.layer[:1]
        self.drop, self.head = nn.Dropout(0.1), nn.Linear(self.plm.config.hidden_size, 1)

    def forward(self, X):
        enc = tok(X, truncation=True, max_length=CFG['max_len'], padding=True, return_tensors='pt').to(DEVICE)
        if self.plm.config.type_vocab_size <= 1:
            enc.pop('token_type_ids', None)
        with torch.autocast('cuda', enabled=DEVICE == 'cuda'):
            h = self.plm(**enc).last_hidden_state[:, 0]
        return self.head(self.drop(h.float())).squeeze(-1)


@torch.no_grad()
def predict(model, X):
    model.eval(); o = np.zeros(len(X)); ix = sorted(range(len(X)), key=lambda i: len(X[i]))
    for b in range(0, len(ix), CFG['bs_eval']):
        j = ix[b:b + CFG['bs_eval']]; o[j] = model([X[i] for i in j]).float().cpu().numpy()
    return o


# ---------------- (3) Điểm xem nhanh ----------------
def ve_chu_de(o, nodes, arm):
    """Điểm khen/chê -> điểm ủng hộ chủ đề: trừ TB chủ đề, lật lại nếu tên chủ đề ở dạng phủ định, chia độ lệch chuẩn (không dùng nhãn)."""
    t = np.unique([n['target'] for n in nodes], return_inverse=True)[1]; v = o - (np.bincount(t, o) / np.bincount(t))[t]
    v = v * np.array([-1. if arm == 'cung_chieu' and lat(n['target']) else 1. for n in nodes]); return v / max(v.std(), 1e-9)


def dung_huong(v, nodes):
    """(số chủ đề đúng hướng với phe THẬT, số chủ đề chấm được, AUC trong từng chủ đề)"""
    c = [i for i, n in enumerate(nodes) if n['y'] is not None]; h = topic_hits(v[c], [dict(target=nodes[i]['target'], y=nodes[i]['y']) for i in c]); d = collections.defaultdict(list)
    for i in c:
        if nodes[i]['y'] < 2:
            d[nodes[i]['target']].append((nodes[i]['y'] == 0, v[i]))
    a = [100 * roc_auc_score(*zip(*x)) for x in d.values() if len({q for q, _ in x}) == 2]; return sum(h.values()), len(h), float(np.mean(a)) if a else 50.


# ---------------- (4) Huấn luyện một mạng ----------------
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def train_one(arm, k, seed):
    """Học 4 phần, chấm phần k và dev sau mỗi epoch. Kết luận dùng epoch CUỐI; các epoch trước chỉ để phân tích."""
    tr = [n for n in ND['train'] if FOLD[n['target']] != k and n['y'] in (0, 1)]; NH = dict(held=[n for n in ND['train'] if FOLD[n['target']] == k], dev=ND['dev'])
    assert not {n['target'] for n in tr} & {n['target'] for v in NH.values() for n in v}
    Y, w = np.array([nhan(n, arm) for n in tr], float), trong_so(tr); bs = CFG['bs']; per = (len(tr) + bs - 1) // bs; steps = per * CFG['epochs']
    set_seed(seed); model = Net().to(DEVICE)
    opt = torch.optim.AdamW([{'params': model.plm.parameters(), 'lr': CFG['lr']}, {'params': model.head.parameters(), 'lr': CFG['lr_new']}], weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps); scaler = torch.cuda.amp.GradScaler(enabled=DEVICE == 'cuda')
    p = float((w * Y).sum() / w.sum()); H = -(p * np.log(p) + (1 - p) * np.log(1 - p)); log, out, t0 = [], {s: [] for s in NH}, time.time()
    for ep in range(CFG['epochs']):
        model.train(); order, tot = np.random.default_rng([seed, ep]).permutation(len(tr)), 0.
        for b in range(0, len(tr), bs):
            j = order[b:b + bs]; opt.zero_grad(); l = F.binary_cross_entropy_with_logits(model([chu(tr[i]) for i in j]), torch.tensor(Y[j], dtype=torch.float, device=DEVICE), weight=torch.tensor(w[j], dtype=torch.float, device=DEVICE))
            scaler.scale(l).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step(); tot += l.item() * len(j)
        d = {}
        for s, nodes in NH.items():
            o = predict(model, [chu(n) for n in nodes]); assert np.isfinite(o).all(); out[s].append([round(float(x), 5) for x in o]); d[s] = dung_huong(ve_chu_de(o, nodes, arm), nodes)
        log.append(dict(epoch=ep + 1, loss=round(tot / len(tr), 4), **{s: [d[s][0], d[s][1], round(d[s][2], 2)] for s in NH}))
        print(f"  [{arm} phần {k} seed {seed}] epoch {ep + 1}: loss {tot / len(tr):.3f} | đúng hướng: phần giữ lại {d['held'][0]}/{d['held'][1]} (AUC {d['held'][2]:.1f}), dev {d['dev'][0]}/{d['dev'][1]} (AUC {d['dev'][2]:.1f}) ({time.time() - t0:.0f}s)", flush=True)
    res = dict(dataset=DATASET, arm=arm, fold=k, seed=seed, smoke=SMOKE, epochs=CFG['epochs'], phu_dinh=PHU_DINH, hoc=sorted({n['target'] for n in tr}), n_hoc=len(tr), log=log, sap=bool(log[-1]['loss'] > 0.97 * H),
               out={s: dict(idx=[n['idx'] for n in NH[s]], y=[n['y'] for n in NH[s]], diem=out[s]) for s in NH})
    del model, opt
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    return res


# ---------------- (5) Chạy hết: lưu sau mỗi mạng, bỏ qua phần đã có, tự dừng trước khi hết giờ ----------------
def have(name):
    if os.path.exists(os.path.join(OUT, name)):
        return True
    for f in sorted(glob.glob(f'/kaggle/input/**/{name}', recursive=True)):
        d = json.load(open(f, encoding='utf-8'))
        if not d.get('smoke') and d.get('phu_dinh') == PHU_DINH:
            json.dump(d, open(os.path.join(OUT, name), 'w', encoding='utf-8')); return True
    return False


JOBS = [(arm, k, v) for v in range(3) for k in range(N_FOLDS) for arm in ARMS]; KEEP, DUNG, T_RUN, xong = [], [], [], 0      # hai nhánh luôn đi cặp
for i, (arm, k, v) in enumerate(JOBS):
    ten = f'{arm}_{k}_v{v}'; du = False
    for lan, them in (('', 0), ('_lai', 1000)):
        f = f'g7_{DATASET}_{ten}{lan}.json'
        if have(f):
            print(f'[G7] {ten}{lan}: đã có file, bỏ qua')
        else:
            if T_RUN and time.time() - T0 + 1.3 * max(T_RUN) > GIO * 3600:
                print(f'[G7] sắp hết {GIO} giờ, dừng trước {ten}{lan}'); break
            t0 = time.time(); res = train_one(arm, k, CFG['seed'] + k + 100 * v + them); json.dump(res, open(os.path.join(OUT, f), 'w', encoding='utf-8')); T_RUN.append(time.time() - t0); left = len(JOBS) - i - 1
            print(f'[G7] xong {ten}{lan} ({i + 1}/{len(JOBS)}) trong {T_RUN[-1] / 60:.1f} phút | còn {left} mạng, khoảng {left * np.mean(T_RUN) / 60:.0f} phút nữa', flush=True)
        KEEP.append(f); sap = json.load(open(os.path.join(OUT, f), encoding='utf-8'))['sap']
        if not sap or lan:
            du = True; DUNG.append(f)
        if not sap:
            break
        print(f'[G7] {ten}{lan} BỊ SẬP (loss gần như không giảm)' + (' LẦN NỮA, giữ cả hai file' if lan else ' -> chạy lại 1 lần với seed + 1000'))
    if not du:
        break
    xong += 1

zf = os.path.join(OUT, f'g7_{DATASET}_huong.zip')
with zipfile.ZipFile(zf, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in KEEP:
        z.write(os.path.join(OUT, f), f)

# ---------------- (6) Bảng xem nhanh: TB điểm các mạng rồi đếm chủ đề đúng hướng ----------------
D = [json.load(open(os.path.join(OUT, f), encoding='utf-8')) for f in DUNG]
print('\n' + '=' * 110)
print(f'G7 ({DATASET}): số chủ đề ĐÚNG HƯỚNG với phe thật. Không có số test. Kết luận đầy đủ: py -X utf8 tools/g7_local.py')
print(f"{'nhánh':<12}{'epoch':>6}{'chủ đề train giữ lại':>24}{'dev':>12}{'GỘP':>14}{'AUC train':>12}{'AUC dev':>10}")
for arm in ARMS:
    for ep in range(CFG['epochs']):
        r = {}
        for s, nodes in (('held', ND['train']), ('dev', ND['dev'])):
            at = {tuple(n['idx']): i for i, n in enumerate(nodes)}; v, c = np.zeros(len(nodes)), np.zeros(len(nodes))
            for d in D:
                if d['arm'] == arm:
                    j = [at[tuple(x)] for x in d['out'][s]['idx']]; v[j] += ve_chu_de(np.array(d['out'][s]['diem'][ep]), [nodes[q] for q in j], arm); c[j] += 1
            q = np.flatnonzero(c); r[s] = dung_huong(v[q] / c[q], [nodes[x] for x in q]) if len(q) else (0, 0, 50.)
        a, b = r['held'], r['dev']; print(f"{arm:<12}{ep + 1:>6}{f'{a[0]}/{a[1]}':>24}{f'{b[0]}/{b[1]}':>12}{f'{a[0] + b[0]}/{a[1] + b[1]}':>14}{a[2]:>12.1f}{b[2]:>10.1f}{'   <- dùng để kết luận' if ep + 1 == CFG['epochs'] else ''}")
if DATASET == 'zscsd':
    print('Tiêu chí C1: nhánh cung_chieu, epoch cuối, GỘP >= 88/134 và cao hơn nhu_cu. Trượt C1 thì KHÔNG cần chạy notebook Stanceosaurus.')
print('=' * 110)
print(f'ĐỦ {xong} mạng.' if xong == len(JOBS) else f'CHƯA ĐỦ, mới {xong}/{len(JOBS)} mạng. Muốn chạy nốt: tạo phiên mới, gắn Output này làm Input rồi chạy lại.')
print(f'TẢI VỀ (tab Output) đúng 1 file: {os.path.basename(zf)}')
