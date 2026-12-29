# ==============================================================================
# GIẢI PHÁP 2, VÒNG 1. Thiết kế + tiêu chí chốt trước: docs/GIAI_PHAP_2.txt mục 4 - 5. Dùng nguyên văn mô hình, lô, lịch học của bậc thang (cell trên).
#   V1  N0 thêm 2 seed cho mỗi phần trong 5 phần (seed + 1000, + 2000)       -> cùng bản N0 đã có thành đối chứng N0 × 3 trên train ngoài mẫu
#   V2  một mạng kiến trúc N0, học 100% train, 3 seed; cùng seed thì 3 bản có CÙNG trọng số khởi tạo, CÙNG lô, chỉ khác nhãn học:
#         cung  nhãn thật
#         mem   0.5·nhãn thật + 0.5·nhãn mềm ngoài chủ đề                      (phương pháp)
#         deu   (1 − eps)·nhãn thật + eps/3, eps cho cùng entropy TB với mem    (đối chứng: chỉ do nhãn mềm hơn?)
# Sập (chốt trước, không nhìn điểm): phần loss vượt trên mức thấp nhất có thể (loss − entropy của nhãn học) ở epoch cuối > 90% epoch đầu
#   -> chạy lại đúng 1 lần với seed + 100, giữ cả hai file. Với nhãn cứng, quy tắc này trùng quy tắc của bậc thang.
# Notebook KHÔNG đọc nhãn test, KHÔNG in số nào trên test.
# ==============================================================================
import base64, hashlib
VIEC = globals().get('VIEC', 'V1V2'); KINDS = ['cung', 'mem', 'deu']; SEEDS_V2 = {'zscsd': [1234, 2025, 42], 'stance': [42, 1234, 2025]}[DATASET]; SAP = 0.9; SEED0 = CFG['seed']
_full = pick_phrasing(load_split(DATASET, 'train')); assert SOFT['dataset'] == DATASET and SOFT['n'] == len(_full)
assert hashlib.sha256('\n'.join(f"{e['idx']}\t{e['target']}" for e in _full).encode()).hexdigest() == SOFT['sha'], 'dữ liệu train khác với lúc tạo nhãn mềm'
_q = np.frombuffer(base64.b64decode(SOFT['b64']), dtype='<u2').reshape(-1, 2) / 65535.; _q = np.c_[_q, 1 - _q.sum(1)]; QS = {e['idx']: _q[i] for i, e in enumerate(_full)}


def targets(kind, nodes, ks):
    """Nhãn học của các nút có nhãn, mỗi dòng cộng lại bằng 1. Nút gộp nhiều bài trùng: nhãn mềm lấy TB."""
    H = np.eye(3)[[nodes[k]['y'] for k in ks]]
    if kind == 'mem':
        return .5 * H + .5 * np.stack([np.mean([QS[i] for i in nodes[k]['idx']], 0) for k in ks])
    return H if kind == 'cung' else (1 - SOFT['eps']) * H + SOFT['eps'] / 3


def train_student(kind, seed):
    """Như train_run('N0') nhưng học toàn bộ train, nhãn học theo kind, và lưu dự đoán dev của MỌI epoch."""
    nodes = NODES['train']; ch = leaf_chains(nodes); set_seed(seed); model = build('N0'); steps = n_steps(ch, nodes, CFG['bs'], seed, CFG['epochs'])
    new = [p for n, p in model.named_parameters() if not n.startswith('plm.')]
    opt = torch.optim.AdamW([{'params': model.plm.parameters(), 'lr': CFG['lr']}, {'params': new, 'lr': CFG['lr_new']}], weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps); scaler = torch.cuda.amp.GradScaler(enabled=DEVICE == 'cuda')
    log, devs, best, t0 = [], [], None, time.time()
    for ep in range(CFG['epochs']):
        model.train(); tot = np.zeros(3); bs_ = make_batches(ch, nodes, CFG['bs'], seed, ep)
        for cs in bs_:
            out, _ = model(cs); ks = keys_of(cs); ix = [i for i, k in enumerate(ks) if nodes[k]['y'] is not None]; Tn = targets(kind, nodes, [ks[i] for i in ix])
            lp = F.log_softmax(out[ix], -1); loss = -(torch.tensor(Tn, dtype=lp.dtype, device=lp.device) * lp).sum(1).mean()
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
            tot += [loss.item(), -(Tn * np.log(np.clip(Tn, 1e-12, 1))).sum(1).mean(), -lp.detach()[range(len(ix)), [nodes[ks[i]]['y'] for i in ix]].mean().item()]
        pd_ = predict(model, CH['dev']); s = dev_scores('N0', pd_)['3L']; m = tot / len(bs_); devs.append(flat(pd_, NODES['dev']))
        log.append(dict(epoch=ep + 1, loss=round(m[0], 4), excess=round(m[0] - m[1], 4), ce_cung=round(m[2], 4), **{'3L': round(s, 2)})); up = best is None or s > best['score']
        if up:
            best = dict(score=s, epoch=ep + 1, sd={n: v.detach().cpu().clone() for n, v in model.state_dict().items()})
        print(f'  [V2 {kind} seed {seed}] epoch {ep + 1}: loss {m[0]:.3f} (vượt mức thấp nhất {m[0] - m[1]:.3f}, CE nhãn thật {m[2]:.3f}) | dev 3L {s:.2f}{"*" if up else ""} ({time.time() - t0:.0f}s)')
        if ep + 1 - best['epoch'] >= CFG['patience']:
            break
    model.load_state_dict(best['sd']); tst = dict(dataset=DATASET, run=f'S_{kind}', seed=seed, smoke=SMOKE, epoch=best['epoch'], test=flat(predict(model, CH['test']), NODES['test']))
    res = dict(dataset=DATASET, run=f'S_{kind}', seed=seed, smoke=SMOKE, max_epochs=CFG['epochs'], patience=CFG['patience'], eps=SOFT['eps'], log=log, epoch=best['epoch'], dev=devs)
    del model, opt, best
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    return res, tst


def collapsed(d):
    v = [e.get('excess', e['loss']) for e in d['log']]; return v[-1] > SAP * v[0]


def job(name, seed):
    """name = 'N0_<phần>' (seed là seed gốc cộng thêm) hoặc 'S_<bản>'."""
    if name[:2] == 'S_':
        return train_student(name[2:], seed)
    CFG['seed'] = seed; r = train_run('N0', int(name[3:])); CFG['seed'] = SEED0; return r


FOLDS_V1 = globals().get('FOLDS_V1', list(range(N_FOLDS))); SEEDS_V2 = globals().get('CHI_SEED_V2', SEEDS_V2)
JOBS2 = ([(f'N0_{k}', f'v{j}', SEED0 + 1000 * j) for j in (1, 2) for k in FOLDS_V1] if 'V1' in VIEC else []) + ([(f'S_{kd}', f's{s}', s) for s in SEEDS_V2 for kd in KINDS] if 'V2' in VIEC else [])
KEEP, T_RUN = [], []
for i, (name, tag, seed) in enumerate(JOBS2):
    for lan, sd in (('', seed), ('_lai', seed + 100)):
        a, b = f'g2_{DATASET}_{name}_{tag}{lan}.json', f'g2_test_{DATASET}_{name}_{tag}{lan}.json'
        if have(a) and have(b):
            print(f'[G2] {name} {tag}{lan}: đã có file, bỏ qua')
        else:
            t0 = time.time(); res, tst = job(name, sd)
            json.dump(tst, open(os.path.join(OUT, b), 'w', encoding='utf-8')); json.dump(res, open(os.path.join(OUT, a), 'w', encoding='utf-8'))
            T_RUN.append(time.time() - t0); left = len(JOBS2) - i - 1
            print(f'[G2] xong {name} {tag}{lan} ({i + 1}/{len(JOBS2)}) trong {T_RUN[-1] / 60:.1f} phút | còn {left} lần, khoảng {left * np.mean(T_RUN) / 3600:.1f} giờ nữa')
        KEEP += [a, b]
        if not collapsed(json.load(open(os.path.join(OUT, a), encoding='utf-8'))):
            break
        print(f'[G2] {name} {tag}{lan} BỊ SẬP (loss gần như không giảm)' + (' -> chạy lại 1 lần với seed + 100' if not lan else ' LẦN NỮA, dừng ở đây, giữ cả hai file'))

zf = os.path.join(OUT, f'g2_{DATASET}_{VIEC}.zip')
with zipfile.ZipFile(zf, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in KEEP:
        z.write(os.path.join(OUT, f), f)
print('\n' + '=' * 100 + f'\nGIẢI PHÁP 2, VÒNG 1 ({DATASET}): đủ {len(JOBS2)} lần huấn luyện. Không có số test. Điểm dev in ở trên là để theo dõi, KHÔNG phải kết quả: kết quả do tools/g2_local.py chấm.\n' + '=' * 100)
print(f'TẢI VỀ (tab Output) đúng 1 file: {os.path.basename(zf)}  -> để nguyên file .zip vào thư mục gốc D:/KLTN')
