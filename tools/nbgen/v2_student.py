# ==============================================================================
# GIẢI PHÁP 2, VÒNG 2, BƯỚC A3: 30 HỌC TRÒ. Thiết kế + tiêu chí chốt trước: docs/G2_VONG2_THIET_KE.txt mục 3 - 4.
#   5 phần × 3 bản × 2 kiểu nhãn học. Mỗi học trò = một mạng kiến trúc N0, học 4 phần, dự đoán phần còn lại (phần k):
#     mem   0.5·nhãn thật + 0.5·nhãn mềm; nhãn mềm do thầy KHÔNG thấy phần k gán (SOFT, cell trên)      -> phương pháp
#     deu   (1 − eps)·nhãn thật + eps/3, eps cho cùng entropy TB với mem                                 -> đối chứng: chỉ do nhãn mềm hơn?
#   Đối chứng nhãn cứng = N0 đã có (bậc thang + vòng 1). Seed lấy đúng seed của lần N0 cùng phần, cùng bản -> cùng khởi tạo, cùng lô, chỉ khác nhãn học.
#   Vòng huấn luyện = train_run('N0') của bậc thang (cùng thứ tự gọi, cùng tối ưu hoá, cùng cách chọn epoch trên dev), chỉ đổi loss sang nhãn học dạng phân phối.
# Sập (chốt trước, không nhìn điểm; như vòng 1): phần loss vượt trên mức thấp nhất có thể (loss − entropy của nhãn học) ở epoch cuối > 90% epoch đầu
#   -> chạy lại đúng 1 lần với seed + 100, giữ cả hai file. Với nhãn cứng, quy tắc này trùng quy tắc của bậc thang.
# KHÔNG tạo dự đoán test: tập test bị xoá ngay dưới đây.
# ==============================================================================
import base64, hashlib
T0 = globals().get('T0', time.time()); GIO = globals().get('GIO', 11.0)          # tự dừng trước giờ thứ GIO để không bị Kaggle cắt ở giờ 12
BAN = globals().get('BAN', [0, 1, 2]); KINDS = ['mem', 'deu']; SAP = 0.9
TEST.clear(); NODES['test'], CH['test'] = {}, []
_full = pick_phrasing(load_split(DATASET, 'train')); assert SOFT['dataset'] == DATASET and SOFT['n'] == len(_full) and SOFT['smoke'] == bool(SMOKE)
assert hashlib.sha256('\n'.join(f"{e['idx']}\t{e['target']}" for e in _full).encode()).hexdigest() == SOFT['sha'], 'dữ liệu train khác với lúc tạo nhãn mềm'
_u16 = lambda s: np.frombuffer(base64.b64decode(s), dtype='<u2')


def soft_of(k):
    """{idx: xác suất 3 lớp} dành cho học trò sẽ chấm trên phần k."""
    f = SOFT['fold'][str(k)]; q = _u16(f['b64']).reshape(-1, 2) / 65535.; ix = _u16(f['idx']).tolist(); assert len(ix) == len(q) == f['n']
    assert hashlib.sha256((f['idx'] + f['b64']).encode()).hexdigest()[:16] == f['ma']
    return dict(zip(ix, np.c_[q, 1 - q.sum(1)]))


def targets(kind, nodes, ks, QS, eps):
    """Nhãn học của các nút có nhãn, mỗi dòng cộng lại bằng 1. Nút gộp nhiều bài trùng: nhãn mềm lấy TB."""
    H = np.eye(3)[[nodes[k]['y'] for k in ks]]
    if kind == 'mem':
        return .5 * H + .5 * np.stack([np.mean([QS[i] for i in nodes[k]['idx']], 0) for k in ks])
    return H if kind == 'cung' else (1 - eps) * H + eps / 3


def train_fold(kind, k, seed):
    tr, held = fold_data(k); ctr, che = leaf_chains(tr), leaf_chains(held); QS, eps = soft_of(k), SOFT['fold'][str(k)]['eps']
    assert {i for n in tr.values() for i in n['idx']} == set(QS), 'nhãn mềm không khớp đúng 4 phần được học'
    set_seed(seed); model = build('N0'); steps = n_steps(ctr, tr, CFG['bs'], seed, CFG['epochs'])
    new = [p for n, p in model.named_parameters() if not n.startswith('plm.')]
    opt = torch.optim.AdamW([{'params': model.plm.parameters(), 'lr': CFG['lr']}, {'params': new, 'lr': CFG['lr_new']}], weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps); scaler = torch.cuda.amp.GradScaler(enabled=DEVICE == 'cuda')
    best, log, t0 = None, [], time.time()
    for ep in range(CFG['epochs']):
        model.train(); tot = np.zeros(3); bs_ = make_batches(ctr, tr, CFG['bs'], seed, ep)
        for cs in bs_:
            out, _ = model(cs); ks = keys_of(cs); ix = [i for i, q in enumerate(ks) if tr[q]['y'] is not None]; Tn = targets(kind, tr, [ks[i] for i in ix], QS, eps)
            lp = F.log_softmax(out[ix], -1); loss = -(torch.tensor(Tn, dtype=lp.dtype, device=lp.device) * lp).sum(1).mean()
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
            tot += [loss.item(), -(Tn * np.log(np.clip(Tn, 1e-12, 1))).sum(1).mean(), -lp.detach()[range(len(ix)), [tr[ks[i]]['y'] for i in ix]].mean().item()]
        pd_ = predict(model, CH['dev']); s = dev_scores('N0', pd_)['3L']; m = tot / len(bs_); up = best is None or s > best['score']
        log.append(dict(epoch=ep + 1, loss=round(m[0], 4), excess=round(m[0] - m[1], 4), ce_cung=round(m[2], 4), **{'3L': round(s, 2)}))
        if up:
            best = dict(score=s, epoch=ep + 1, sd={n: v.detach().cpu().clone() for n, v in model.state_dict().items()}, dev=pd_)
        print(f'  [{kind} phần {k} seed {seed}] epoch {ep + 1}: loss {m[0]:.3f} (vượt mức thấp nhất {m[0] - m[1]:.3f}) | dev 3L {s:.2f}{"*" if up else ""} ({time.time() - t0:.0f}s)')
        if ep + 1 - best['epoch'] >= CFG['patience']:
            break
    model.load_state_dict(best['sd'])
    res = dict(dataset=DATASET, run=f'S_{kind}', fold=k, seed=seed, smoke=SMOKE, max_epochs=CFG['epochs'], patience=CFG['patience'], eps=eps, ma=SOFT['fold'][str(k)]['ma'], hoc=sorted({a[0] for a in tr}), log=log,
               q={'3L': dict(epoch=best['epoch'], score=round(best['score'], 3), held=flat(predict(model, che), held), dev=flat(best['dev'], NODES['dev']))})
    del model, opt, best
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    return res


def collapsed(d):
    v = [e['excess'] for e in d['log']]; return v[-1] > SAP * v[0]


JOBS3 = [(kd, k, j) for j in BAN for k in range(N_FOLDS) for kd in KINDS]; KEEP, T_RUN, xong = [], [], 0
for i, (kd, k, j) in enumerate(JOBS3):
    ten = f'{kd}_{k}_v{j}'; du = False
    for lan, them in (('', 0), ('_lai', 100)):
        f = f'v2_{DATASET}_S_{ten}{lan}.json'
        if have(f):
            print(f'[V2] {ten}{lan}: đã có file, bỏ qua')
        else:
            if T_RUN and time.time() - T0 + 1.2 * max(T_RUN) > GIO * 3600:
                print(f'[V2] sắp hết {GIO} giờ, dừng trước {ten}{lan}'); break
            t0 = time.time(); res = train_fold(kd, k, SOFT['seeds'][k][j] + them); json.dump(res, open(os.path.join(OUT, f), 'w', encoding='utf-8'))
            T_RUN.append(time.time() - t0); left = len(JOBS3) - i - 1
            print(f'[V2] xong {ten}{lan} ({i + 1}/{len(JOBS3)}) trong {T_RUN[-1] / 60:.1f} phút | còn {left} lần, khoảng {left * np.mean(T_RUN) / 3600:.1f} giờ nữa')
        KEEP.append(f)
        if not collapsed(json.load(open(os.path.join(OUT, f), encoding='utf-8'))):
            du = True; break
        print(f'[V2] {ten}{lan} BỊ SẬP (loss gần như không giảm)' + (' -> chạy lại 1 lần với seed + 100' if not lan else ' LẦN NỮA, dừng ở đây, giữ cả hai file')); du = lan == '_lai'
    if not du:
        break
    xong += 1

zf = os.path.join(OUT, f'v2_{DATASET}_tro{"" if len(BAN) == 3 else "_" + "".join(map(str, BAN))}.zip')
with zipfile.ZipFile(zf, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in KEEP:
        z.write(os.path.join(OUT, f), f)
print('\n' + '=' * 100)
if xong == len(JOBS3):
    print(f'VÒNG 2, BƯỚC A3 ({DATASET}): ĐỦ {xong} học trò. Điểm dev in ở trên chỉ để theo dõi, KHÔNG phải kết quả: kết quả do tools/v2_local.py chấm.')
    print(f'TẢI VỀ (tab Output) đúng 1 file: {os.path.basename(zf)}  -> để nguyên file .zip vào results/g2_v2_dump/ (hoặc thư mục gốc repo)')
else:
    print(f'VÒNG 2, BƯỚC A3 ({DATASET}): CHƯA ĐỦ, mới {xong}/{len(JOBS3)} học trò. Tạo phiên mới, gắn Output của phiên này làm Input (Add Input -> Your Work), chạy lại: phần đã có được bỏ qua.')
print('=' * 100)
