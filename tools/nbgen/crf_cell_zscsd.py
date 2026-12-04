# ==============================================================================
# CRF — SUY LUẬN CHUNG TRÊN CẢ HỘI THOẠI LÚC DỰ ĐOÁN (HỢP LỆ, báo cáo được)
# Dùng lại đúng checkpoint tốt nhất của S3, KHÔNG train lại. Không dùng nhãn test.
#   Unary   : log softmax(ℓ_i / T) cho MỌI lượt i (ℓ = logit cục bộ của mô hình), T hiệu chỉnh trên dev
#   Cạnh    : reply (i-1 -> i, khác người nói) + self (lượt gần nhất trước đó của CÙNG người nói)
#   Pairwise: ψ_type(a, b) = log P(a,b) − log P(a) − log P(b)  (PMI), đếm trên TRAIN theo từng loại cạnh
#   Điểm    : Σ_i unary_i(y_i) + λ · Σ_cạnh ψ_type(y_k, y_i);  dự đoán lượt cuối = argmax xác suất biên
#   Suy luận chính xác bằng duyệt hết 3^n tổ hợp (giữ tối đa CRF_MAX_TURNS lượt cuối).
#   λ chọn trên DEV; nếu không λ nào hơn S3 trên dev -> giữ S3.
# ==============================================================================
import itertools
from scipy.special import logsumexp

CRF_MAX_TURNS = 10
CRF_LAMBDAS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
EDGE_NAMES = ['reply (trả lời người khác)', 'self (cùng người nói)']

_orig_stsp_forward = SelectiveStancePropagation.forward

def _capture_forward(self, local, H, speakers, turn_labels=None):
    if getattr(self, 'capture', None) is not None:
        self.capture.append((local.detach().float().cpu().numpy(), list(speakers)))
    return _orig_stsp_forward(self, local, H, speakers, turn_labels)

SelectiveStancePropagation.forward = _capture_forward


def crf_edges(speakers):
    """Danh sách (k, i, loại): 0 = reply (i-1 -> i, khác người nói), 1 = self (lượt gần nhất của cùng người nói)."""
    E = []
    for i in range(1, len(speakers)):
        if speakers[i - 1] == speakers[i]:
            E.append((i - 1, i, 1))
            continue
        E.append((i - 1, i, 0))
        for k in range(i - 2, -1, -1):
            if speakers[k] == speakers[i]:
                E.append((k, i, 1))
                break
    return E


def crf_pairwise_from_train(train_items):
    """Đếm cặp nhãn trên train, chỉ các cạnh kết thúc ở LƯỢT CUỐI của mỗi mẫu (mỗi lượt là lượt cuối của đúng
    1 mẫu nên mỗi cạnh được đếm 1 lần). Nhãn lượt trước lấy từ turn_labels (ZS-CSD có 100%)."""
    C = np.ones((2, 3, 3))                       # làm trơn +1
    for it in train_items:
        spk, tl, n = it['speakers'], it['turn_labels'], len(it['speakers'])
        y_last = it['label']
        for k, i, t in crf_edges(spk):
            if i == n - 1 and tl[k] >= 0:
                C[t, tl[k], y_last] += 1
    psi = np.zeros_like(C)
    for t in range(2):
        P = C[t] / C[t].sum()
        psi[t] = np.log(P) - np.log(P.sum(1, keepdims=True)) - np.log(P.sum(0, keepdims=True))
    return C, psi


_grid_cache = {}

def _grid(n):
    if n not in _grid_cache:
        _grid_cache[n] = np.array(list(itertools.product(range(3), repeat=n)), dtype=np.int64)
    return _grid_cache[n]


def crf_prepare(captured, psi, T):
    """Tính sẵn (điểm unary, điểm pairwise, nhãn lượt cuối của từng tổ hợp) cho mỗi hội thoại."""
    out = []
    for local, spk in captured:
        local, spk = local[-CRF_MAX_TURNS:], spk[-CRF_MAX_TURNS:]
        n = local.shape[0]
        U = local / T
        U = U - logsumexp(U, axis=1, keepdims=True)
        G = _grid(n)
        u = U[np.arange(n)[None, :], G].sum(1)
        p = np.zeros(len(G))
        for k, i, t in crf_edges(spk):
            p += psi[t][G[:, k], G[:, i]]
        out.append((u, p, G[:, -1]))
    return out


def crf_predict(prep, lam):
    preds = []
    for u, p, last in prep:
        s = u + lam * p
        preds.append(int(np.argmax([logsumexp(s[last == c]) if (last == c).any() else -np.inf for c in range(3)])))
    return np.array(preds)


def fit_temperature(captured, trues):
    """T tối thiểu NLL của lượt cuối trên DEV (hiệu chỉnh xác suất của unary)."""
    L = np.stack([l[-1] for l, _ in captured])
    y = np.asarray(trues)
    best_T, best_nll = 1.0, np.inf
    for T in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]:
        lp = L / T - logsumexp(L / T, axis=1, keepdims=True)
        nll = -lp[np.arange(len(y)), y].mean()
        if nll < best_nll:
            best_T, best_nll = T, nll
    return best_T


def mf1(y, p):
    return 100 * f1_score(y, p, labels=[0, 1, 2], average='macro', zero_division=0)


def run_crf(trainer):
    stsp = trainer.model.stsp
    stsp.oracle = None
    label_names = ['Favor', 'Against', 'Neutral']

    C, psi = crf_pairwise_from_train(trainer.trainLoader.dataset.data)
    print('\n' + '=' * 104)
    print('CRF — THỐNG KÊ CHUYỂN LẬP TRƯỜNG TRÊN TRAIN (hàng = lượt trước, cột = lượt sau; P(cột | hàng))')
    for t in range(2):
        P = C[t] / C[t].sum(1, keepdims=True)
        print(f'  {EDGE_NAMES[t]} ({int(C[t].sum() - 9)} cặp):')
        for a in range(3):
            print(f'    {label_names[a]:<8} -> ' + '  '.join(f'{label_names[b]} {P[a, b]:.2f}' for b in range(3)))

    # DEV: thu logit cục bộ + chọn T, λ
    stsp.capture = []
    _, _, dev_trues, dev_s3, _ = trainer.evaluate_iter(mode='dev')
    dev_cap, stsp.capture = stsp.capture, None
    dev_trues, dev_s3 = np.asarray(dev_trues), np.asarray(dev_s3)
    assert len(dev_cap) == len(dev_trues)
    T = fit_temperature(dev_cap, dev_trues)
    dev_prep = crf_prepare(dev_cap, psi, T)
    dev_loc = np.array([int(l[-1].argmax()) for l, _ in dev_cap])

    # TEST: thu logit cục bộ (1 lần chạy duy nhất)
    stsp.capture = []
    _, _, te_trues, te_s3, te_types = trainer.evaluate_iter(mode='test')
    te_cap, stsp.capture = stsp.capture, None
    te_trues, te_s3 = np.asarray(te_trues), np.asarray(te_s3)
    assert len(te_cap) == len(te_trues)
    te_prep = crf_prepare(te_cap, psi, T)
    te_loc = np.array([int(l[-1].argmax()) for l, _ in te_cap])

    print(f'\n[CRF] Nhiệt độ T chọn trên dev (NLL nhỏ nhất): {T}')
    print(f"{'Cấu hình':<26} | {'Dev F1':>7} | {'Test F1 (chỉ để tham khảo)':>27}")
    print('-' * 68)
    print(f"{'ℓ_n (không lan truyền)':<26} | {mf1(dev_trues, dev_loc):7.2f} | {mf1(te_trues, te_loc):27.2f}")
    print(f"{'S3 (lan truyền học được)':<26} | {mf1(dev_trues, dev_s3):7.2f} | {mf1(te_trues, te_s3):27.2f}")
    best_lam, best_dev = None, mf1(dev_trues, dev_s3)
    for lam in CRF_LAMBDAS:
        fd = mf1(dev_trues, crf_predict(dev_prep, lam))
        ft = mf1(te_trues, crf_predict(te_prep, lam))
        print(f"{f'CRF λ = {lam}':<26} | {fd:7.2f} | {ft:27.2f}")
        if fd > best_dev:
            best_lam, best_dev = lam, fd
    print('-' * 68)

    if best_lam is None:
        final, tag = te_s3, 'không λ nào hơn S3 trên dev -> giữ S3'
    else:
        final, tag = crf_predict(te_prep, best_lam), f'λ = {best_lam}, T = {T} (chọn trên dev)'
    ch = final != te_loc
    helped = int(((final == te_trues) & ch).sum())
    hurt = int(((te_loc == te_trues) & ch).sum())
    print(f'[CRF] Chọn: {tag}')
    print(f'[CRF] So với ℓ_n: đổi {int(ch.sum())} mẫu -> sửa đúng {helped}, làm sai {hurt}, sai->sai {int(ch.sum()) - helped - hurt}')

    f1c = f1_score(te_trues, final, labels=[0, 1, 2], average=None, zero_division=0) * 100
    print('\n' + '=' * 104)
    print(f'KẾT QUẢ STSP + CRF (HỢP LỆ, báo cáo được) — {tag}')
    print('  ' + ' | '.join(f'{label_names[c]} {f1c[c]:.2f}' for c in range(3))
          + f' | Macro-F1 {f1c.mean():.2f} | Accuracy {100 * (final == te_trues).mean():.2f}')
    print('=' * 104)
    trainer.print_paper_comparison_table(te_trues, final, te_types, epoch_info='STSP + CRF')
    return final


trainer.model.load_state_dict(torch.load(os.path.join(trainer.save_dir, 'best_model.pth'), map_location=config.device))
crf_preds = run_crf(trainer)
