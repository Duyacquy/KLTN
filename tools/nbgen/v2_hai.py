# ==============================================================================
# HỌC TRÒ THẾ HỆ HAI, BƯỚC 1 (ZS-CSD). Thiết kế + tiêu chí chốt trước: docs/G2_THE_HE_HAI_THIET_KE.txt.
#   5 phần × 3 bản = 15 lần. Mọi thứ y hệt 15 học trò nhãn mềm của vòng 2 (cell trên, NGUYÊN VĂN: train_fold, nhãn học, seed, cách chọn epoch), chỉ khác:
#   mỗi epoch, mỗi hội thoại được viết chủ đề bằng MỘT cách phát biểu bốc ngẫu nhiên trong các cách có sẵn ("X" / "反对X");
#   cách ngược chiều thì đổi chỗ ủng hộ và phản đối trong nhãn học, trung lập giữ nguyên.
# Cách làm: chỉ bọc make_batches (đổi chữ của chủ đề) và targets (đổi nhãn học). Số bước, các lô, seed không đổi. Lúc dự đoán luôn dùng cách phát biểu gốc.
# KHÔNG tạo dự đoán test: tập test đã bị xoá ở cell trên.
# ==============================================================================
FULL = load_split(DATASET, 'train'); GROUP = topic_groups(FULL); BOC = globals().get('BOC', True)          # BOC = False: tắt, phải ra đúng học trò thế hệ một (chỉ dùng khi thử)
_make_batches, _targets, _fold_data = make_batches, targets, fold_data; CACH, DAO = {}, {}


def cach_noi(full, keep):
    """{chủ đề đang giữ: [(cách phát biểu khác, có ngược chiều không)]}. Chỉ nhận cách chung ít nhất một nửa số hội thoại. Chiều suy từ nhãn thật trên các bài chung."""
    Y, by, out = collections.defaultdict(dict), collections.defaultdict(list), {}
    for e in full:
        Y[e['target']][e['sents']] = e['y']
    for t in sorted(Y):
        by[GROUP[t]].append(t)
    for t in sorted(keep):
        for u in by[GROUP[t]]:
            ch = [(Y[t][s], v) for s, v in Y[u].items() if s in Y[t]]
            if u != t and 2 * len(ch) >= min(len(Y[t]), len(Y[u])):
                fa = [a != b for a, b in ch if a < 2 and b < 2]
                if fa:
                    out.setdefault(t, []).append((u, sum(fa) > len(fa) / 2))
    return out


def fold_data(k):
    """Như cũ; thêm: danh sách cách phát biểu, tính CHỈ từ 4 phần được học."""
    tr, held = _fold_data(k); hoc = {a[0] for a in tr}; g = {GROUP[t] for t in hoc}; CACH.clear()
    CACH.update(cach_noi([e for e in FULL if GROUP[e['target']] in g], hoc) if BOC else {}); return tr, held


def make_batches(chains, nodes, bs, seed, epoch):
    """Đúng các lô cũ (own không đổi), chỉ thay chữ của chủ đề. Nguồn ngẫu nhiên riêng nên không đụng tới thứ tự lô và khởi tạo."""
    rng = np.random.default_rng([seed, epoch, 7]); DAO.clear(); out = []
    for b in _make_batches(chains, nodes, bs, seed, epoch):
        out.append([])
        for c in b:
            ds_ = [(c['target'], False)] + CACH.get(c['target'], []); u, dao = ds_[rng.integers(len(ds_))]
            DAO.update({key: dao for key in c['own'] if key}); out[-1].append(dict(c, target=u))
    return out


def targets(kind, nodes, ks, QS, eps):
    """Nhãn học của thế hệ một ('mem'), đổi chỗ ủng hộ - phản đối ở hội thoại được viết bằng cách ngược chiều."""
    T_ = _targets('mem' if kind == 'hai' else kind, nodes, ks, QS, eps); d = np.array([DAO[k] for k in ks], bool); return np.where(d[:, None], T_[:, [1, 0, 2]], T_)


JOBS3 = [(k, j) for j in BAN for k in range(N_FOLDS)]; KEEP, T_RUN, xong = [], [], 0
for i, (k, j) in enumerate(JOBS3):
    ten = f'{k}_v{j}'; du = False
    for lan, them in (('', 0), ('_lai', 100)):
        f = f'v2_{DATASET}_H2_{ten}{lan}.json'
        if have(f):
            print(f'[H2] {ten}{lan}: đã có file, bỏ qua')
        else:
            if T_RUN and time.time() - T0 + 1.2 * max(T_RUN) > GIO * 3600:
                print(f'[H2] sắp hết {GIO} giờ, dừng trước {ten}{lan}'); break
            t0 = time.time(); res = train_fold('hai', k, SOFT['seeds'][k][j] + them); [e.pop('ce_cung') for e in res['log']]      # ce_cung so với nhãn CHƯA đổi chiều nên vô nghĩa ở đây
            res.update(cach={t: [[u, bool(d)] for u, d in v] for t, v in sorted(CACH.items())}); res['hoc'] = sorted(set(res['hoc']) | {u for v in CACH.values() for u, _ in v})
            json.dump(res, open(os.path.join(OUT, f), 'w', encoding='utf-8')); T_RUN.append(time.time() - t0); left = len(JOBS3) - i - 1
            print(f'[H2] xong {ten}{lan} ({i + 1}/{len(JOBS3)}) trong {T_RUN[-1] / 60:.1f} phút | {len(CACH)} chủ đề có cách phát biểu khác | còn {left} lần, khoảng {left * np.mean(T_RUN) / 3600:.1f} giờ nữa')
        KEEP.append(f)
        if not collapsed(json.load(open(os.path.join(OUT, f), encoding='utf-8'))):
            du = True; break
        print(f'[H2] {ten}{lan} BỊ SẬP (loss gần như không giảm)' + (' -> chạy lại 1 lần với seed + 100' if not lan else ' LẦN NỮA, dừng ở đây, giữ cả hai file')); du = lan == '_lai'
    if not du:
        break
    xong += 1

zf = os.path.join(OUT, f'v2_{DATASET}_hai.zip')
with zipfile.ZipFile(zf, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in KEEP:
        z.write(os.path.join(OUT, f), f)
print('\n' + '=' * 100)
if xong == len(JOBS3):
    print(f'THẾ HỆ HAI, BƯỚC 1 ({DATASET}): ĐỦ {xong} học trò. Điểm dev in ở trên chỉ để theo dõi, KHÔNG phải kết quả: kết quả do tools/v2_hai.py chấm.')
    print(f'TẢI VỀ (tab Output) đúng 1 file: {os.path.basename(zf)}  -> để nguyên file .zip vào thư mục gốc repo (hoặc results/g2_v2_dump/)')
else:
    print(f'THẾ HỆ HAI, BƯỚC 1 ({DATASET}): CHƯA ĐỦ, mới {xong}/{len(JOBS3)} học trò. Tạo phiên mới, gắn Output của phiên này làm Input (Add Input -> Your Work), chạy lại: phần đã có được bỏ qua.')
print('=' * 100)
