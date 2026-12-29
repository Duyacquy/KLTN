# ==============================================================================
# GIẢI PHÁP 2, VÒNG 2, BƯỚC A1: 60 MẠNG THẦY. Thiết kế + tiêu chí chốt trước: docs/G2_VONG2_THIET_KE.txt mục 1 - 4.
#   6 mạng của bậc thang × 10 cặp phần {j, k} bị bỏ ra. Mỗi mạng học 3 phần còn lại, rồi dự đoán đúng 2 phần đã bỏ.
#   -> nhãn mềm của phần j dành cho học trò sẽ chấm trên phần k do mạng KHÔNG thấy cả j lẫn k gán (và ngược lại).
# Huấn luyện = train_run() của bậc thang, NGUYÊN VĂN (cell trên). Ở đây chỉ thay fold_data(): tập học và tập dự đoán.
# Seed = seed gốc + 3000 + số thứ tự cặp; 6 mạng của cùng một cặp nhận cùng các lô.
# Sập (chốt trước, không nhìn điểm): loss epoch cuối > 90% epoch đầu -> chạy lại đúng 1 lần với seed + 100, giữ cả hai file.
# KHÔNG tạo dự đoán test: tập test bị xoá ngay dưới đây.
# ==============================================================================
import itertools
T0 = globals().get('T0', time.time()); GIO = globals().get('GIO', 11.0)          # tự dừng trước giờ thứ GIO để không bị Kaggle cắt ở giờ 12
PAIRS = list(itertools.combinations(range(N_FOLDS), 2)); CAP = globals().get('CAP', list(range(len(PAIRS)))); SAP = 0.9; SEED0 = CFG['seed']; HOC = []
TEST.clear(); NODES['test'], CH['test'] = {}, []


def fold_data(p):
    """Thay hàm cùng tên của bậc thang: bỏ HAI phần. Ghi lại chủ đề thật sự được học để script nhãn mềm kiểm rò rỉ."""
    tr = {key: n for key, n in NODES['train'].items() if FOLD[key[0]] not in PAIRS[p]}
    held = {key: n for key, n in NODES['train'].items() if FOLD[key[0]] in PAIRS[p]}
    HOC[:] = sorted({a[0] for a in tr}); assert tr and held and not set(HOC) & {a[0] for a in held}
    return tr, held


def collapsed(d):
    return d['log'][-1]['loss'] > SAP * d['log'][0]['loss']


JOBS1 = [(run, p) for p in CAP for run in RUNS]; KEEP, T_RUN, xong = [], [], 0
for i, (run, p) in enumerate(JOBS1):
    ten = f'{run}_{PAIRS[p][0]}{PAIRS[p][1]}'; du = False; print(f'[V2] {ten}: bỏ phần {PAIRS[p][0]} và {PAIRS[p][1]} (cặp số {p}; "phần {p}" ở các dòng dưới là số thứ tự của cặp này)')
    for lan, them in (('', 0), ('_lai', 100)):
        f = f'v2_{DATASET}_T_{ten}{lan}.json'
        if have(f):
            print(f'[V2] {ten}{lan}: đã có file, bỏ qua')
        else:
            if T_RUN and time.time() - T0 + 1.2 * max(T_RUN) > GIO * 3600:
                print(f'[V2] sắp hết {GIO} giờ, dừng trước {ten}{lan}'); break
            t0 = time.time(); CFG['seed'] = SEED0 + 3000 + them; res, tst = train_run(run, p); CFG['seed'] = SEED0
            assert not any(q['test']['idx'] for q in tst['q'].values()), 'không được có dự đoán test'
            res.update(fold=None, pair=list(PAIRS[p]), hoc=list(HOC)); json.dump(res, open(os.path.join(OUT, f), 'w', encoding='utf-8'))
            T_RUN.append(time.time() - t0); left = len(JOBS1) - i - 1
            print(f'[V2] xong {ten}{lan} ({i + 1}/{len(JOBS1)}) trong {T_RUN[-1] / 60:.1f} phút | còn {left} lần, khoảng {left * np.mean(T_RUN) / 3600:.1f} giờ nữa')
        KEEP.append(f)
        if not collapsed(json.load(open(os.path.join(OUT, f), encoding='utf-8'))):
            du = True; break
        print(f'[V2] {ten}{lan} BỊ SẬP (loss gần như không giảm)' + (' -> chạy lại 1 lần với seed + 100' if not lan else ' LẦN NỮA, dừng ở đây, giữ cả hai file')); du = lan == '_lai'
    if not du:
        break
    xong += 1

zf = os.path.join(OUT, f'v2_{DATASET}_thay{"" if len(CAP) == len(PAIRS) else "_" + "".join(map(str, CAP))}.zip')
with zipfile.ZipFile(zf, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in KEEP:
        z.write(os.path.join(OUT, f), f)
print('\n' + '=' * 100)
if xong == len(JOBS1):
    print(f'VÒNG 2, BƯỚC A1 ({DATASET}): ĐỦ {xong} mạng thầy. Điểm dev in ở trên chỉ để theo dõi, KHÔNG phải kết quả.')
    print(f'TẢI VỀ (tab Output) đúng 1 file: {os.path.basename(zf)}  -> để nguyên file .zip vào results/g2_v2_dump/ (hoặc thư mục gốc repo)')
else:
    print(f'VÒNG 2, BƯỚC A1 ({DATASET}): CHƯA ĐỦ, mới {xong}/{len(JOBS1)} mạng. Tạo phiên mới, gắn Output của phiên này làm Input (Add Input -> Your Work), chạy lại: phần đã có được bỏ qua.')
print('=' * 100)
