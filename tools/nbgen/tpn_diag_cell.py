# ==============================================================================
# [TPN] CHẨN ĐOÁN TRÊN TEST (nhãn chỉ để ĐO) — dùng TEST đã tính ở cell COD (xác suất đã quy về không gian gốc)
#   Câu hỏi: sau khi chuẩn hoá cực, mô hình có đọc chiều Favor/Against từ NỘI DUNG không (thay vì theo vị trí)?
# ==============================================================================
_tr = json.load(open(config.train_path, 'r', encoding='utf-8'))
_train_cores = {tpn_normalize(x['target'])[0] for x in _tr}
_y, _P = TEST['y'], TEST['P']
_pred = _P.argmax(1)
_dep = np.array([len(x['sentences']) for x in TEST['raw']])
_seen = np.array([tpn_normalize(x['target'])[0] in _train_cores for x in TEST['raw']])
_neg = np.array([tpn_normalize(x['target'])[1] for x in TEST['raw']])
_m = np.isin(_y, [0, 1]) & np.isin(_pred, [0, 1])

print('\n' + '=' * 104)
print('[TPN] CHẨN ĐOÁN CHIỀU Favor/Against TRÊN TEST (nút có nhãn F/A và được đoán F/A)')
print(f'  Tổng: chiều đúng {100 * (_pred[_m] == _y[_m]).mean():.1f}% ({_m.sum()} nút)   [LRKF v1 không TPN: 52.7%]')
for nm, sel in (('target phủ định (反对X…)', _neg), ('target khẳng định', ~_neg),
                ('lõi target ĐÃ THẤY trong train', _seen), ('lõi target CHƯA thấy (zero-shot thật)', ~_seen)):
    s = _m & sel
    if s.sum():
        print(f'  {nm:<38}: {100 * (_pred[s] == _y[s]).mean():5.1f}% ({s.sum()} nút, {len({x["target"] for x, z in zip(TEST["raw"], sel) if z})} cây)')
print('  Theo độ sâu (chiều đúng | % đoán Favor / % Favor thật):')
for k in range(1, 7):
    s = _m & (_dep == k)
    if s.sum():
        pf = (_pred[(_dep == k) & np.isin(_pred, [0, 1])] == 0).mean()
        tf = (_y[(_dep == k) & np.isin(_y, [0, 1])] == 0).mean()
        print(f'    sâu {k}: {100 * (_pred[s] == _y[s]).mean():5.1f}% ({s.sum()}) | đoán Favor {100 * pf:3.0f}% / thật {100 * tf:3.0f}%')
_r = _dep == 1
print(f'  Bài gốc: nhãn thật {dict(collections.Counter(_y[_r].tolist()))} | đoán {dict(collections.Counter(_pred[_r].tolist()))}')
print('  (LRKF v1 không TPN: bài gốc đoán Against 44/45; sâu 2 đoán Favor 93%)')
_full = f1_score(_y, _pred, labels=[0, 1, 2], average=None, zero_division=0) * 100
for nm, sel in (('lõi ĐÃ THẤY', _seen), ('lõi CHƯA thấy', ~_seen)):
    g = f1_score(_y[sel], _pred[sel], labels=[0, 1, 2], average=None, zero_division=0) * 100
    print(f'  Macro-F1 trên cây có {nm:<13}: {g.mean():.2f} ({sel.sum()} nút)')
print('=' * 104)