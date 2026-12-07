

def curve_line(stsp, e, dev, test, trues):
    """[DIAG] Một dòng đường cong: dev / test / test chỉ dùng ℓ_n (log ℓ_n do stsp ghi trong lần đánh giá test vừa chạy)."""
    loc = f1_score(list(trues), stsp.log['local'], labels=[0, 1, 2], average='macro', zero_division=0)
    return (f'    [Đường cong] Epoch {e} | Dev F1 {100 * dev:.2f} | Test F1 {100 * test:.2f} | '
            f'Test ℓ_n {100 * loc:.2f}   (test chỉ để vẽ đường cong)')

