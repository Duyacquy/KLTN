import re

# ==============================================================================
# [TPN] CHUẨN HOÁ CỰC CỦA TARGET (Target Polarity Normalization)
# Quan sát: ~51% mẫu train là cặp "soi gương" — CÙNG hội thoại được gán 2 lần với target "X" và "反对X",
# nhãn Favor/Against đảo ngược (2103/2104 cặp). Cùng một nội dung mang cả 2 nhãn -> mô hình không học được
# chiều từ nội dung. TPN: "反对X" -> lõi "X" + cực (−); mô hình học trên lõi với nhãn đã quy đổi;
# khi đánh giá đảo dự đoán VÀ nhãn về không gian gốc. Chỉ dựa vào CHỮ của target (đầu vào), không dùng nhãn.
# ==============================================================================
TPN_NEG = re.compile(r'^(反对|反感|不喜欢|讨厌|抵制|排斥|厌恶|不愿意|不支持|不赞成|拒绝|吐槽)')
TPN_POS = re.compile(r'^(支持|赞成|喜欢|建议|应当|应该)')


def tpn_normalize(target):
    """Trả (lõi, đảo?) — đảo = True nếu target mang tiền tố phủ định."""
    t = target.strip()
    m = TPN_NEG.match(t)
    if m and len(t) > len(m.group(0)):
        return t[len(m.group(0)):], True
    m = TPN_POS.match(t)
    if m and len(t) > len(m.group(0)):
        return t[len(m.group(0)):], False
    return t, False


def tpn_apply(content):
    """Sửa tại chỗ: target -> lõi, nhãn F/A đảo nếu cực âm; lưu cờ tpn_flip. Trả số mẫu bị đảo."""
    k = 0
    for x in content:
        core, flip = tpn_normalize(x['target'])
        x['target'], x['tpn_flip'] = core, flip
        if flip:
            k += 1
            if x['label'] in (0, 1):
                x['label'] = 1 - x['label']
    return k

