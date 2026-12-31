# -*- coding: utf-8 -*-
"""Danh sách chữ phủ định sẽ ĐÓNG BĂNG cho G7, so với các danh sách đã thử ở 14 (ZS-CSD, bộ đếm chữ). Không đọc test.
Sửa một chỗ ghi sai ở 14: dòng "chỉ chữ có trong tên chủ đề TRAIN" vẫn còn các chữ của danh sách cũ KHÔNG có ở tên chủ đề train (不喜欢, 不愿, 质疑...).
  chặt      : đúng những cụm của danh sách cũ + mở rộng có mặt trong tên chủ đề train
  đóng băng : cũng chỉ chữ có trong tên chủ đề train, nhưng lấy chữ gốc 不 và 没 thay cho từng cụm (不好, 不应, 不得...). Chọn TRƯỚC khi chạy script này."""
import sys
sys.argv = ['x', 'zscsd']; exec(open('tools/g6_loi/14_do_nhay.py', encoding='utf-8').read().split("mot('đủ danh sách', day)")[0])
CHAT, DONG_BANG = r'反对|反感|讨厌|排斥|不好|不应|没什么|不用|不得|禁止|取消|消除|不进|无用', r'不|没|反对|反感|讨厌|排斥|禁止|取消|消除|无用'
le = lambda S, rx: {t: len(re.findall(rx, t)) % 2 for t in set(S.t)}
for n, rx in (('chặt', CHAT), ('đóng băng', DONG_BANG)):
    print(f'   {n}: số chủ đề có số lẻ chữ phủ định khác với danh sách mở rộng: train {sum(le(T, rx)[t] != le(T, day)[t] for t in set(T.t))}/89, dev {sum(le(D, rx)[t] != le(D, day)[t] for t in set(D.t))}/45')
mot('đủ danh sách (như 13)', day); mot('chặt', CHAT); mot('đóng băng cho G7', DONG_BANG)
