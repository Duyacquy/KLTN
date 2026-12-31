# KLTN — Zero-shot Conversational Stance Detection

Đề tài: phát hiện lập trường (Ủng hộ / Phản đối / Trung lập) của bình luận cuối trong hội thoại mạng xã hội, với chủ đề chưa gặp lúc huấn luyện (zero-shot). Không dùng LLM, chạy miễn phí trên Kaggle.

Dữ liệu: **ZS-CSD** (Weibo, tiếng Trung) và **Stanceosaurus** (Twitter, tiếng Anh).

## Hiện trạng (2026-12-31)

**Mục tiêu:** một giải pháp của riêng đề tài, sinh ra từ lỗi đo được của các baseline, hơn cả 3 baseline ở cả 2 bộ dữ liệu. LRKF chỉ là baseline.

### Đang làm gì

**Giải pháp 2: dạy một mạng bằng nhãn mềm** ([docs/GIAI_PHAP_2.txt](docs/GIAI_PHAP_2.txt)).
1. Huấn luyện 6 mạng **thầy**, mỗi mạng giữ một vai (đoán lập trường, đoán quan hệ cùng / khác phe...), rồi ghép lại.
2. Thầy chấm các bài thuộc **chủ đề mà thầy chưa học**, cho ra nhãn mềm, ví dụ "60% ủng hộ, 30% phản đối, 10% trung lập".
3. Một mạng **học trò** học nửa từ nhãn thật, nửa từ nhãn mềm. Hệ cuối chỉ là mạng học trò này.

Dữ liệu gốc không đổi: nhãn mềm chỉ dùng lúc dạy, còn chấm điểm luôn bằng nhãn thật.

### Đã biết gì

Vòng 1 chấm ngày 2026-12-29 ([docs/KET_QUA_G2_VONG1.txt](docs/KET_QUA_G2_VONG1.txt)), chênh lệch Macro-F1:

| Tiêu chí (chốt trước khi chạy) | Đạt khi | ZS-CSD | Stanceosaurus | TB | Kết quả |
|---|---|---|---|---|---|
| G1: 6 mạng theo vai so với 3 bản N0 giống nhau, trên train ngoài mẫu | cả 2 bộ > 0, TB ≥ +1.0 | +1.34 | −0.24 | +0.55 | **trượt** |
| G2: học nhãn mềm so với học nhãn thật, trên dev | cả 2 bộ > 0, TB ≥ +1.0, và hơn bản làm mượt đều | +1.68 | +2.95 | +2.31 | **đạt** |

Vòng 2 chấm ngày 2026-12-30 ([docs/G2_VONG2_THIET_KE.txt](docs/G2_VONG2_THIET_KE.txt) mục 13):

- **Nhãn mềm có ích thật** trên tập lớn hơn dev, không rò rỉ nhãn: hơn học nhãn thật +1.25 (ZS-CSD), +2.08 (Stanceosaurus). Qua cổng A, K2 đạt.
- **Test, mở đúng một lần, trung bình 3 seed.** Chênh lệch = học trò trừ baseline:

| So với | ZS-CSD (học trò 42.51) | Stanceosaurus (học trò 61.53) | TB hai bộ (học trò 52.02) |
|---|---|---|---|
| SITPCL | −0.91 [−3.88, +2.09] | +4.83 [+2.21, +7.71] | +1.96 [+0.05, +3.99] |
| Stanceosaurus baseline | +2.64 [+0.08, +5.32] | +4.88 [+2.87, +6.93] | +3.76 [+2.08, +5.50] |
| LRKF | −0.07 [−3.00, +2.77] | +3.21 [+0.74, +5.83] | +1.57 [−0.38, +3.45] |

- **Kết luận theo tiêu chí chốt trước (K1): một bộ.** Được viết "cao hơn cả 3 baseline ở Stanceosaurus; ở ZS-CSD thì không". Phải ghi kèm "thiết kế sau khi đã thấy test".
- ZS-CSD: vẫn chưa đoán được ủng hộ hay phản đối (đúng hướng 49.3%, như may rủi).

Giải thích giải pháp từ đầu cho người mới: [docs/GIAI_THICH_GIAI_PHAP_2.txt](docs/GIAI_THICH_GIAI_PHAP_2.txt).

### Đang ở bước nào

**Hệ cuối là học trò của Giải pháp 2, bảng test ở trên không đổi.**

Đã thử cải tiến bằng **học trò thế hệ hai** (học thêm các cách viết chủ đề ngược chiều): **không đạt**, chấm ngày 2026-12-31. Trên train ngoài mẫu, ZS-CSD 43.35 → 42.78, hiệu −0.57 [−1.99, +0.80]. Theo tiêu chí chốt trước thì dừng: không chạy Stanceosaurus, giữ học trò hiện tại ([docs/G2_THE_HE_HAI_THIET_KE.txt](docs/G2_THE_HE_HAI_THIET_KE.txt) mục 11).

**Đã phân tích lỗi còn lại** (train ngoài mẫu + dev, không đụng test; script và số đo ở `results/g4_phan_tich/`):
- ZS-CSD: nhầm phe 26.4% số bài trên dev (3 baseline 22.5–24.6), vẫn là lỗi lớn nhất. Nhãn mềm của thầy ở bộ này gần 50/50 về phe nên không dạy được phe.
- Stanceosaurus: ít nhầm phe hơn baseline, nhưng bỏ sót lập trường nhiều hơn (21.5% so với 15.2–17.6).
- Thông tin phe có trong chữ: đọc mù 237 bài ZS-CSD đúng phe 170/171. Người đọc là một mô hình ngôn ngữ lớn, chỉ dùng để chẩn đoán.
- Giả thuyết về nguyên nhân gốc: quá ít chủ đề độc lập để học (89 và 110), mạng nhớ "người này phe nào" thay vì đọc chủ đề.

**Đã thử "mỗi câu là một chủ đề" (G4): không đạt**, chấm ngày 2026-12-31 ([docs/G4_CAU_LAM_CHU_DE.txt](docs/G4_CAU_LAM_CHU_DE.txt) mục 8). Cho câu có lập trường đóng vai chủ đề để có hàng nghìn "chủ đề" học. So với đối chứng, trên chủ đề giữ lại:

| | ZS-CSD | Stanceosaurus |
|---|---|---|
| Macro-F1 | +0.14 [−0.83, +1.09] | −2.21 [−3.56, −0.92] |
| AUC đoán phe | 49.6 → 49.8 (như may rủi) | 72.0 → 71.1 |

Trượt cả ba tiêu chí chốt trước nên bỏ hướng này. Mạng khớp được các cặp câu đã học nhưng gặp hội thoại lạ vẫn đoán mò.

**Đã xem mỉa mai có phải chỗ khó của ZS-CSD không (G6): không** ([docs/G6_MIA_MAI_VA_LOI_SITPCL.txt](docs/G6_MIA_MAI_VA_LOI_SITPCL.txt)). Mỉa mai chiếm khoảng 23% số bài (đọc 200 bài, người đọc là một mô hình ngôn ngữ lớn), nhưng ở câu nói thẳng mạng cũng chọn phía như tung xu. Chỗ khó là nối chủ đề với phe.

**Bước kế tiếp: chạy G7 trên Kaggle, chưa có kết quả** ([docs/G7_DINH_HUONG_THEO_PHE.txt](docs/G7_DINH_HUONG_THEO_PHE.txt)). Dạy mạng câu này khen hay chê sự việc gốc, cộng điểm theo phe, rồi lật lại theo chữ phủ định trong tên chủ đề. Tiêu chí đã chốt trước. Thử trước bằng bộ đếm chữ thay PLM: ZS-CSD gộp +3.28 [+0.56, +6.03], nhưng riêng dev thì chưa tăng (−0.12).

Việc tiếp theo: chạy `g7-huong-zscsd.ipynb`, tải `g7_zscsd_huong.zip` về thư mục gốc repo, chấm bằng `tools/g7_local.py`. Hệ cuối hiện tại vẫn là học trò của Giải pháp 2.

**Ràng buộc:** mọi mạng, kể cả mạng thầy, dùng cùng PLM và cùng dữ liệu với baseline. Hướng cho thầy dùng PLM cỡ large đã bác vì lý do này ([docs/G2_CAI_TIEN_THAY_THIET_KE.txt](docs/G2_CAI_TIEN_THAY_THIET_KE.txt)).

Chi tiết và cách làm tiếp trên máy khác: [docs/NHAT_KY_2026-12-31.txt](docs/NHAT_KY_2026-12-31.txt) (hôm trước: [docs/NHAT_KY_2026-12-30.txt](docs/NHAT_KY_2026-12-30.txt)).

### Đã xong và điểm test

| Việc | Kết quả | Chi tiết |
|---|---|---|
| Chạy lại 3 baseline: SITPCL, Stanceosaurus baseline, LRKF | có dự đoán của nhiều seed ở cả 2 bộ | `results/{sitpcl,stbase,scd}_dump/` |
| Mổ xẻ module của 3 baseline | biết module nào hỏng ở đâu | [PHAN_TICH_MODULE](docs/PHAN_TICH_MODULE.txt) |
| M4: phe nào ủng hộ chủ đề | ZS-CSD trượt (61/134, như may rủi), Stanceosaurus qua (112/123); đã dừng | [KET_QUA_M4](docs/KET_QUA_M4.txt) |
| Bậc thang N0 – N5 | dạy trực tiếp quan hệ cùng / khác phe có ích cho việc đoán quan hệ; luận điểm chính **không đạt** (ZS-CSD +3.55, Stanceosaurus −1.83) | [KET_QUA_BAC_THANG](docs/KET_QUA_BAC_THANG.txt) |
| Giải pháp 1 (E – O – R), mở test 2026-12-28 | **không đạt**, chưa vượt được baseline | [KET_QUA_TEST](docs/KET_QUA_TEST.txt) |
| Giải pháp 2, vòng 1 | chưng cất về một mạng có ích ở cả 2 bộ trên dev; 6 mạng theo vai chưa hơn 3 bản N0 giống nhau | [KET_QUA_G2_VONG1](docs/KET_QUA_G2_VONG1.txt) |
| Giải pháp 2, vòng 2, mở test 2026-12-30 | cao hơn cả 3 baseline ở Stanceosaurus; ở ZS-CSD thì không | [G2_VONG2_THIET_KE](docs/G2_VONG2_THIET_KE.txt) mục 13 |
| Học trò thế hệ hai, bước 1 (ZS-CSD) | **không đạt** (−0.57), đã dừng | [G2_THE_HE_HAI_THIET_KE](docs/G2_THE_HE_HAI_THIET_KE.txt) mục 11 |
| G4: mỗi câu là một chủ đề | **không đạt** (ZS +0.14, Stance −2.21), đã bỏ | [G4_CAU_LAM_CHU_DE](docs/G4_CAU_LAM_CHU_DE.txt) mục 8 |

Macro-F1 trên test (trung bình các bản):

| Hệ | ZS-CSD | Stanceosaurus |
|---|---|---|
| SITPCL | 43.42 | 56.70 |
| Stanceosaurus baseline | 39.87 | 56.64 |
| LRKF | 42.58 | 58.32 |
| N0 (mốc tự làm) | 42.12 | 58.56 |
| E – O – R | 41.49 | 57.02 |
| **Học trò (Giải pháp 2)** | **42.51** | **61.53** |

Test đã mở cho Giải pháp 1 (2026-12-28) và Giải pháp 2 (2026-12-30). Không chấm thêm hệ nào trên test để chọn phương pháp.

**Đọc gì trước:**
1. [docs/HUONG_MOI_KLTN.txt](docs/HUONG_MOI_KLTN.txt): nhật ký hướng đi của khóa luận. Giải pháp đang làm: [docs/GIAI_PHAP_2.txt](docs/GIAI_PHAP_2.txt); giải pháp 1 (E – O – R, không đạt trên test): [docs/GIAI_PHAP_MOI.txt](docs/GIAI_PHAP_MOI.txt).
   Kết quả M2 đã chạy và phân tích M3 nằm ở [docs/KET_QUA_M2_M3.txt](docs/KET_QUA_M2_M3.txt).
   Module **M1** (có lập trường / trung lập). M1 cũ đã chạy và trượt: [docs/KET_QUA_M1.txt](docs/KET_QUA_M1.txt); phân tích lại (R1/R2): [docs/M1_PHAN_TICH.txt](docs/M1_PHAN_TICH.txt) mục 10.
   M1 v2 bước 1 đã chạy: [docs/KET_QUA_M1V2.txt](docs/KET_QUA_M1V2.txt) (mục 7 = kiểm định M1 bù cho LRKF: tăng Stance có ý nghĩa, ZS trượt).
   Tổng hợp cho báo cáo môn Dự án công nghệ (LRKF + SCD): [docs/TONG_HOP_KLTN_LRKF.txt](docs/TONG_HOP_KLTN_LRKF.txt).
2. [docs/GIAI_THICH_GIAI_PHAP.txt](docs/GIAI_THICH_GIAI_PHAP.txt): giải thích từ đầu cho người mới: bài toán, LRKF, SCD, STSP, code M2 (Phần 13), cặp soi gương + code M1 + R1/R2 (Phần 14).
3. [docs/HANDOFF_STSP.txt](docs/HANDOFF_STSP.txt): nhật ký đầy đủ mọi thí nghiệm cũ, kèm số liệu.

---

## Cấu trúc thư mục

```
KLTN/
├── README.md                  ← file này
├── docs/                      ← ghi chú, nhật ký, giải thích (đọc bằng mắt)
├── papers/                    ← bài báo tham khảo (PDF)
├── data/                      ← dữ liệu gốc và dữ liệu đã dựng lại
├── notebooks/                 ← notebook chạy trên Kaggle, chia theo hướng làm (đánh số theo thời gian)
│   ├── 00_baselines/          ← baseline: BERTweet, SITPCL
│   ├── 01_lrkf/               ← LRKF (port LLM-CRAN không LLM) + các biến thể / cải tiến
│   ├── 02_stsp/               ← STSP: lan truyền lập trường giữa các lượt (đã dừng)
│   ├── 03_cod_tpn/            ← COD (giải mã theo phe) và TPN (chuẩn hoá target) (đã dừng)
│   ├── 04_scd/                ← LRKF + SCD: giải pháp dùng cho báo cáo tiến độ
│   ├── 05_ablation/           ← ablation LRKF: bỏ từng luồng LKL / CRL / LRL
│   ├── 10_m2/                 ← HƯỚNG MỚI: module M2 (cùng phe / khác phe)
│   ├── 11_m1/                 ← HƯỚNG MỚI: module M1 (có lập trường / trung lập)
│   ├── 12_m4/                 ← HƯỚNG MỚI: module M4 (phe nào ủng hộ chủ đề)
│   ├── 13_bac_thang/          ← HƯỚNG MỚI: thí nghiệm bậc thang N0 - N5
│   ├── 14_giai_phap_2/        ← GIẢI PHÁP 2, vòng 1: đối chứng N0 × 3 và chưng cất về một mạng
│   ├── 15_giai_phap_2_vong2/  ← GIẢI PHÁP 2, vòng 2: mạng thầy không rò rỉ, rồi học trò
│   ├── 16_cau_lam_chu_de/     ← G4: mỗi câu là một chủ đề (không đạt)
│   └── 17_dinh_huong/         ← G7: câu này khen hay chê sự việc gốc (CHƯA CHẠY)
├── tools/
│   ├── nbgen/                 ← script SINH notebook + các cell code dùng chung
│   ├── m1_*.js, m2_local.js, m3_*.js ← phân tích local (CPU, node) từ file dump
│   └── scd_local.py           ← thử biến thể SCD trên CPU từ file dump
└── results/
    ├── scd_dump/              ← xác suất dự đoán xuất từ notebook SCD (dùng cho phân tích local)
    ├── m2_dump/               ← xác suất M2 + output phân tích M2/M3
    ├── m1_dump/               ← (chờ) xác suất M1 từ notebook 11_m1
    └── m4_dump/               ← điểm hướng M4 từ notebook 12_m4 + mốc B3, B4
```

---

## docs/

| File | Nội dung |
|---|---|
| `M1V2_DE_XUAT.txt`, `M1V2_BUOC1.txt` | M1 v2: đề xuất (R1/R2, phép thử quỹ đạo) + bước 1 (trí nhớ đọc cả chuỗi): code, dữ liệu, tiêu chí chốt trước |
| `M4_THIET_KE.txt` | M4 (phe nào ủng hộ chủ đề): thiết kế, phép thử trước, tiêu chí chốt trước, cách chạy — đã chạy, kết quả ở `KET_QUA_M4.txt` |
| `KET_QUA_M1.txt` | Kết quả M1 (Kaggle + local), đối chiếu tiêu chí, trộn với LRKF, chẩn đoán vì sao thua, lựa chọn tiếp |
| `KET_QUA_M1V2.txt` | Kết quả M1 v2 bước 1 (3 seed), đối chiếu H1–H3, so LRKF; mục 6: phân tích bổ trợ M1 × LRKF + tiêu chí HC1/HC2; mục 7: kết quả kiểm định (HC1 đạt, HC2 trượt) |
| `KET_QUA_M4.txt` | Kết quả M4: ZS trượt cổng G0 (61/134), Stance qua (112/123); không mở test; chẩn đoán + hướng tiếp |
| `GIAI_PHAP_MOI.txt` | **Giải pháp đầu cuối E – O – R của khóa luận (đề xuất, không dùng LRKF)**: lỗi đo được → module, kết quả thăm dò trên dev, việc còn lại |
| `KET_QUA_E.txt` | Thử nâng module E: E sai kiểu gì, 7 ý tưởng đã thử (không đạt), vì sao chỗ tăng thực tế nhỏ, bước thay thế |
| `PHAN_TICH_MODULE.txt` | Mổ xẻ module của LRKF, SITPCL, Stanceosaurus baseline: làm được gì, hỏng ở đâu, module thay thế, thí nghiệm bậc thang đề xuất |
| `BAC_THANG_THIET_KE.txt` | Thiết kế thí nghiệm bậc thang N0-N5: mỗi bậc đổi một thứ, thước đo riêng, độ nhạy, tiêu chí chốt trước (đã chạy) |
| `KET_QUA_BAC_THANG.txt` | Kết quả bậc thang: dạy trực tiếp quan hệ đạt ở cả 2 bộ, luận điểm chính KHÔNG đạt (ZS +3.55, Stance −1.83); việc sửa mốc N0 bị sập |
| `DONG_BANG_HE.txt` | Đóng băng hệ E - O - R: tham số, bảng chính, tiêu chí mở test T1 - T4, những gì trên test đã từng bị nhìn (đã duyệt, đã mở test) |
| `KET_QUA_TEST.txt` | Kết quả test của E - O - R: KHÔNG ĐẠT; kiểm lại độc lập, lan truyền niềm tin không hội tụ ở ZS, những gì vẫn viết được |
| `GIAI_PHAP_2.txt` | Đề xuất giải pháp 2 (đã duyệt, vòng 1 đã xong): chuyên gia theo vai, phiếu có dấu, chưng cất về một mạng; tiêu chí G1, G2 |
| `KET_QUA_G2_VONG1.txt` | Kết quả giải pháp 2, vòng 1: G1 TRƯỢT, G2 ĐẠT; lỗi phép tự kiểm đã sửa trong script chấm; vướng mắc của thiết kế vòng 2 |
| `G2_VONG2_THIET_KE.txt` | Thiết kế giải pháp 2, vòng 2 (xong: qua cổng A, K2 đạt, K1 = một bộ; kết quả ở mục 13): kiểm chưng cất trên train ngoài mẫu, không rò rỉ nhãn; bảng chính so với 3 baseline trên test (mục 12); tiêu chí K1, K2, độ nhạy |
| `GIAI_THICH_GIAI_PHAP_2.txt` | Giải thích giải pháp 2 từ đầu cho người mới, kèm hỏi đáp |
| `G2_THE_HE_HAI_THIET_KE.txt` | Thiết kế học trò thế hệ hai (bước 1 = ZS-CSD): KHÔNG ĐẠT, đã dừng; tiêu chí chốt trước, kết quả ở mục 11 |
| `G4_CAU_LAM_CHU_DE.txt` | Thiết kế, tiêu chí và kết quả G4 "mỗi câu là một chủ đề": KHÔNG ĐẠT, đã bỏ |
| `G5_TIM_HUONG.txt` | Các ý thử nhanh sau khi G4 trượt (gộp epoch, gộp seed, độ tin cậy) và đề xuất bộ dữ liệu thứ ba: CHƯA DUYỆT |
| `G6_MIA_MAI_VA_LOI_SITPCL.txt` | Phân tích lỗi ZS-CSD: mỉa mai và bốn loại lỗi của bài SITPCL; chỗ khó chính là nối chủ đề với phe |
| `G7_DINH_HUONG_THEO_PHE.txt` | Thiết kế, tiêu chí và cách chạy G7: dạy khen/chê sự việc gốc rồi định hướng theo phe. Chưa chạy GPU |
| `G2_CAI_TIEN_THAY_THIET_KE.txt` | ĐÃ BÁC: cho thầy dùng PLM cỡ large, không công bằng với baseline. Các phép thử trên máy ở mục 1 - 2 vẫn dùng được |
| `NHAT_KY_2026-12-31.txt` | Nhật ký ngày 2026-12-31: học trò thế hệ hai và G4 không đạt, phân tích mỉa mai, soạn xong G7; cách làm tiếp |
| `NHAT_KY_2026-12-30.txt` | Nhật ký ngày 2026-12-30: xong vòng 2, mở test, soạn học trò thế hệ hai; cách làm tiếp |
| `NHAT_KY_2026-12-29.txt` | Nhật ký ngày 2026-12-29: chấm vòng 1, thiết kế và code vòng 2 của giải pháp 2, các bước làm tiếp |
| `TONG_HOP_KLTN_LRKF.txt` | Tổng hợp toàn bộ đề tài (bài toán, dữ liệu, LRKF, SCD, kết quả, phân tích) để viết báo cáo môn Dự án công nghệ |
| `M1_THIET_KE.txt` | Thiết kế M1: động lực (trần), quyết định thiết kế từ phân tích, biến thể, mốc, **tiêu chí giữ/bỏ chốt trước**, cách chạy |
| `M1_PHAN_TICH.txt` | Bài có lập trường / trung lập khác nhau ở đâu (cấu trúc, văn bản, theo người dùng; ZS + Stance), LRKF sai ở đâu |
| `KET_QUA_M2_M3.txt` | Số liệu đầy đủ của M2 (Kaggle, 3 seed, từng seed), bootstrap, thử M3 chia phe và pipeline (phân tích local) |
| `HUONG_MOI_KLTN.txt` | Hướng mới (từ 2026-12-08): khó khăn của bài toán, phân rã M1–M4, nhãn cặp cho M2, M2 đã viết / chờ chạy, việc tiếp theo |
| `GIAI_THICH_GIAI_PHAP.txt` | Bài giảng cho người chưa biết gì: Phần 1–10 (bài toán → LRKF → SCD → kết quả → câu hỏi của cô), Phần 11 STSP, Phần 13 code M2, Phần 14 cặp soi gương + code M1 |
| `HANDOFF_STSP.txt` | Nhật ký thí nghiệm 2026-12-03 → 12-08 (mục 8l: tóm tắt LRKF+SCD; mục 9: chuyển sang hướng mới) |

## papers/

| File | Bài báo |
|---|---|
| `2506.21053v2.pdf` | LLM-CRAN (Niu et al., 2025): bài gốc mà LRKF lấy ý tưởng kiến trúc |
| `2025.findings-acl.168.pdf` | Bài ACL Findings 2025 về zero-shot conversational stance detection (dataset ZS-CSD, baseline SITPCL) |
| `2022.emnlp-main.138.pdf` | Stanceosaurus (EMNLP 2022): bài giới thiệu dataset |

## data/

| Thư mục | Nội dung |
|---|---|
| `ZS-CSD/` | Dataset ZS-CSD, `{train,dev,test}_data.json`. Đây là git submodule/link, **trên máy có thể trống**; bản dùng thật nằm trên Kaggle |
| `Stanceosaurus/` | Link tới repo gốc Stanceosaurus (có thể trống) |
| `Stanceosaurus-data-main/` | Dữ liệu gốc Stanceosaurus (Excel, JSON) |
| `Stanceosaurus_reconstructed_dialogues/` | Hội thoại dựng lại từ Stanceosaurus (cửa sổ 6 lượt), `{train,dev,test}_conversations.json`; cách dựng: `RECONSTRUCTION_METHOD.txt` |

Notebook tự tìm dữ liệu ở `/kaggle/input/**`, thư mục hiện tại hoặc `D:/KLTN/**`, nên không cần sửa đường dẫn sau khi chuyển dữ liệu vào `data/`.

---

## notebooks/: notebook nào làm gì

Số là Macro-F1 trên test, dạng **ZS-CSD / Stanceosaurus**. "Sinh bởi" là script trong `tools/nbgen/`; notebook không ghi thì được viết tay.

### 00_baselines: mốc so sánh
| Notebook | Nội dung | Kết quả |
|---|---|---|
| `stbase-{zscsd,stance}-seed{42,1234,2025}` | Baseline Stanceosaurus tái hiện THEO BÀI BÁO (cặp câu claim / bài + bài cha + tiêu đề, CB focal loss, 10 epoch, Adam, batch 8; Stance bertweet-base 128, ZS chinese-roberta 256). Siêu tham số cố định, không chỉnh: LR 3e-5 (Stanceosaurus 2.0), β 0.9999, γ 1.0 (code Baheti/ToxiChat). Code chung `tools/nbgen/stbase_cell.py`, sinh bằng `tools/nbgen/make_stbase.py`; tổng hợp `node tools/baseline_seeds.js results/stbase_dump` | 3 seed: ZS **39.87 ± 0.50**, Stance **56.64 ± 0.98** (`results/stbase_seeds_output.txt`) |
| `bertweet-with-stanceosaurus` | Baseline BERTweet bản cũ (cấu hình theo dataset: focal có trọng số, LR 2e-5, batch 32, patience 4; thay bằng `stbase-*`) | 42.14 / 57.25 (dòng "Stanceosaurus baseline" trong bảng chính) |
| `sitpcl-{zscsd,stance}-seed{42,1234,2025}` | SITPCL tái hiện ĐÚNG code gốc repo ZS-CSD (20 epoch, không early stopping, CE; Stance chỉ đổi backbone BERTweet + prompt dịch + cắt 128); xuất `sitpcl_dump_*.json` -> `results/sitpcl_dump/`, tổng hợp `node tools/baseline_seeds.js` (= `tools/sitpcl_seeds.js`). Bản seed 1234/2025 sinh từ seed 42 bằng `tools/nbgen/make_sitpcl_seeds.py` | **TB 3 seed: ZS 43.42 / Stance 56.70** (`results/sitpcl_seeds_output.txt`) |
| `sitpcl-with-stanceosaurus` | SITPCL bản cũ (cấu hình theo dataset; thay bằng dòng trên) | 39.64 / 43.14 |
| `sitpcl-fot-sparsemax-with-{zscsd,stanceosaurus}` | SITPCL + FoT + Sparsemax | 44.71 / 36.98 |
| `sitpcl-fot-entmax-evidence-with-stanceosaurus` | Biến thể entmax + evidence | – |

### 01_lrkf: LRKF (Lightweight Relational Knowledge Fusion)
| Notebook | Nội dung | Kết quả |
|---|---|---|
| `relational-knowledge-fusion-with-{zscsd,stanceosaurus}` | **LRKF v1**: bản gốc, nền của hầu hết thí nghiệm sau | 45.61 / 61.80 (lần chạy khác 45.15 / 60.89) |
| `rkf-stance-A-edgetyping` | A: kiểu cạnh học được | – / 58.84 (bỏ) |
| `rkf-stance-B-sil` | B: + luồng cạnh người nói (SIL) | – / 61.89 |
| `rkf-stance-C-paperlayers`, `rkf-zscsd-C-paperlayers` | **LRKF v2** (RKF-C): 3 lớp đúng công thức bài gốc | 42.92 / 63.06 |
| `rkf-stance-{D,E,F,G}-*`, `rkf-zscsd-G-paper-shl` | C + SIL / CAL / SIL+CAL / SHL | chưa ghi kết quả |
| `spark-pipeline` | SPARK: gộp nhiều cải tiến một lúc | 44.42 / 51–54 (thất bại). Sinh bởi `build_nb.py` |
| `lrkf-v1-wa-zscsd` | SWA / WiSE-FT trên LRKF v1 | không giúp. `make_wa_diag.js` |
| `lrkf-srl-{zscsd,stance}` | P1: kiểu cạnh theo người nói (SRL) + SCD | 41.77 / 60.48 (không giữ). `make_srl.js` |
| `lrkf-le-{zscsd,stance}` | P2: thêm cạnh xa (bài gốc, cùng người) + SCD | 44.52 / 59.65 (không giữ). `make_lre.js` |

Script sinh các bản rkf-*: `make_exps.py` (A, B), `make_exp_c.py`, `make_exp_de.py` (D, E, F), `make_exp_g.py` (G + port ZS).

### 02_stsp: STSP (lan truyền lập trường giữa các lượt), đã dừng
| Notebook | Nội dung | Kết quả |
|---|---|---|
| `stsp-pipeline` | STSP v1: lan truyền từ lượt cha + lượt cùng người | bỏ sớm |
| `stsp2-{zscsd,stance}` | STSP v2 bản đầu (nền LRKF v2) | 41.04 / 61.56. `make_stsp2.py` |
| `stsp2-s1-*` | S1: + prior quan hệ người nói | 42.79 / 60.41. `make_stsp2_s1.py` |
| `stsp2-s3-*` | S3: lan truyền chỉ Favor/Against | 42.35 / 62.27. `make_stsp2_s3.py` |
| `stsp2-oracle-*` | Oracle (nhãn thật lượt trước, chỉ chẩn đoán) | ZS rule 50.80 |
| `stsp2-s4-*` | S4: luật người nói với nguồn dự đoán | 44.32 / 61.02 (dev tắt luật). `make_stsp2_s4.py` |
| `stsp2-crf-zscsd`, `stsp2-s2-stance` | CRF lúc test (ZS); β = 0.2 (Stance) | 41.96 / 60.48. `make_stsp2_crf_s2.js` |
| `stsp2-v1-zscsd` | STSP S3 trên nền LRKF v1 | 41.90. `make_stsp2_v1_zscsd.js` |
| `stsp2-v1-{noaux,auxonly}-zscsd` | Ablation 2×2 | 41.42 / 43.15. `make_stsp2_v1_ablation.js` |
| `stsp2-v1-diag-zscsd` | Chẩn đoán: hướng F/A chỉ đúng ~48–50% | `make_wa_diag.js` |
| `stsp2-v1-{anchor,relsup}-zscsd` | Giải mã theo neo; + giám sát quan hệ | không cải thiện. `make_anchor.js` |

### 03_cod_tpn: đã dừng (tiền thân của SCD)
| Notebook | Nội dung | Kết quả (ZS) |
|---|---|---|
| `cod-zscsd`, `cod-nli-zscsd` | COD: giải mã theo phe + 1 bit hướng/cây (+ NLI) | 43.89 / 46.48. `make_cod.js` |
| `tpn-v1-zscsd`, `tpn-v2-zscsd` | TPN: chuẩn hoá target âm (cặp soi gương) | 44.85 / 41.68. `make_tpn.js` |

### 04_scd: LRKF + SCD (giải pháp cho báo cáo tiến độ)
| Notebook | Nội dung | Kết quả |
|---|---|---|
| `scd-{zscsd,stance}` | LRKF v1 + SCD (Social-Consistency Decoding, lúc suy luận); xuất `scd_dump_*.json` | 45.61 → **46.19** / 61.80 → **63.24** (1 seed, patience cũ). Bản `-seed{N}` + bản gốc: 3 seed {42, 1234, 2025}, patience 3, **chờ chạy**; tổng hợp `tools/scd_seeds.py`. `make_scd.js` |

### 05_ablation: ablation LRKF (bỏ từng luồng)
| Notebook | Nội dung | Kết quả |
|---|---|---|
| `lrkf-ablation-{zscsd-seed1234,stance-seed42}-no{LKL,CRL,LRL}` | LRKF của bảng chính (ZS `04_scd/scd-zscsd-seed1234`, Stance `04_scd/scd-stance-unified-seed42`), bỏ 1 luồng (`drop_stream`): luồng đó không tính, phần của nó trong vector ghép 3×768 nhân 0; giữ đủ module để chuỗi ngẫu nhiên như bản đầy đủ. Không chạy SCD. Xuất `abl_dump_*.json` -> `results/ablation_dump/`; tổng hợp `node tools/lrkf_ablation.js`. Sinh bởi `py -X utf8 tools/nbgen/make_lrkf_ablation.py` | **chờ chạy** (đầy đủ: 45.61 / 58.98) |

### 10_m2: hướng mới, module M2
| Notebook | Nội dung | Kết quả |
|---|---|---|
| `m2-pair-{zscsd,stance}` | Cross-encoder cặp cha–con: cùng phe / khác phe; 3 biến thể × 3 seed; xuất `m2_dump_*.json` | pair+ctx: cặp mF1 70.87 / 75.10, AUC 80.52 / 82.34 (vượt rõ LRKF và luật đa số). `make_m2.js` + `m2_pair.py` |

### 11_m1: hướng mới, module M1
| Notebook | Nội dung | Kết quả |
|---|---|---|
| `m1-chain-{zscsd,stance}` | M1 v2 bước 1: `tgt+par` (chạy lại) / `ctx-all` / `chain` (GRU đọc cả chuỗi) × 3 seed; xuất `m1v2_dump_*.json` | đã chạy: `docs/KET_QUA_M1V2.txt`. `make_m1v2.js` + `m1_chain.py` |
| `m1-presence-{zscsd,stance}` | Cross-encoder [chủ đề (+cha, +ông)] [SEP] [bài cuối]: có lập trường / trung lập; 3 biến thể × 3 seed; xuất `m1_dump_*.json` | AUC test (ensemble) 69.46 / 81.70 vs LRKF 73.73 / 82.67: **trượt** tiêu chí; trộn với LRKF: St AUC +1.42. Xem `docs/KET_QUA_M1.txt`. `make_m1.js` + `m1_presence.py` |

### 12_m4: hướng mới, module M4
| Notebook | Nội dung | Kết quả |
|---|---|---|
| `m4-camp-{zscsd,stance}` | Bộ chấm hướng (chủ đề + cha, bài): `bai` (loss từng bài) / `phe` (+ loss so trung bình 2 phe), chia chéo 5 phần; xuất `m4_dump_*.json`, `m4_test_*.json` | ZS 61/134 chủ đề đúng hướng = may rủi, **trượt** cổng G0; Stance 112/123, qua. Không mở test: `docs/KET_QUA_M4.txt`. `make_m4.js` + `m4_data.py` + `m4_camp.py`; thiết kế `docs/M4_THIET_KE.txt` |

---

### 13_bac_thang: thí nghiệm bậc thang

Thiết kế + tiêu chí: `docs/BAC_THANG_THIET_KE.txt`. Sinh từ `tools/nbgen/make_bt.js`.

| Notebook | Nội dung |
|---|---|
| `bt-A-{zscsd,stance}` | N0 (kiểu cũ: đọc riêng, trộn vector, softmax 3 lớp) và N1 (tách câu hỏi "có lập trường không?"), 15 lần huấn luyện |
| `bt-B-{zscsd,stance}` | N2 (dạy trực tiếp quan hệ) và N3 (đọc chung hai câu), 15 lần huấn luyện |
| `bt-sua-N0-stance` | Huấn luyện lại đúng 1 lần N0 phần 2 của Stance (lần gốc bị sập), seed 144; quy tắc: `docs/KET_QUA_BAC_THANG.txt` mục 3 |

### 14_giai_phap_2: giải pháp 2, vòng 1
| Notebook | Nội dung |
|---|---|
| `g2-zscsd.ipynb`, `g2-stance.ipynb` | V1: N0 thêm 2 seed × 5 phần. V2: một mạng học nhãn thật / nhãn mềm ngoài chủ đề / làm mượt đều, 3 seed. 19 lần huấn luyện mỗi notebook. Đã chạy: `docs/KET_QUA_G2_VONG1.txt` |

Sinh lại: `python -X utf8 tools/nbgen/g2_soft.py` rồi `node tools/nbgen/make_g2.js`. Thiết kế và tiêu chí: `docs/GIAI_PHAP_2.txt`.

### 15_giai_phap_2_vong2: giải pháp 2, vòng 2
| Notebook | Nội dung |
|---|---|
| `v2-thay-{zscsd,stance}.ipynb` | A1: 6 mạng của bậc thang × 10 cặp phần bị bỏ ra = 60 lần huấn luyện mỗi notebook. Đã chạy |
| `v2-tro-{zscsd,stance}.ipynb` | A3: 5 phần × 3 bản × {nhãn mềm, làm mượt đều} = 30 lần. Đã chạy |
| `v2-hai-zscsd.ipynb` | Học trò thế hệ hai, bước 1: 5 phần × 3 bản = 15 lần. Đã chạy, không đạt |

Sinh: `node tools/nbgen/make_v2.js thay`, và sau A1: `python -X utf8 tools/v2_soft.py` rồi `node tools/nbgen/make_v2.js tro`. Thế hệ hai: `node tools/nbgen/make_v2.js hai`. Thiết kế và tiêu chí: `docs/G2_VONG2_THIET_KE.txt`, `docs/G2_THE_HE_HAI_THIET_KE.txt`.

### 16_cau_lam_chu_de: mỗi câu là một chủ đề
| Notebook | Nội dung |
|---|---|
| `g4-cau-{zscsd,stance}.ipynb` | 18 lượt × 2 nhánh (`goc` đối chứng, `cau` thêm câu làm chủ đề) = 36 mạng mỗi notebook. Không đọc file test. Đã chạy, không đạt |

Sinh: `node tools/nbgen/make_g4.js`. Thiết kế và tiêu chí: `docs/G4_CAU_LAM_CHU_DE.txt`.

### 17_dinh_huong: khen hay chê sự việc gốc

| Notebook | Nội dung |
|---|---|
| `g7-huong-{zscsd,stance}.ipynb` | 5 phần × 3 seed × 2 nhánh (`cung_chieu`, `nhu_cu` đối chứng) = 30 mạng nhỏ. Không đọc file test. Chạy ZS-CSD trước; Stanceosaurus chỉ chạy khi ZS đạt C1 và C2. CHƯA CHẠY |

Sinh: `node tools/nbgen/make_g7.js`. Thiết kế và tiêu chí: `docs/G7_DINH_HUONG_THEO_PHE.txt`.

## tools/

### tools/nbgen/: sinh notebook
Notebook **không sửa tay**. Sửa script hoặc cell code dùng chung, rồi sinh lại (chạy từ gốc repo):
```
node tools/nbgen/make_m2.js        # ví dụ: sinh lại notebooks/10_m2/*
```
- `paths.js`: quy tắc notebook nào nằm ở thư mục nào. **Thêm notebook với tiền tố mới thì thêm luật vào đây.**
- `make_*.js` / `make_*.py`: mỗi script tạo một nhóm notebook (xem cột "Sinh bởi" ở trên). Script `.py` là bản cũ; máy hiện tại không có Python nên dùng `node`.
- Cell code dùng chung (được chèn vào notebook):

| File | Dùng trong |
|---|---|
| `m1_presence.py` | toàn bộ code M1 |
| `m1_chain.py` | toàn bộ code M1 v2 bước 1 |
| `m2_pair.py` | toàn bộ code M2 |
| `scd_cell.py`, `scd_adapter_{zscsd,stance}.py` | cell SCD (giống hệt ở mọi notebook) + phần đọc dữ liệu riêng từng dataset |
| `cod_cell.py`, `nli_cell.py` | COD, NLI zero-shot |
| `tpn_helpers.py`, `tpn_diag_cell.py` | TPN |
| `crf_cell_zscsd.py`, `anchor_decode_cell.py`, `diag_cell_zscsd.py`, `diag_helpers.py` | CRF, anchor, chẩn đoán STSP |
| `wa_helpers.py`, `wa_run_block.py`, `wa_summary_cell.py` | SWA / WiSE-FT |
| `smoke.py`, `smoke_v1.py`, `smoke_zs.py` | chạy thử notebook trên CPU với mô hình tí hon (cần Python) |

### tools/m2_local.js
Phân tích M2 + thử M3 (chia phe) và pipeline trên CPU, ghép `results/m2_dump` với `results/scd_dump`:
```
node tools/m2_local.js            # hoặc: node tools/m2_local.js zscsd
```

### Phân tích local khác (node, chạy từ gốc repo)
| Script | Làm gì | Output |
|---|---|---|
| `m3_diag.js` | chẩn đoán M3: độ dư đồ thị, độ chính xác cạnh trước/sau, khởi tạo lại, trần gộp người dùng | `results/m2_dump/m3_diag_output.txt` |
| `m3_damage.js [dev|test]` | lỗi cạnh theo độ sâu, người dùng bị chia sai | (in ra màn hình) |
| `m3_bootstrap.js` | bootstrap theo target cho hiệu độ thuần M2 − luật | `results/m2_dump/m3_bootstrap_output.txt` |
| `m1_analysis.js` | đặc điểm có lập trường / trung lập (cấu trúc 2 dataset, văn bản Stance), LRKF sai ở đâu | `results/m1_analysis_output.txt` |
| `m1_rethink.js` | phân tích lại M1: nguồn thông tin, lỗi chung LRKF/M1, ví dụ, kế thừa/trôi chủ đề | `results/m1_rethink_output.txt` |
| `m1_pretest.js [--dump= --variant=]` | thông tin "quỹ đạo chuỗi" có cộng thêm vào LRKF + M1 không | `results/m1_pretest_output.txt` |
| `m1_analysis_zs.js` | đặc điểm văn bản ZS + kiểm tra S2 | `results/m1_analysis_zs_output.txt` |
| `lrkf_ablation.js [thư mục]` | ablation LRKF: từng bản bỏ luồng so với LRKF đầy đủ của bảng chính, Δ Macro-F1 + bootstrap theo target | (in ra màn hình) |
| `m1_local.js` | mốc M1 (luật, LRKF, đặc trưng thủ công); khi có `results/m1_dump/m1_dump_*.json` (gộp mọi file): M1 từng biến thể, ensemble, theo độ sâu, bootstrap, ghép vào LRKF | `results/m1_baselines_output.txt` |

### tools/scd_local.py
Thử các biến thể SCD (SCD-Bayes, causal, bootstrap theo target) trên CPU:
```
python -X utf8 tools/scd_local.py results/scd_dump/scd_dump_zh_LRKFv1_seed1234.json
python -X utf8 tools/scd_seeds.py                     # LRKF vs LRKF+SCD, TB ± std qua các seed (gom theo patience)
python -X utf8 tools/m1v2_complement.py               # M1 v2 × LRKF: nhóm nào bên nào đúng, ghép trên dev (cần data/ZS-CSD/*.json)
python -X utf8 tools/m1_hc_test.py                    # kiểm định HC1/HC2: LRKF ⊕ M1 vs LRKF, vs LRKF ⊕ LRKF -> results/m1_hc_output.txt
python -X utf8 tools/m4_local.py                      # M4: cổng G0, H1, H2 trên train ngoài mẫu + dev (--mo-test, --hm3: xem đầu file)
python -X utf8 tools/bt_local.py                      # bậc thang N0 - N5: bảng + tiêu chí (cần 4 file zip trong results/bt_dump/)
python -X utf8 tools/bt_diag.py                       # vì sao V0 trượt: nhật ký N0, tính lại khi bỏ phần bị sập (xem sau, không phải tiêu chí)
python -X utf8 tools/bt_merge.py                      # ghép lần chạy lại vào results/bt_dump_sua/, rồi: tools/bt_local.py --dump=results/bt_dump_sua
python -X utf8 tools/bt_vs_eor.py zscsd                # hệ E - O - R so với mốc N0 trên dev (cả stance)
python -X utf8 tools/final_test.py --kiem              # hệ cuối: kiểm file còn y như lúc đóng băng (--thu: chạy thử trên dev; --mo-test: mở test)
python -X utf8 tools/final_check.py                    # tính lại kết quả test bằng code riêng + so từng cặp; tools/bp_check.py zscsd: kiểm hội tụ
python -X utf8 tools/g2_pretest/6_final.py zscsd       # giải pháp 2 so với N0 và N0 ghép (hoặc stance); 1..5: các bước dò
python -X utf8 tools/g2_local.py                       # giải pháp 2, vòng 1: tiêu chí G1, G2; in ra màn hình, bản đã lưu ở results/g2_output.txt (cần 2 file g2_*.zip ở thư mục gốc hoặc results/g2_dump/)
python -X utf8 tools/g2_v2_pretest/3_power.py          # đo trước cho vòng 2: 1 = giờ GPU thật, 2 = chất lượng các kiểu thầy, 3 = độ nhạy, 4 = độ nhạy của bảng chính trên test
python -X utf8 tools/v2_soft.py                        # vòng 2, A2: nhãn mềm không rò rỉ + phép thử rò rỉ (cần v2_*_thay*.zip)
python -X utf8 tools/v2_local.py                       # vòng 2: chấm cổng A, K2; bản đã lưu: results/g2_v2_local_output.txt
python -X utf8 tools/v2_chinh.py                       # vòng 2: bảng chính so với 3 baseline, trên dev; thêm --mo-test để mở test (một lần, ĐÃ MỞ 2026-12-30, bản lưu: results/g2_v2_test_output.txt)
python -X utf8 tools/v2_test.py <thư mục tạm>          # vòng 2: kiểm ba script trên bằng dữ liệu giả
python -X utf8 tools/g2_co_che.py                      # vì sao nhãn mềm có ích + dòng trung bình hai bộ; bản đã lưu: results/g2_co_che_output.txt
python -X utf8 tools/v2_hai.py                         # học trò thế hệ hai: chấm theo tiêu chí chốt trước (cần v2_zscsd_hai.zip và v2_zscsd_tro.zip)
python -X utf8 tools/v2_hai_test.py <thư mục tạm>      # kiểm script trên bằng dữ liệu giả
python -X utf8 tools/g4_local.py                       # G4: chấm theo tiêu chí chốt trước (cần g4_{zscsd,stance}_cau.zip ở thư mục gốc); bản đã lưu: results/g4_output.txt
python -X utf8 tools/g4_test.py <thư mục tạm>          # kiểm script trên bằng dữ liệu giả
python -X utf8 tools/g7_local.py                       # G7: chấm theo tiêu chí chốt trước (cần g7_zscsd_huong.zip ở thư mục gốc, thêm g7_stance_huong.zip nếu đã chạy)
python -X utf8 tools/g7_test.py <thư mục tạm>          # kiểm script trên bằng dữ liệu giả
python -X utf8 tools/m4_diag.py                       # M4: chẩn đoán vì sao ZS trượt -> results/m4_diag_output.txt
python -X utf8 tools/gp_errors.py                     # Lỗi chung của SITPCL / Stanceosaurus baseline / LRKF trên dev
python -X utf8 tools/gp_dev.py zscsd                  # Hệ E – O – R: bảng chính, ablation, trần trên dev (hoặc stance)
python -X utf8 tools/gp_e_dev.py zscsd                # Soi module E trên dev (hoặc stance); các phép thử: tools/gp_e_pretest/
python -X utf8 tools/modules/1_func.py               # Mổ xẻ module cũ (1_func ... 7_probe; output: results/mod_output.txt)
```

## results/
| Thư mục | Nội dung |
|---|---|
| `ablation_dump/` | `abl_dump_{zh,en}_no{LKL,CRL,LRL}_seed{1234,42}_p3.json`: xác suất 3 lớp dev/test của LRKF bỏ 1 luồng (`notebooks/05_ablation/`) |
| `scd_dump/` | `scd_dump_{zh,en}_LRKFv1_seed*[_p{patience}].json` (không hậu tố = patience cũ ZS 5 / Stance 4): xác suất 3 lớp của LRKF v1 + điểm NLI cho dev/test, kèm target/user/parent |
| `m1v2_dump/` | `m1v2_dump_{zscsd,stance}.json` (3 seed × 3 biến thể); phân tích: `node tools/m1_local.js --dump=results/m1v2_dump/m1v2_dump_`, `tools/m1v2_complement.py`; output trong `results/m1v2_*_output.txt` |
| `m1_dump/` | `m1_dump_{zscsd,stance}*.json`: xác suất có lập trường mọi mẫu dev/test, 3 biến thể × 3 seed |
| `m1_*_output.txt` | output của `m1_analysis.js`, `m1_analysis_zs.js`, `m1_local.js` |
| `m2_dump/` | `m2_dump_{zscsd,stance}.json` (xác suất khác phe mọi cặp dev/test, 3 biến thể × 3 seed) + `m2_local_output.txt` (output của `node tools/m2_local.js`) |
| `m4_dump/` | `m4_base_*.json` (mốc B3, B4 từ `tools/m4_baseline.py`); `m4_dump_*` (train ngoài mẫu + dev) và `m4_test_*` (chưa mở) từ `notebooks/12_m4/`; phân tích: `tools/m4_local.py` -> `results/m4_local_output.txt` |
| `gp_dump/` | `rel_dev_*.json` (`tools/gp_e_pretest/1_rel.py`); `cloze_dev_*.json`: điểm điền khuyết zero-shot cho mọi bài dev (`tools/gp_cloze.py`), dùng trong `tools/gp_dev.py`; `cloze_train_*.json`: như trên cho mọi bài train, dùng trong `tools/bt_local.py`; `cloze_test_*.json`: cho bài test, không dùng nhãn |
| `bt_dump/` | `bt_{zscsd,stance}_{A,B}.zip` tải từ `notebooks/13_bac_thang/` (dự đoán ngoài mẫu + dev; trong `bt_test_*` chỉ phần N0 đã mở, ngày 2026-12-28); chấm: `tools/bt_local.py` |
| `bt_dump_sua/` | Như `bt_dump/`, đã thay lần N0 phần 2 Stance bị sập bằng lần chạy lại (`tools/bt_merge.py`); dùng bản này cho kết quả cuối |
| `final/` | `dong_bang.json`: tham số hệ cuối và mã SHA-256 của mọi file đầu vào, dùng trong `tools/final_test.py` |
| `g2_pretest/` | Kết quả dò cho giải pháp 2 (train ngoài mẫu + dev), script ở `tools/g2_pretest/` |
| `g2_v2_pretest/` | Số đo dùng cho thiết kế vòng 2, script ở `tools/g2_v2_pretest/` |
| `g2_v2_dump/` | `v2_{zscsd,stance}_{thay,tro}*.zip` tải từ `notebooks/15_giai_phap_2_vong2/`; để ở thư mục gốc repo cũng được (hiện 2 file `_thay`, 2 file `_tro` và `v2_zscsd_hai.zip` đang ở đó) |
| `g3_pretest/` | Các phép thử trên máy trước khi cải tiến giải pháp 2, script ở `tools/g3_pretest/` |
| `g4_phan_tich/` | Phân tích lỗi còn lại của giải pháp 2 (train ngoài mẫu + dev), script và kết quả để cùng chỗ. `8_thu_cap.py` là bài thử trên CPU đã dừng giữa chừng, không có kết quả; thay bằng notebook `16_cau_lam_chu_de/` |
| `g5_pretest/` | Các ý thử nhanh trên dev sau khi G4 trượt, script ở `tools/g5_pretest/` |
| `g6_loi/` | Phân tích mỉa mai (1 - 5) và các phép thử dẫn tới G7 (6 - 15), script ở `tools/g6_loi/`. `doc_mu*.txt`, `toi_doc.txt` là phần đọc tay bằng LLM, chỉ để chẩn đoán |
| `g2_v2_soft/` | Nhãn mềm cho từng phần giữ lại, do `tools/v2_soft.py` ghi |
| `g2_soft/` | Nhãn mềm ngoài chủ đề cho bài train (`tools/nbgen/g2_soft.py`), được nhúng vào notebook `14_giai_phap_2/` |
| `g2_dump/` | `g2_{zscsd,stance}_*.zip` tải từ `notebooks/14_giai_phap_2/` (phần `g2_test_*` bên trong ĐÃ MỞ một lần, ngày 2026-12-30, bằng `tools/v2_chinh.py`); chấm: `tools/g2_local.py`, bản đã lưu: `results/g2_output.txt`. Hiện 2 file zip đang để ở thư mục gốc repo, script đọc được cả hai chỗ |
