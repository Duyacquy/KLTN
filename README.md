# KLTN — Zero-shot Conversational Stance Detection

Đề tài: phát hiện lập trường (Ủng hộ / Phản đối / Trung lập) của bình luận cuối trong hội thoại mạng xã hội, với chủ đề chưa gặp lúc huấn luyện (zero-shot). Không dùng LLM, chạy miễn phí trên Kaggle.

Dữ liệu: **ZS-CSD** (Weibo, tiếng Trung) và **Stanceosaurus** (Twitter, tiếng Anh).

**Đọc gì trước:**
1. [docs/HUONG_MOI_KLTN.txt](docs/HUONG_MOI_KLTN.txt): hướng hiện tại của khóa luận (M1–M4, đang làm M2).
2. [docs/GIAI_THICH_GIAI_PHAP.txt](docs/GIAI_THICH_GIAI_PHAP.txt): giải thích từ đầu cho người mới: bài toán, LRKF, SCD, STSP, code M2.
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
│   └── 10_m2/                 ← HƯỚNG MỚI: module M2 (cùng phe / khác phe)
├── tools/
│   ├── nbgen/                 ← script SINH notebook + các cell code dùng chung
│   └── scd_local.py           ← thử biến thể SCD trên CPU từ file dump
└── results/
    └── scd_dump/              ← xác suất dự đoán xuất từ notebook SCD (dùng cho phân tích local)
```

---

## docs/

| File | Nội dung |
|---|---|
| `HUONG_MOI_KLTN.txt` | Hướng mới (từ 2026-12-08): khó khăn của bài toán, phân rã M1–M4, nhãn cặp cho M2, M2 đã viết / chờ chạy, việc tiếp theo |
| `GIAI_THICH_GIAI_PHAP.txt` | Bài giảng cho người chưa biết gì: Phần 1–10 (bài toán → LRKF → SCD → kết quả → câu hỏi của cô), Phần 11 STSP, Phần 13 code M2 |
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
| `bertweet-with-stanceosaurus` | Baseline BERTweet của Stanceosaurus | 42.14 / 57.25 (dòng "Stanceosaurus baseline" trong bảng chính) |
| `sitpcl-with-stanceosaurus` | SITPCL (baseline của ZS-CSD) | 39.64 / 43.14 |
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
| `scd-{zscsd,stance}` | LRKF v1 + SCD (Social-Consistency Decoding, lúc suy luận); xuất `scd_dump_*.json` | 45.61 → **46.19** / 61.80 → **63.24**. `make_scd.js` |

### 10_m2: hướng mới, module M2
| Notebook | Nội dung | Kết quả |
|---|---|---|
| `m2-pair-{zscsd,stance}` | Cross-encoder cặp cha–con: cùng phe / khác phe; 3 biến thể × 3 seed; xuất `m2_dump_*.json` | **chờ chạy**. `make_m2.js` + `m2_pair.py` |

---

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
| `m2_pair.py` | toàn bộ code M2 |
| `scd_cell.py`, `scd_adapter_{zscsd,stance}.py` | cell SCD (giống hệt ở mọi notebook) + phần đọc dữ liệu riêng từng dataset |
| `cod_cell.py`, `nli_cell.py` | COD, NLI zero-shot |
| `tpn_helpers.py`, `tpn_diag_cell.py` | TPN |
| `crf_cell_zscsd.py`, `anchor_decode_cell.py`, `diag_cell_zscsd.py`, `diag_helpers.py` | CRF, anchor, chẩn đoán STSP |
| `wa_helpers.py`, `wa_run_block.py`, `wa_summary_cell.py` | SWA / WiSE-FT |
| `smoke.py`, `smoke_v1.py`, `smoke_zs.py` | chạy thử notebook trên CPU với mô hình tí hon (cần Python) |

### tools/scd_local.py
Thử các biến thể SCD (SCD-Bayes, causal, bootstrap theo target) trên CPU:
```
python -X utf8 tools/scd_local.py results/scd_dump/scd_dump_zh_LRKFv1_seed1234.json
```

## results/
| Thư mục | Nội dung |
|---|---|
| `scd_dump/` | `scd_dump_{zh,en}_LRKFv1_seed*.json`: xác suất 3 lớp của LRKF v1 + điểm NLI cho dev/test, kèm target/user/parent |
| `m2_dump/` (sẽ thêm) | nơi đặt `m2_dump_{zscsd,stance}.json` sau khi chạy M2 |
