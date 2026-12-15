# Kịch bản slide: báo cáo môn Dự án công nghệ (LRKF)

Nguồn số liệu: `docs/BAO_CAO_LRKF_CHO_AI.txt` (chốt 2026-12-13). Mọi số trong kịch bản lấy nguyên từ file đó.
Ablation (slide 16) đang chờ chạy: điền số từ `node tools/lrkf_ablation.js`.

Thời lượng giả định khoảng 16–17 phút, 20 slide chính và 3 slide dự phòng. Nếu được 10 phút: gộp slide 2 với 3 (chỉ giữ bảng 3 khoảng trống), gộp slide 7 với 8, bỏ slide 15, rút slide 17 còn 1 ý.

Mỗi slide gồm: **Trên slide** (nội dung hiển thị) và **Lời nói** (nội dung thuyết trình).

Quy tắc khi làm slide:
- Chênh lệch Macro-F1 ghi là "điểm", không ghi "%".
- Không nói "đầu tiên" hay "chưa ai làm".
- Luôn nói rõ LRKF là bản thích nghi của LLM-CRAN.
- Không đưa SCD vào phần phương pháp hay kết quả.

---

## PHẦN 1: MỞ ĐẦU: BỐI CẢNH, TÍNH CẤP THIẾT, BÀI TOÁN (slide 1–5, khoảng 3–4 phút)

### Slide 1: Trang bìa
**Trên slide**
- Tên đề tài: *Phát hiện lập trường trong hội thoại trên mạng xã hội theo hướng zero-shot*
- Giải pháp: LRKF (Lightweight Relational Knowledge Fusion)
- Tên sinh viên, MSSV, GVHD, môn Dự án công nghệ, ngày

**Lời nói:** chào hội đồng, giới thiệu tên đề tài trong một câu, rồi đi ngay vào bối cảnh.

### Slide 2: Bối cảnh
**Trên slide**
- Mạng xã hội (Weibo, Twitter/X, Reddit…) là nơi dư luận hình thành và lan truyền. Tranh luận diễn ra dưới dạng **chuỗi bình luận trả lời nhau**, không phải từng câu riêng lẻ.
- **Lập trường** (stance) là thái độ ủng hộ, phản đối hay trung lập của người viết đối với một đối tượng: chính sách, sản phẩm, sự kiện, tin đồn.
- Ứng dụng của phát hiện lập trường (mỗi ứng dụng một icon):
  - **Theo dõi dư luận** về chính sách, thương hiệu, sự kiện.
  - **Chống tin giả:** người dùng ủng hộ hay bác bỏ một tin đồn là tín hiệu quan trọng để đánh giá tin đồn đó (hướng RumourEval, Stanceosaurus).
  - Phân tích **phân cực** và các phe trong tranh luận.
- Khối lượng bình luận quá lớn để đọc thủ công, nên cần **tự động hoá**.

**Lời nói:**
- Đi từ thực tế: một tin đồn hay một chính sách mới xuất hiện, và sau vài giờ đã có hàng nghìn bình luận tranh cãi.
- Cần biết bao nhiêu người ủng hộ, bao nhiêu người phản đối, và họ thuộc phe nào.
- *(Nếu muốn dẫn số liệu về lượng người dùng hay tin giả, hãy lấy từ một nguồn có trích dẫn. Kịch bản này không đưa số tự đặt.)*

### Slide 3: Tính cấp thiết: ba khoảng trống
**Trên slide** (3 ô, mỗi ô một khoảng trống và mũi tên sang hướng giải quyết)

| Khoảng trống | Vì sao cấp thiết | Đề tài hướng tới |
|---|---|---|
| **1. Hội thoại, không phải câu đơn** | Nghiên cứu kinh điển (SemEval-2016) xét từng tweet riêng lẻ. Trên MXH, nhiều bình luận ngắn ("Đúng vậy", "Sai rồi") chỉ hiểu được khi biết đang trả lời ai. | Mô hình dùng **ngữ cảnh và cấu trúc trả lời** |
| **2. Chủ đề mới liên tục** | Sự kiện và tin đồn mới xuất hiện hằng ngày; không thể gán nhãn dữ liệu cho từng chủ đề mới. | Thiết lập **zero-shot**: đoán trên target chưa từng thấy khi huấn luyện |
| **3. LLM đắt và chưa đủ tốt** | Gọi LLM cho từng bình luận tốn chi phí theo lượng dữ liệu và phụ thuộc API ngoài. Trong bài ZS-CSD, LLM zero-shot tốt nhất chỉ đạt 42.78 Macro-F1. | Giải pháp **nhẹ, chi phí 0**, chạy trên GPU miễn phí |

- Dòng kết ở cuối slide: Bài toán *phát hiện lập trường hội thoại zero-shot* còn mới. Bộ dữ liệu chuẩn ZS-CSD vừa công bố năm 2025.
- **Mục tiêu của đề tài:** xây dựng phương pháp **không dùng LLM, chi phí 0**, dùng **một công thức cho 2 ngôn ngữ** (Trung và Anh), và vượt các baseline mạnh.

**Lời nói:**
- Mỗi khoảng trống dẫn tới một lựa chọn thiết kế phía sau: ngữ cảnh dẫn tới các luồng đồ thị; zero-shot dẫn tới prompt có target; chi phí dẫn tới thay LLM bằng luật.
- Không nói "chưa ai làm". Chỉ nói "bài toán còn mới, dữ liệu chuẩn vừa công bố".

### Slide 4: Bài toán
**Trên slide**
- Đầu vào: một target *t* và một hội thoại là đường đi trong cây trả lời, từ bài gốc đến bình luận cuối.
- Đầu ra: lập trường của **bình luận cuối** đối với *t*: Ủng hộ / Phản đối / Trung lập.
- **Zero-shot:** target của tập test không xuất hiện khi huấn luyện.
- Hình minh hoạ: cây 3 bình luận (vẽ dạng cây, tô màu theo nhãn).
  ```
  Target: "Nên cấm xe máy nội thành"
  [A] Cấm đi cho đỡ tắc!                   → Ủng hộ
   └─[B] Thế người nghèo đi làm bằng gì?   → Phản đối (ngầm)
       └─[C] Đúng vậy.                      → Phản đối (chỉ hiểu nhờ ngữ cảnh)
  ```

**Lời nói:** từ ba khoảng trống ở slide trước, phát biểu bài toán một cách hình thức. Nhấn vào bình luận C. Riêng câu "Đúng vậy" thì không có lập trường gì; phải biết C đang trả lời B mới đoán được. Đây là lý do cần mô hình hiểu hội thoại chứ không chỉ hiểu từng câu.

### Slide 5: Thách thức và ràng buộc
**Trên slide** (2 cột)
- *Thách thức*
  - Lập trường thường **ngầm**: mỉa mai, hỏi tu từ.
  - Phụ thuộc **ngữ cảnh** hội thoại.
  - Target **mới**, mô hình nhỏ thiếu kiến thức nền.
  - **Hướng** lập trường phụ thuộc cách phát biểu target ("X" và "phản đối X").
  - Nhãn **mất cân bằng**.
- *Ràng buộc của đề tài*
  - **Không dùng LLM**, chi phí 0.
  - GPU miễn phí Kaggle (T4/P100).
  - Backbone khoảng 110M tham số, giống baseline.

**Lời nói:** phần ràng buộc chính là khoảng trống số 3 ở slide 3, biến thành yêu cầu cụ thể. Nó định hướng toàn bộ thiết kế phía sau.

---

## PHẦN 2: DỮ LIỆU VÀ CÔNG TRÌNH LIÊN QUAN (slide 6–8, khoảng 3 phút)

### Slide 6: Hai bộ dữ liệu
**Trên slide** (bảng)

| | ZS-CSD | Stanceosaurus (dựng lại) |
|---|---|---|
| Ngôn ngữ / nền tảng | Trung / Weibo | Anh / Twitter |
| Target | cụm danh từ + mệnh đề | claim tin giả |
| Train / dev / test | 11.903 / 2.576 / 2.584 | 6.873 / 2.232 / 2.905 |
| #target train / test | 178 / 45 | 112 / 44 |
| Nhãn train (Ủng hộ / Phản đối / Trung lập) | 34.4 / 34.7 / 30.9 % | 32.0 / 18.9 / 49.0 % |
| Trả lời người khác cùng hướng | 19.8 % (~80 % ngược) | 47.7 % (~ngẫu nhiên) |

**Lời nói:** hai nền tảng có "văn hoá tranh luận" khác nhau. Trên Weibo, người trả lời hầu như phản bác; trên Twitter thì gần ngẫu nhiên. Một phương pháp tốt phải chạy được trên cả hai.

### Slide 7: Đóng góp dữ liệu: dựng lại Stanceosaurus dạng hội thoại
**Trên slide** (sơ đồ quy trình 5 bước, mỗi bước một ô)
1. Bản gốc là bảng **đã làm phẳng**, mất cấu trúc hội thoại.
2. Đọc ID tweet dạng số nguyên 64-bit (ID 18–19 chữ số vượt độ chính xác float64) và dựng đồ thị cha → con; cắt 22 chu trình.
3. Dò ngược từng tweet có nhãn lên gốc; mỗi đường đi là một mẫu; giữ cửa sổ 6 lượt gần nhất.
4. Giảm mẫu tweet độ sâu 1 (giữ ~28 %) và độ sâu 2 (giữ ~48 %); giữ 100 % độ sâu ≥ 3 và giữ mọi claim.
5. Làm sạch: @USER, HTTPURL, giải mã HTML.
- Kiểm chứng: quan hệ trả lời khớp in_reply_to + @mention khoảng 93 %.
- Gộp nhãn 5 lớp thành 3 lớp.

**Lời nói:** đây là một đóng góp riêng. Vì dữ liệu đã dựng lại nên kết quả không so trực tiếp với số công bố của bài Stanceosaurus.

### Slide 8: Công trình liên quan và baseline
**Trên slide**
- **SITPCL** (ZS-CSD, ACL Findings 2025): mạng tương tác người nói + học tương phản theo target. Đây là SOTA không-LLM trên ZS-CSD.
- **LLM-CRAN** (Niu et al., 2025): gộp 4 luồng tri thức hội thoại bằng đồ thị, nhưng **gọi ChatGPT cho mọi cặp bình luận** và không zero-shot.
- **Baseline Stanceosaurus** (Zheng et al., EMNLP 2022): fine-tune cặp câu (claim, tweet) với class-balanced focal loss.
- Cả 2 baseline đều **chạy lại** trên cùng dữ liệu và cùng seed, giữ đúng cấu hình gốc của tác giả.
  - Kiểm tra tái lập SITPCL: trung bình 3 lần chạy được 43.42, so với 43.81 công bố.

**Lời nói:** LRKF xuất phát từ LLM-CRAN. Câu hỏi đặt ra: giữ được ý tưởng gộp tri thức hội thoại mà bỏ LLM thì có còn hiệu quả không?

---

## PHẦN 3: PHƯƠNG PHÁP LRKF (slide 9–12, khoảng 4 phút)

### Slide 9: Tổng quan kiến trúc (slide quan trọng nhất)
**Trên slide:** **sơ đồ kiến trúc** đầy đủ, từ trái sang phải:
```
Từng lượt + target + người nói ──► Prompt điền khuyết ──► PLM ──► vector tại [MASK]  (H = h_1..h_n)
                                                                      │
                     ┌────────────────────────────────────────────────┼──────────────────────────┐
                     ▼                                                ▼                          ▼
              LKL: CNN 1D (ngữ cảnh cục bộ)       CRL: GCN trên đồ thị trả lời       LRL: R-GCN theo quan hệ logic
                     └──────────────► Multi-hop attention (p=3, λ=0.1), neo vào lượt cuối ◄──────┘
                                                      ▼
                                  ghép [3 × 768] ──► Linear ──► Ủng hộ / Phản đối / Trung lập
```

**Lời nói:** đi qua 3 bước: mã hoá từng lượt, 3 luồng tri thức, gộp và phân loại. Các slide sau giải thích từng khối.

### Slide 10: Bước 1, mã hoá lượt bằng prompt điền khuyết
**Trên slide**
- Khuôn (ví dụ tiếng Anh):
  `In the utterance " {câu} " , the stance of user {người nói} towards </s> {target} </s> is <mask>`
- Bản tiếng Trung có cùng cấu trúc.
- Lấy vector tại **[MASK]** làm biểu diễn lượt (768 chiều).
- Vượt 128 token thì chỉ cắt phần câu, giữ nguyên khuôn, target và mask.

**Lời nói:** vector tại [MASK] được PLM huấn luyện để "điền chỗ trống", nên nó tập trung vào lập trường của đúng người nói đối với đúng target.

### Slide 11: Bước 2, ba luồng tri thức
**Trên slide** (3 cột, mỗi cột: tên, mô tả, công thức ngắn)

| LKL: ngữ cảnh cục bộ | CRL: cấu trúc trả lời | LRL: quan hệ logic |
|---|---|---|
| 2 lớp CNN 1D, kernel 3 | GCN 2 lớp trên đồ thị trả lời | R-GCN, 4 loại cạnh |
| H_l = Conv₂(GELU(Conv₁(H))) | H_s = Â·W₁·GELU(Â·W₀·H) | H_r = GELU(W_self·H + Σ_r W_r·Â_r·H) |

- Hộp nổi bật: **Luật từ nối thay cho ChatGPT.** Mỗi cạnh nhận một trong 4 loại quan hệ (tương phản / nhân quả / nối tiếp / tóm tắt), gán theo từ nối ở đầu câu.
  - Ví dụ: "but, however" → tương phản; 但是, 不过 → tương phản; không khớp → tóm tắt.

**Lời nói:** đây là chỗ LRKF bỏ LLM. LLM-CRAN hỏi ChatGPT cho từng cặp bình luận; LRKF dùng luật, chi phí 0.

### Slide 12: LRKF khác LLM-CRAN ở đâu, một công thức cho hai dataset
**Trên slide**
- Bảng so sánh:

| | LLM-CRAN | LRKF |
|---|---|---|
| Gán quan hệ | ChatGPT cho mọi cặp | Luật từ nối, chi phí 0 |
| Hành vi hội thoại (CAL) | Có | Bỏ (luật không đủ tin cậy) |
| Mã hoá | Cả hội thoại trong 1 chuỗi | Từng lượt, prompt có target + người nói |
| Bài toán | Reddit tiếng Anh, có giám sát | Zero-shot, Trung + Anh |

- Dòng chữ lớn: **Một công thức cho cả hai dataset**: cùng prompt, kiến trúc, loss (CrossEntropy), siêu tham số. Chỉ đổi backbone theo ngôn ngữ.

**Lời nói:** nói rõ đây là bản thích nghi chi phí 0, không phải kiến trúc hoàn toàn mới.

---

## PHẦN 4: THỰC NGHIỆM VÀ KẾT QUẢ (slide 13–17, khoảng 4 phút)

### Slide 13: Thiết lập thực nghiệm
**Trên slide**
- Backbone: chinese-roberta-wwm-ext (ZS-CSD), bertweet-base (Stanceosaurus).
- AdamW; lr backbone 1e-5, phần mới 1e-4; batch 16; tối đa 30 epoch, early stopping patience 3 theo Macro-F1 dev.
- Thước đo chính: **Macro-F1**, vì nhãn lệch. Phụ: Accuracy, F1 từng nhãn, Noun/Claim (ZS-CSD).
- Chọn checkpoint trên **dev**; test chỉ để đo.
- *"Kết quả là một lần chạy với seed cố định; mọi mô hình, kể cả baseline, dùng cùng seed."*
- Kiểm định: bootstrap theo **target** (2000 lần, CI 95 %).

**Lời nói:** giải thích vì sao bootstrap theo target. Các bình luận trong cùng một cây không độc lập với nhau.

### Slide 14: Kết quả chính
**Trên slide**: bảng lớn, Macro-F1 (Accuracy), tô đậm hàng LRKF

| | ZS-CSD | Stanceosaurus | TB |
|---|---|---|---|
| Baseline Stanceosaurus | 40.31 (40.36) | 55.81 (58.45) | 48.06 |
| SITPCL | 44.04 (44.12) | 56.03 (59.31) | 50.04 |
| **LRKF** | **45.61 (47.06)** | **58.98 (61.51)** | **52.30** |

- Hơn SITPCL **+1.58 / +2.94 điểm**; hơn baseline Stanceosaurus **+5.30 / +3.17 điểm**.
- Kiểm định:
  - Stanceosaurus: hơn **cả hai** baseline, có ý nghĩa thống kê (LRKF − SITPCL: CI [+0.55, +5.50]).
  - ZS-CSD: hơn baseline Stanceosaurus có ý nghĩa; hơn SITPCL nhưng **chưa có ý nghĩa** (CI [−1.73, +4.85]).

**Lời nói:** trình bày trung thực phần ZS-CSD. Nói trước điểm này để không bị hỏi vặn.

### Slide 15: F1 từng nhãn
**Trên slide**: biểu đồ cột nhóm (3 mô hình × 3 nhãn), mỗi dataset một biểu đồ
- ZS-CSD: Favor 44.13 / Against 33.26 / Neutral 59.45. SITPCL: 41.92 / 39.73 / 50.46.
- Stance: Supporting 55.85 / Refuting 49.31 / Other 71.76. SITPCL: 48.95 / 48.62 / 70.53.
- Nhận xét:
  - LRKF mạnh nhất ở **Trung lập** (ZS-CSD +8.99 so với SITPCL).
  - Stanceosaurus: cao hơn SITPCL ở cả 3 lớp.
  - ZS-CSD: lớp **Phản đối thấp hơn SITPCL** (33.26 so với 39.73).

**Lời nói:** điểm yếu ở lớp Phản đối trên ZS-CSD dẫn sang phần phân tích.

### Slide 16: Ablation, bỏ từng luồng *(điền số sau khi chạy)*
**Trên slide**: bảng

| | ZS-CSD | Δ | Stanceosaurus | Δ |
|---|---|---|---|---|
| LRKF đầy đủ | 45.61 | — | 58.98 | — |
| bỏ LKL (CNN) | … | … | … | … |
| bỏ CRL (GCN) | … | … | … | … |
| bỏ LRL (R-GCN) | … | … | … | … |

- Dòng chú thích: cùng seed và cùng cấu hình; luồng bị bỏ được đặt bằng 0 trước bộ phân loại.

**Lời nói:**
- Đọc luồng nào giảm nhiều nhất.
- Nếu Δ chỉ khoảng 1–2 điểm, nói thẳng đó là trong mức dao động giữa các lần chạy (±1–3 điểm), chưa kết luận được luồng đó vô ích.
- Nếu bỏ LRL giảm ít, nối với hạn chế: luật chỉ gán quan hệ khác "tóm tắt" cho khoảng 2–9 % cạnh.

### Slide 17: So với số công bố trong bài ZS-CSD (tham khảo)
**Trên slide**: biểu đồ cột ngang Macro-F1 (Mixed), LRKF tô màu khác
- Llama3-8B 35.91 · GPT-4o-mini 38.16 · GPT-3.5 40.25 · Roberta 40.27 · Llama3-70B 41.07 · Branch-BERT 41.09 · GLAN 41.79 · Qwen2.5-14B 42.78 · SITPCL 43.81 · **LRKF 45.61**
- Chú thích nhỏ: số bài báo là trung bình 5 seed; LRKF là 1 lần chạy. Chỉ để tham khảo.

**Lời nói:** mô hình khoảng 110M tham số, không LLM, đạt mức **tương đương hoặc cao hơn** các LLM zero-shot trong bài. Trên Noun-phrase vẫn thấp hơn Llama3-70B (47.65 so với 48.72). Không nói "vượt hẳn".

---

## PHẦN 5: PHÂN TÍCH, HẠN CHẾ, KẾT LUẬN (slide 18–20, khoảng 3 phút)

### Slide 18: Phân tích: nút thắt nằm ở đâu?
**Trên slide**
- Tách bài toán thành 2 câu hỏi: (a) có lập trường hay không? (b) nếu có thì ủng hộ hay phản đối?

| | ZS-CSD | Stanceosaurus |
|---|---|---|
| Đúng hướng (khi có lập trường) | **52.7 %** (gần ngẫu nhiên) | 69.0 % |
| AUC tách Trung lập | 73.73 | 81.56 |
| Trần nếu hướng hoàn hảo | 69.43 | 75.25 |
| Trần nếu Trung lập hoàn hảo | 68.00 | 76.55 |

- Nguyên nhân phát hiện trong ZS-CSD:
  - **Cặp soi gương:** ~51 % mẫu train là cặp target "X" / "反对X" với nhãn đảo.
  - **Mẹo vị trí:** bài gốc bị đoán Phản đối ở 44/45 cây.

**Lời nói:**
- Trên ZS-CSD, điểm của LRKF chủ yếu đến từ việc tách Trung lập; đoán hướng trên target mới là nút thắt.
- Cả hai câu hỏi con còn dư địa khoảng +16 đến +24 điểm.

### Slide 19: Hạn chế
**Trên slide**
- Bản thích nghi của LLM-CRAN, không phải kiến trúc mới hoàn toàn.
- Một lần chạy. Đổi seed thì LRKF dao động (ZS-CSD 40.64–45.61). Trung bình 3 lần chạy trên ZS-CSD ngang SITPCL (42.73 so với 43.42).
- ZS-CSD: hướng Ủng hộ/Phản đối gần ngẫu nhiên; lớp Phản đối yếu.
- Luật từ nối chỉ gán quan hệ khác "tóm tắt" cho ~2–9 % cạnh.
- Các luồng chỉ nhìn tối đa 2 lượt trước; người nói chỉ xuất hiện qua tên trong prompt.

**Lời nói:** chủ động nêu chuyện dao động giữa các seed. Hội đồng thường hỏi điểm này.

### Slide 20: Kết luận và hướng phát triển
**Trên slide**
- **Đóng góp**
  1. LRKF: phiên bản không LLM, chi phí 0 của LLM-CRAN cho zero-shot; một công thức cho 2 dataset, 2 ngôn ngữ; cao hơn 2 baseline chạy lại.
  2. Bộ Stanceosaurus dạng hội thoại dựng lại, có quy trình và kiểm chứng.
  3. Phân tích dữ liệu và lỗi: cặp soi gương, mẹo vị trí, khác biệt hành vi trả lời giữa 2 nền tảng, các trần oracle.
- **Hướng phát triển**
  - Phân rã lập trường thành *có lập trường × thuộc phe nào × phe đó ủng hộ hay phản đối*. Kết quả sơ bộ: mô hình nhận cặp cùng/khác phe đạt Macro-F1 70.87 (ZS-CSD) / 75.10 (Stanceosaurus).
  - Tận dụng tính nhất quán người dùng (~94 % giữ cùng hướng); mở rộng tầm nhìn các luồng ra toàn hội thoại.

**Lời nói:** kết bằng một câu: "LRKF cho thấy có thể giữ ý tưởng gộp tri thức hội thoại của LLM-CRAN mà không cần LLM; bước tiếp theo là giải quyết nút thắt về hướng lập trường." Sau đó cảm ơn và mời hỏi.

---

## SLIDE DỰ PHÒNG (sau "Cảm ơn", chỉ mở khi được hỏi)

**D1: Độ ổn định qua 3 lần chạy** (khi bị hỏi "chạy 1 lần có đáng tin không?")

| | ZS-CSD | Stanceosaurus |
|---|---|---|
| Baseline | 40.31 / 39.33 / 39.97 → 39.87 | 55.81 / 57.73 / 56.40 → 56.64 |
| SITPCL | 44.04 / 43.12 / 43.11 → 43.42 | 56.03 / 56.36 / 57.70 → 56.70 |
| LRKF | 45.61 / 41.93 / 40.64 → 42.73 | 58.98 / 58.67 / 57.31 → 58.32 |

- Stanceosaurus: LRKF hơn SITPCL 2/3 lần chạy; lớp Refuting hơn cả 3 lần.
- ZS-CSD: dao động chủ yếu do lớp Favor.

**D2: Ma trận nhầm lẫn**
- ZS-CSD `[[387,260,254],[299,236,216],[167,172,593]]`
- Stanceosaurus `[[532,249,237],[134,321,98],[221,179,934]]`
- Trên ZS-CSD, bài Phản đối bị đoán thành Ủng hộ nhiều hơn số đoán đúng (299 so với 236).

**D3: Các hướng đã thử nhưng không cải thiện ổn định**
- Lan truyền lập trường giữa các lượt.
- Chuẩn hoá cực tính target.
- SWA.
- NLI zero-shot và mô hình cảm xúc làm nguồn tín hiệu hướng.
- Bài học: trên ZS-CSD, mọi nguồn tín hiệu hướng có được đều chỉ đúng khoảng 50–53 %.

---

## Câu hỏi hội đồng hay gặp: trả lời ngắn
- **"Sao không dùng LLM?"** Ràng buộc chi phí 0, chạy GPU miễn phí. LRKF khoảng 110M tham số vẫn ở mức tương đương các LLM zero-shot trong bài ZS-CSD.
- **"Đóng góp mới là gì nếu kiến trúc từ LLM-CRAN?"** Có ba phần:
  - thay LLM bằng luật, đưa sang zero-shot và 2 ngôn ngữ với một công thức chung;
  - bộ dữ liệu dựng lại;
  - phân tích nút thắt hướng lập trường.
- **"Kết quả ZS-CSD có chắc hơn SITPCL không?"** Chưa có ý nghĩa thống kê, và trung bình 3 lần chạy thì ngang nhau. Trên Stanceosaurus thì có ý nghĩa thống kê. (Mở slide D1.)
- **"Luật từ nối có hiệu quả không?"** Trả lời bằng slide 16 (ablation bỏ LRL), kèm hạn chế độ phủ khoảng 2–9 % cạnh.
- **"Sao chọn Macro-F1?"** Nhãn lệch (Stanceosaurus: Other 49 %); Accuracy sẽ thiên về lớp đông.
