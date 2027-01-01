# Lịch sử nghiên cứu và phát triển phương pháp dự đoán nguy cơ nghỉ việc trên dữ liệu tổng hợp — Kaggle Playground Series S6E12

> **Tác giả:** Lê Nhựt Hào (`25520502`, Kaggle: `mytivi268`) — Nhánh 1, Nhóm 30  
> **Môn học:** Lập trình Python cho Máy học (CS116) — Khoa Khoa học Máy tính, Trường Đại học Công nghệ Thông tin (UIT – ĐHQG TP.HCM)  
> **Kết quả chính thức:** Private ROC AUC **`0.83898`** — **Hạng `82 / 3,525`** (**Top `2.33%`**, ▲ `509` hạng so với Public LB)  
> **Nguyên tắc biên tập:** Mọi con số đều đối chiếu từ bằng chứng thực nghiệm trong [`evidence/`](evidence/), notebook hợp nhất [`CS116_Nhom30_Nhanh1_S6E12_Full_S46_Pipeline.ipynb`](CS116_Nhom30_Nhanh1_S6E12_Full_S46_Pipeline.ipynb), mã nguồn gốc [`original_code/`](original_code/) và mã nguồn tiêu biểu trong [`src/`](src/). Tài liệu tách bạch rõ **(a) Quyết định trước khi đóng cuộc thi** (dựa trên OOF, giả thuyết, tương quan và giới hạn tài nguyên) với **(b) Đánh giá hậu kiểm sau khi mở Private LB** — tuyệt đối không dùng điểm Private để hợp lý hóa ngược các quyết định đã đưa ra.

---

## Mục lục
1. [Bối cảnh và mục tiêu nghiên cứu](#chương-1-bối-cảnh-và-mục-tiêu-nghiên-cứu)
2. [Khám phá dữ liệu và hình thành giả thuyết](#chương-2-khám-phá-dữ-liệu-và-hình-thành-giả-thuyết)
3. [Giai đoạn xây dựng mô hình cơ sở](#chương-3-giai-đoạn-xây-dựng-mô-hình-cơ-sở)
4. [Phát triển hệ thống 37 mô hình tự huấn luyện và P-11 own](#chương-4-phát-triển-hệ-thống-37-mô-hình-tự-huấn-luyện-và-p-11-own)
5. [Khai thác và kiểm soát ngân hàng dự đoán công khai (419 → 348)](#chương-5-khai-thác-và-kiểm-soát-ngân-hàng-dự-đoán-công-khai-419--348)
6. [Chuyển hướng sang mô hình sinh và X-63 tách token](#chương-6-chuyển-hướng-sang-mô-hình-sinh-và-x-63-tách-token)
7. [GPT-2 và ảnh hưởng của thứ tự cột trên GPU và TPU](#chương-7-gpt-2-và-ảnh-hưởng-của-thứ-tự-cột-trên-gpu-và-tpu)
8. [Nghiên cứu tối ưu trực tiếp ROC-AUC với X-602](#chương-8-nghiên-cứu-tối-ưu-trực-tiếp-roc-auc-với-x-602)
9. [Sàng lọc kiến trúc LLM mới: DistilGPT2 so với Pythia-70m](#chương-9-sàng-lọc-kiến-trúc-llm-mới-distilgpt2-so-với-pythia-70m)
10. [Hình thành phương án cuối cùng S-46 và S-47](#chương-10-hình-thành-phương-án-cuối-cùng-s-46-và-s-47)
11. [Phân tích hậu kiểm toàn bộ 36 bài nộp sau cuộc thi](#chương-11-phân-tích-hậu-kiểm-toàn-bộ-36-bài-nộp-sau-cuộc-thi)
12. [Tổng kết, thất bại và bài học kinh nghiệm](#chương-12-tổng-kết-thất-bại-và-bài-học-kinh-nghiệm)

---

## Chương 1. Bối cảnh và mục tiêu nghiên cứu

- **Vấn đề đặt ra:** Cuộc thi *Kaggle Playground Series S6E12 — Predicting Employee Attrition* cung cấp `699,689` dòng huấn luyện và `299,867` dòng kiểm tra (sinh tổng hợp từ bộ dữ liệu HR gốc `5,000` dòng), đánh giá bằng duy nhất độ đo **ROC AUC**.
- **Ràng buộc thực tế:**
  1. **Giới hạn nộp bài:** Tối đa `5` lượt nộp mỗi ngày UTC; tổng cộng Nhánh 1 thực hiện **`36` lượt nộp** (`S-02` đến `S-49`, loại `S-08` và `S-18` trước khi nộp/chọn).
  2. **Giới hạn phần cứng:** Kết hợp Kaggle CPU (stacking), Kaggle GPU/TPU (Generative Transformer & GPT-2 `s9009`), và Google Colab T4 với ngân sách Compute Units hữu hạn (dừng sạch ở `57.58 CU` còn dư khi đóng giải).
- **Chiến lược đánh giá cố định:** Toàn bộ dự án khóa cứng 1 lược đồ chia fold duy nhất: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` (SHA-256 của split: `6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67`). Mọi phép biến đổi phụ thuộc nhãn (Target Encoding, chuẩn hóa Probit theo fold, meta-stacker) đều chỉ fit trên 4 fold huấn luyện.
- **Lý do tách bạch 2 nhánh nhánh tự huấn luyện và nhánh có nguồn công khai:** Nhằm bảo đảm trung thực học thuật cho đồ án CS116, mọi mô hình do cá nhân tự thiết kế và huấn luyện (`nhánh tự huấn luyện`) được tách hoàn toàn khỏi các tổ hợp có sử dụng dự đoán đơn lẻ công khai có giấy phép mở (`nhánh có nguồn công khai`). Cách tách này giúp định lượng chính xác phần đóng góp tự xây dựng so với phần cộng thêm từ cộng đồng.

---

## Chương 2. Khám phá dữ liệu và hình thành giả thuyết

- **Kiểm toán dữ liệu ([`src/eda_report.py`](src/eda_report.py), [`evidence/eda_report_results.json`](evidence/eda_report_results.json)):**
  - `699,689` dòng train (`575,202` `No` — `82.2082%`; `124,487` `Yes` — `17.7918%`), `299,867` dòng test, `27` đặc trưng (`20` số gồm `9 int64` + `11 float64`, `6 object`, `1 bool`).
  - `0` giá trị thiếu ở cả train và test; `0` trùng `id`; `0` giao `id` giữa train và test; **`0` dòng trùng nội dung** trên toàn bộ 27 đặc trưng.
  - `0` nhãn phân loại lạ trong test; chỉ `5` cột số liên tục có giá trị ngoài phạm vi train (`monthly_income`: 293 dòng, `overtime_hours_per_week`: 14, `total_working_years`: 6, `last_review_score`: 3, `salary_hike_pct`: 1).
- **EDA định lượng (tương quan điểm-nhị phân `r` và tỷ lệ nghỉ việc theo khoảng nửa mở `[a, b)`):**
  - Nhóm đặc trưng tâm lý và áp lực công việc liên hệ đơn biến mạnh nhất: `engagement_score` (`r = -0.3790`: `< 3.0` đạt `76.60%` → `≥ 8.5` chỉ `1.47%`), `burnout_score` (`r = +0.3773`: `< 3.0` đạt `2.96%` → `≥ 8.5` đạt `73.33%`), `manager_support_score` (`-0.2905`), `work_life_balance_score` (`-0.2502`), `overtime_hours_per_week` (`+0.2405`: `[0, 2)h` `5.99%` → `≥ 15h` `49.68%`).
  - Theo hình thức làm việc (`work_mode`): `Onsite` (`23.79%`) > `Hybrid` (`17.11%`) > `Remote` (`11.26%`). Biến `uses_ai_tools_at_work` gần như trung tính đơn biến (`17.89%` so với `17.73%`, `r = -0.0021`).

![Tỷ lệ nghỉ việc theo đặc trưng](figures/eda_attrition_rates.svg)

- **Phát hiện cấu trúc bất thường ("staircase") và hình thành giả thuyết:**
  - `8` cột số thực 1 chữ số thập phân (`years_at_company`, `years_since_promotion`, `manager_support_score`, `burnout_score`, `engagement_score`, `work_life_balance_score`, `last_review_score`, `perceived_ai_job_risk`) chỉ có `65–182` giá trị duy nhất, với `9.99%–23.56%` rơi đúng vào số nguyên.
  - **Giả thuyết hình thành:** (1) Vì dữ liệu tổng hợp sinh từ bảng gốc nhỏ, mô hình phân biệt $P(y \mid x)$ sẽ sớm chạm trần; (2) với mô hình chuỗi/Transformer, tách các cột thực 1 chữ số thập phân thành cặp token `(phần nguyên, phần thập phân)` có thể giúp chia sẻ thống kê tốt hơn so với mã hóa từng giá trị rời rạc.

---

## Chương 3. Giai đoạn xây dựng mô hình cơ sở

- **Vấn đề:** Cần một đường cơ sở (baseline) sạch trên kiểm định chéo phân tầng 5 fold để đo mọi cải tiến sau này mà không phụ thuộc vào Public LB.
- **Thiết kế thực nghiệm (`v1 → v2`):**
  - `v1` (`S-02 / X-01`): Baseline GBDT 5-Fold gồm 3 nhánh LightGBM (`lgb_raw`, `lgb_te`, `lgb_res`) trộn hạng cơ bản → OOF **`0.836531`**, Public `0.83803`.
  - `v2` (`S-03 → S-05`): Bổ sung Feature Engineering (tần suất xuất hiện, OOF Pair Target Encoding, GLM-start làm biên khởi tạo cho cây/mạng), mở rộng lên `7` mô hình (`S-03 V-02`: OOF `0.836802`), `13` mô hình bagged (`S-04 V-10`: OOF `0.836966`) và Ridge Logistic stack (`S-05 V-13`: OOF **`0.837055`**).
- **Giới hạn phát hiện:** Sau khi vượt mốc `0.8370`, việc tinh chỉnh thêm siêu tham số hoặc thêm đặc trưng trên cùng họ GBDT cho mức tăng OOF rất nhỏ (`< 0.00005`). Điều này thúc đẩy quyết định mở rộng đa dạng họ mô hình ở Chương 4.

---

## Chương 4. Phát triển hệ thống 37 mô hình tự huấn luyện và P-11 own

- **Giả thuyết:** Khi một họ mô hình bão hòa, việc kết hợp nhiều họ có bản chất toán học khác nhau (GBDT tầng 1 gồm biến thể lá tuyến tính và hybrid AODE, mạng nơ-ron bảng, mô hình tầng 2 trên Field Evidence, Generative Transformer và Pretrained GPT-2) thông qua một meta-stacker tuyến tính điều chuẩn L2 trên thang điểm chuẩn tắc theo fold sẽ giảm phương sai và đẩy trần OOF lên rõ rệt.
- **Phân nhóm 37 mô hình tự huấn luyện từ 35 tệp mã nguồn (đối chiếu trực tiếp từ mã nguồn gốc tại [`original_code/models/`](original_code/models/) và bảng [`evidence/own_model_inventory.csv`](evidence/own_model_inventory.csv)):**
  1. *GBDT tầng 1 (`14` mô hình, `14` tệp):* `10` GBDT tiêu chuẩn (LightGBM, XGBoost, CatBoost: từ `lgb_raw_b5` `0.835971` đến `x23_glmstart_nocounts_b5f10` `0.836921`), `1` LightGBM hierarchical TE (`x33_hierarchical_b5`, `0.836693`), `2` LightGBM `linear_tree=True` (`X12_LinTE_b5` `0.836515`, `x27_linear_from_start_b5f10` `0.836762`), và `1` Hybrid AODE + LightGBM (`x36_aode_glmstart_b5`, `0.836296`).
  2. *Mạng nơ-ron bảng tầng 1 (`3` mô hình, `3` tệp):* `x28_mlp_from_start_b5f10` (PyTorch MLP, `0.836090`), `x35_tokens_from_start_b5` (PyTorch Token Net, `0.836116`), `x38_tabm_ple` (PyTorch TabM-PLE, `0.836339`).
  3. *Generative Tabular Transformer tầng 1 (`10` mô hình, `9` tệp):* tiến hóa từ `x30_gentf` (`0.834003`) → `x55_gentf_4seeds` (`0.836040`) → `x63_gentf_split` (`0.837280`) và `x63_gentf_split_s2002` (`0.837305`, chạy 2 seed trên `x63.py`). *(Ngoài `P-11`: `x44.py` là nút phụ thuộc chuyển tiếp sinh `x44_gentf_ft_fields.npz`.)*
  4. *Mô hình tầng 2 trên Field Evidence (`8` mô hình, `8` tệp):* `4` PyTorch MLP (`x51`, `x56`, `x60`, `x67_mlp_evidence_split_b5` `0.837305`), `2` LightGBM (`x50_field_evidence` `0.836601`, `x69_trees_evidence_split_b5` `0.837305`), và `2` Hồi quy Logistic đa thức bậc 2 (`x53_evidence_poly2` `0.836494`, `x68_evidence_poly2_split` `0.837056`).
  5. *Pretrained GPT-2 Small (`2` mô hình, `1` tệp `x71.py` × 2 seed):* `x71_gpt2_fixed_order` (`0.836872`) và `x71_gpt2_fixed_order_s2002` (`0.836872`).
  *(Gom thuần theo họ thuật toán lõi: `16` GBDT/cây, `7` mạng nơ-ron PyTorch dạng bảng, `2` hồi quy Logistic bậc 2, `10` Generative Transformer và `2` Pretrained GPT-2 Small. Ngoài ra `x270_bayes_pairs` là thành phần Own thứ 38 cấp cho `X-602`.)*
- **Kiến trúc `P-11 own` ([`src/p11_own_stack.py`](src/p11_own_stack.py), [`original_code/public/robust.py`](original_code/public/robust.py), [`CS116_Nhom30_Nhanh1_S6E12_Full_S46_Pipeline.ipynb`](CS116_Nhom30_Nhanh1_S6E12_Full_S46_Pipeline.ipynb)):**
  - Đầu vào: ma trận $Z \in \mathbb{R}^{699,689 \times 37}$, mỗi cột chuẩn hóa Probit (normal scores) độc lập bên trong từng fold (`--fold-norm`).
  - Hàm mục tiêu: hồi quy Logistic điều chuẩn L2 giải bằng Newton ($\lambda = 10^{-4}$):
    $$\min_{w, b}\; \frac{1}{N}\sum_{i=1}^{N}\Big[\log(1 + e^{z_i^\top w + b}) - y_i(z_i^\top w + b)\Big] + \frac{\lambda}{2}\|w\|_2^2$$
- **Kết quả tiến hóa nhánh Own (Full 5-fold OOF):** `P-02 own` (19m, `0.837095`) → `P-07 own` (31m + `X-63`, `0.837493`) → `P-09 own` (35m + `X-63/64`, `0.837528`) → `P-10 own` (+ `X-71`, `0.837654`) → **`P-11 own` (`S-19`, 37 mô hình, gồm `X-72`: OOF `0.837714`, Public `0.83896`)**.
- **Đánh giá hậu kiểm (Private LB):** Chuỗi `S-06 → S-11 → S-12 → S-15 → S-19` tăng đều đặn trên Private từ `0.83827 → 0.83867 → 0.83870 → 0.83879 → 0.83888`.

---

## Chương 5. Khai thác và kiểm soát ngân hàng dự đoán công khai (419 → 348)

- **Động cơ & Nguyên tắc chọn lọc ([`src/public_bank.py`](src/public_bank.py), [`evidence/public_bank_audit.csv`](evidence/public_bank_audit.csv)):**
  - Nhằm kiểm chứng trần hiệu năng khi kết hợp nguồn công khai (nhưng tách khỏi nhánh tự huấn luyện), hệ thống thu thập các dự đoán **đơn mô hình** có giấy phép mở trên Kaggle (`CC0-1.0`: 274, `Apache 2.0`: 108, `CC BY 4.0`: 34, `MIT`: 3).
  - Loại ngay từ đầu `6` dataset có giấy phép `other/unknown`, `18` tệp blend/stack sẵn, các tệp có `AUC > 0.8374` (nghi blend ẩn/leak) và các tệp trùng lặp ($\rho > 0.99995$), thu được `419` thành phần.
- **Phát hiện bất thường & Quá trình lọc `419 → 348`:**
  - **Vấn đề:** Ở `P-04` (`S-07`, `419` public) và thử nghiệm `S-08` (`P-05`, OOF `0.837943`), khi giảm cường độ ridge từ `0.003` xuống `0.001`, tổng trị tuyệt đối trọng số phình mạnh và tỷ lệ độ phân tán hiệu chỉnh `test_sd / oof_sd` có dấu hiệu lệch pha — biểu hiện điển hình của việc trộn các OOF khác lược đồ chia fold (như 10-fold) hoặc nghi mang thông tin nhãn.
  - **Quyết định trước khi đóng giải:** Loại bỏ `S-08` (trạng thái `DROPPED`) và lọc bỏ `71` thành phần theo quy tắc `^amanatar|^subodhdahal|^next2060judge|fo10|fieldllr|10f|hierboost|hierglm`, giữ lại **`348` thành phần sạch** (`S-09 P-06`: OOF `0.837831`, Public `0.83887` — thấp hơn `S-07` `0.00001` trên Public nhưng sạch hơn về mặt chẩn đoán). *(Lưu ý trung thực: không khẳng định toàn bộ 71 thành phần đều bị rò rỉ dữ liệu; nhiều tệp bị loại do khác lược đồ chia fold như 10-fold.)*
- **Đánh giá hậu kiểm (Private LB):** Dù `S-09` giảm nhẹ trên Public (`0.83888 → 0.83887`), trên Private `S-09` lại tăng từ `0.83882` lên `0.83884` và thu hẹp khoảng cách `Priv − Pub` từ `-0.00006` xuống `-0.00003`.

---

## Chương 6. Chuyển hướng sang mô hình sinh và X-63 tách token

- **Vấn đề:** Các mô hình phân biệt $P(y \mid x)$ bão hòa quanh `0.8370–0.8371` trên nhánh tự huấn luyện.
- **Giả thuyết & Cơ sở lý thuyết:** Thay vì ước lượng trực tiếp $P(y \mid x)$, một mô hình tự hồi quy có điều kiện nhãn ước lượng phân phối sinh $P_\theta(x \mid y = 1)$ và $P_\theta(x \mid y = 0)$ rồi suy ra điểm phân loại theo định lý Bayes. Đồng thời, dựa trên phát hiện các biến thực 1 chữ số thập phân ở Chương 2, việc tách mỗi số thực thành 2 token `(phần nguyên, phần thập phân)` giúp Transformer học chung thống kê theo bậc nguyên.
- **Thiết kế thực nghiệm ([`src/x63_gentf_split.py`](src/x63_gentf_split.py)):**
  - Huấn luyện từ đầu Transformer sinh bảng (`X-63`, `4` mạng trên 5 fold) và biến thể seed khác (`X-64 / s2002`).
- **Kết quả:**
  - So với Generative Transformer không tách số trước đó (`X-55`: OOF `0.836040`), `X-63` nhảy vọt lên **`0.837280`** (`+0.001240`) và `X-64` đạt **`0.837305`**.
  - Một mình `X-63` (`S-10`, OOF `0.837280`, Public `0.83864`) đã vượt toàn bộ dàn `19` mô hình bảng `P-02 own` (`S-06`, OOF `0.837095`). Khi đưa vào stack Own (`P-07 own`), OOF tăng mạnh `+0.000265` lên `0.837493`.
- **Đánh giá hậu kiểm (Private LB):** `S-10` đạt Private `0.83858`, vượt `S-06` (`0.83827`) tới `+0.00031`. Đây là bước ngoặt lớn nhất của nhánh tự huấn luyện.

---

## Chương 7. GPT-2 và ảnh hưởng của thứ tự cột trên GPU và TPU

- **Giả thuyết:** Mô hình ngôn ngữ tiền huấn luyện (GPT-2 Small) có sẵn tri thức biểu diễn chuỗi số và ngữ nghĩa tên cột. Nếu fine-tune 2 giai đoạn (khởi động trên `5,000` dòng HR gốc CC0 rồi tinh chỉnh trên tập thi) và chấm điểm bằng Bayes LLR kèm log prior odds trên **nhiều hoán vị cột $\pi$ khác nhau**, các mô hình sẽ tạo ra lỗi dự đoán ít tương quan hơn vì phân rã nhân quả $P(x_1,\dots,x_d \mid y) = \prod_t P(x_{\pi(t)} \mid x_{\pi(<t)}, y)$ phụ thuộc vào thứ tự đọc trái sang phải.
- **Cơ sở toán học (khớp [`src/x431_gpt2_trainer.py`](src/x431_gpt2_trainer.py)):**
  $$s(x) = \log P_\theta(x \mid y = 1) - \log P_\theta(x \mid y = 0) + \log\frac{\pi_1}{1 - \pi_1}, \qquad \hat{p}(y = 1 \mid x) = \frac{1}{1 + e^{-s(x)}}$$
  Trong đó đầu ra `lm_head` được cắt tỉa từ vựng và ép tính toán bằng **`float32`** (`Float32LMHead`) nhằm tránh sai số lượng tử hóa khi cộng log-xác suất.
- **Chuỗi thực nghiệm mở rộng đa thứ tự cột:**
  1. `X-71` & `X-72` (Colab GPU, 5-Fold OOF): mỗi thứ tự cột đạt `0.836872`; thêm lần lượt vào stack Own nâng `P-09 own` (`0.837528`) → `P-10 own` (`0.837654`) → `P-11 own` (`0.837714`). *(Loại `S-18` vì chỉ mới chạy 4 fold khi `S-19` đã đủ 5 fold.)*
  2. `X-461 / s9009` ([`src/x431_tpu_s9009.py`](src/x431_tpu_s9009.py), Kaggle TPU, 5-Fold): ghép 10% vào `P-11 own` (`S-40`) tăng **5/5 fold** với delta `+0.000022` (`lower95 = +0.000009`). *(Lưu ý phân loại OOF: `S-40` có đủ thành phần 5-fold nhưng tệp kết quả chỉ lưu chênh lệch nên không ghi OOF tuyệt đối.)*
  3. `X-470` (Colab T4, 5 thứ tự cột): do giới hạn thời gian trước hạn đóng giải, thứ tự `5005` chạy 3 fold CV (`5005.0–5005.2`), còn `4` thứ tự cột (`14014, 4004, 11011, 12012`) chạy **toàn bộ dữ liệu (`fold 9`, 100% tập huấn luyện)** để tận dụng tối đa dữ liệu cho tập kiểm tra → tạo ra `S-47` (Own: `0.75 P-11 own + 0.25 X-470`) và `S-48` (Public: `0.75 P-11 pub + 0.25 X-470`).
- **Đánh giá hậu kiểm (Private LB):** `S-47` lập đỉnh tuyệt đối của nhánh **100% Own (`0.83894`)**, và `S-48` đạt **`0.83896`** (`Priv − Pub = -0.00001`).

---

## Chương 8. Nghiên cứu tối ưu trực tiếp ROC-AUC với X-602

- **Vấn đề:** Tất cả các bộ stacker trước đó (kể cả `P-11`) đều tối ưu hàm mất mát LogLoss, trong khi độ đo đánh giá thực tế là ROC AUC (xếp hạng cặp).
- **Giả thuyết & Cơ sở toán học ([`src/x602_smooth_auc.py`](src/x602_smooth_auc.py)):** Tối ưu trực tiếp xấp xỉ trơn của hàm chỉ thị cặp dương–âm (Smooth Pairwise AUC) có điều chuẩn kéo về trọng số khởi tạo Ridge $\tilde{w}_0$:
  $$\mathcal{L}_{\tau, \lambda}(w) = \frac{1}{|P|\,|N|}\sum_{i \in P}\sum_{j \in N} \log\!\left(1 + \exp\!\left(-\frac{s_i - s_j}{\tau}\right)\right) + \frac{\lambda}{2}\|w - \tilde{w}_0\|_2^2, \quad s = Z w$$
- **Giải pháp thuật toán:** Do $|P|\cdot|N| \approx 71.6$ tỷ cặp không thể tính trực tiếp, hàm mất mát và gradient được **xấp xỉ** bằng cách rời rạc hóa điểm số trên lưới `4,000` nút, nội suy tuyến tính và tính tích chập nhanh bằng FFT (`scipy.signal.fftconvolve`), tối ưu với `L-BFGS-B` (`maxiter=40`) trên `4` cấu hình $(\tau, \lambda) \in \{1.0, 0.4\} \times \{0.01, 0.001\}$ qua 5 outer folds.
- **Kết quả:** Trung bình normal scores của 4 cấu hình (`S-45 X-602-auc-all-mean`) đạt **OOF `0.837909`** (cao nhất toàn bộ các bộ stacker 5-fold của Nhánh 1), Public `0.83893`; bản hòa 50/50 với `P-513-u6` (`S-39`) đạt OOF `0.837900`, Public `0.83895`.
- **Phát hiện trùng lặp trước khi chốt slot:** Kiểm tra tương quan hạng Spearman trên `299,867` dòng test cho thấy `X-602-auc-all-mean` so với `X-605-mean-public` đạt **`0.9999`** → quyết định loại `X-605` khỏi Top 5 lượt nộp cuối để nhường chỗ cho tổ hợp đa nguồn `S-46`.
- **Đánh giá hậu kiểm (Private LB):** `S-45` đạt `0.83890` và `S-39` đạt `0.83893`. Dù `X-602` đơn lẻ không phải bài cao nhất Private, việc đưa `X-602` làm trụ cột `35%` trong `S-46` kết hợp với `P-11 own` và 3 nhánh LLM thô đã tạo ra đỉnh `0.83898`.

---

## Chương 9. Sàng lọc kiến trúc LLM mới: DistilGPT2 so với Pythia-70m

- **Vấn đề:** Trước hạn đóng giải, quỹ GPU Colab T4 chỉ đủ mở rộng thêm tối đa 1 kiến trúc LLM mới khác họ hoặc nhẹ hơn GPT-2 Small.
- **Tiêu chí giữ hoặc loại cố định trước khi chạy (cổng sàng lọc Fold 0 / 2-Fold):** Một kiến trúc mới chỉ được giữ nếu đạt AUC đơn lẻ `≥ 0.835000`, mức thay đổi trên `P-11 own` tại trọng số `0.10` không âm trên từng fold và trung bình 2 fold `≥ +0.000010`.

![Sàng lọc mô hình ngôn ngữ](figures/llm_screening.svg)

- **Kết quả thực nghiệm ([`evidence/llm_screening_results.csv`](evidence/llm_screening_results.csv)):**
  - **Thất bại — `X-446` (Pythia-70m):** Fold 0 chỉ đạt **`0.829104`**, khi ghép vào `P-11 own` làm giảm **`-0.000062`** → **Dừng và loại bỏ ngay sau 1 fold**, tiết kiệm toàn bộ chi phí GPU còn lại.
  - **Thành công — `X-444` (DistilGPT2, 6 tầng, nhanh gấp ~2 lần GPT-2 Small):** Fold 0 đạt `0.836981` (`+0.000029` own / `+0.000015` public), Fold 1 đạt `0.837282` (`+0.000018` own / `+0.000006` public), trung bình 2 fold **`+0.0000235`** trên `P-11 own` → **đạt toàn bộ tiêu chí**, được đóng gói vào `S-49` và cấp `10%` trọng số cho dự đoán gốc trong `S-46`.
  - **Tạm hoãn do tài nguyên — `X-445` (GPT-2 Medium):** Không đủ thời gian chạy trên T4 (phần kiến trúc này được thành viên Nhánh 2 kiểm chứng đầy đủ trên Colab Pro A100).

---

## Chương 10. Hình thành phương án cuối cùng S-46 và S-47

- **Vấn đề thiết kế trước hạn chót ngày 31/12:** Nhóm có 5 lượt nộp cuối cùng và cần kết hợp ưu thế của `X-602` (Smooth Pairwise AUC), `P-11 own` (37 mô hình tự huấn luyện), `X-470` (5 thứ tự GPT-2), `s9009` (GPT-2 TPU) và `X-444` (DistilGPT2 2 fold) **mà không bị cộng lặp nền `P-11 own`** (như nếu lấy trung bình các file CSV đã blend sẵn).
- **Thiết kế `S-46 X-FINAL-SUPER-01` (`s46_blend.py` trong [`CS116_Nhom30_Nhanh1_S6E12_Full_S46_Pipeline.ipynb`](CS116_Nhom30_Nhanh1_S6E12_Full_S46_Pipeline.ipynb)):**
  - Tách riêng **5 luồng dự đoán thô (raw)**, chuẩn hóa Probit trên `N = 299,867` dòng test $z_k = \Phi^{-1}((\text{rank}(p_k) - 0.5)/N)$:
    $$s = 0.35\, z_{\text{X-602}} + 0.30\, z_{\text{P-11 own}} + 0.15\, z_{\text{X-470 raw (5 ord)}} + 0.10\, z_{\text{s9009 raw (5f)}} + 0.10\, z_{\text{X-444 raw (2f)}}, \qquad \hat{p} = \Phi\!\left(\frac{s}{\sigma_s}\right)$$

![Cấu trúc tổ hợp cuối](figures/final_ensemble.svg)

- **Minh bạch giới hạn lựa chọn trọng số:**
  1. Bộ trọng số `35/30/15/10/10` là **lựa chọn theo kinh nghiệm** dựa trên OOF khả dụng, tương quan cặp Spearman (`0.9995–0.9999`) và mục tiêu đa dạng hóa kiến trúc — **chưa được tối ưu bằng nested CV toàn phần** vì `X-470` (4/5 thứ tự cột toàn bộ dữ liệu) và `X-444` (2 fold) không có Full 5-fold OOF.
  2. Năm nguồn không hoàn toàn độc lập vì `X-602` và `P-11 own` cùng dùng chung các mô hình cơ sở tự huấn luyện.
  3. Đầu ra $\hat{p} = \Phi(s/\sigma_s)$ là **điểm xếp hạng cho ROC AUC**, chưa đánh giá độ hiệu chỉnh xác suất (Brier Score / LogLoss).

---

## Chương 11. Phân tích hậu kiểm toàn bộ 36 bài nộp sau cuộc thi

Toàn bộ `36` bài nộp của `mytivi268` được trích xuất trực tiếp từ Kaggle API vào ngày `01/01/2027` ([`evidence/submissions.csv`](evidence/submissions.csv), [`evidence/experiment_summary.csv`](evidence/experiment_summary.csv)).

![Diễn biến điểm các bài nộp](figures/submission_progress.svg)

- **Xu hướng chung (không tăng đơn điệu tuyệt đối):** Qua 36 bài nộp có những giai đoạn giảm nhẹ trên Private (ví dụ nhóm `S-29`–`S-31` giảm về `0.83884–0.83885`), nhưng xu hướng dài hạn cải thiện rõ rệt từ `S-02` (`0.83771`) lên `S-46` (`0.83898`, `+0.00127`).
- **Tách biệt nhánh tự huấn luyện so với nhánh có nguồn công khai:**
  - *nhánh tự huấn luyện (100% tự huấn luyện):* `0.83771` (`S-02`) → `0.83827` (`S-06`) → `0.83858` (`S-10 X-63`) → `0.83888` (`S-19 P-11 own`) → **`0.83894`** (`S-47 X-470-5orders-own`).
  - *nhánh có nguồn công khai:* `0.83882` (`S-07`) → `0.83884` (`S-09`, sau lọc) → `0.83895` (`S-22`) → `0.83896` (`S-48`) → **`0.83898`** (`S-46`, chênh lệch `Priv − Pub = -0.00003`).
- **Bối cảnh biến động thứ hạng Private (`3,525` đội, [`evidence/KAGGLE_EVIDENCE.md`](evidence/KAGGLE_EVIDENCE.md)):**
  - Có `277` đội đạt Public `≥ 0.845` (và `337` đội `≥ 0.840`), trong khi Top 1 Private là `0.83952` và Top 20 Private là `0.83908` (đội #1 Public `0.84810` xếp hạng 5 Private với `0.83923`).
  - Sự dịch chuyển mạnh giữa Public và Private cho thấy rủi ro khi chọn mô hình theo Public LB (có thể liên quan đến overfitting Public, biến động lấy mẫu hoặc khác biệt phân phối; không có đủ bằng chứng để kết luận nguyên nhân cụ thể của từng đội khác).
  - Nhờ giữ kỷ luật CV sạch, `S-46` tăng **`▲ 509` hạng** từ hạng `591` Public lên **hạng chính thức `82 / 3,525` (Top `2.33%`)**.
- **Giới hạn suy luận thống kê trên Private:** Do không có nhãn tập Private, các chênh lệch nhỏ cỡ `0.00001–0.00002` (như `S-07 → S-09`, `S-22 → S-48`, `S-48 → S-46`) chỉ được ghi nhận là **cải thiện quan sát được**, không khẳng định ý nghĩa thống kê.

---

## Chương 12. Tổng kết, thất bại và bài học kinh nghiệm

### Các hướng thất bại / chưa trọn vẹn đáng ghi nhận
1. **`S-08 (P-05)`:** Bị loại vì OOF tăng bất thường (`0.837943`) do nguồn public chưa lọc sạch.
2. **`X-446 (Pythia-70m)`:** Thất bại ngay cổng Fold 0 (`0.829104`, kéo giảm `P-11 own` `-0.000062`).
3. **`S-29`–`S-31`:** Các biến thể ép giảm số lượng mô hình hoặc tăng tỷ trọng quá mạnh vào một nhóm đơn lẻ trên nhánh tự huấn luyện đều cho Private thấp hơn `P-11 own` (`0.83884–0.83885` so với `0.83888`).
4. **Hạn chế kỹ thuật còn lại:** `4/5` thứ tự cột của `X-470` chưa có OOF riêng (`fold 9`), `X-444` mới hoàn thành 2/5 fold, trọng số `S-46` là heuristic chưa tối ưu nested CV và chưa đánh giá calibration (Brier/LogLoss).

### 4 bài học cốt lõi
1. **EDA định hướng biểu diễn dữ liệu:** Phát hiện cấu trúc staircase 1 chữ số thập phân mở đường cho mô hình sinh tách token `X-63`, tạo bước nhảy lớn nhất của nhánh tự huấn luyện.
2. **Đa dạng bản chất toán học vượt trội tinh chỉnh đơn lẻ:** Kết hợp $P(y \mid x)$ với $P(x \mid y)$ đa thứ tự cột và kiến trúc nhẹ hơn (DistilGPT2) tạo độ ổn định cao hơn nhiều so với tối ưu sâu một họ cây.
3. **Cổng sàng lọc định lượng tiết kiệm tài nguyên:** Áp ngưỡng Fold-0/2-Fold (`X-446` so với `X-444`) và đo tương quan Spearman (`X-602` so với `X-605` = `0.9999`) giúp dừng sớm hướng kém hiệu quả và tránh lãng phí lượt nộp bài.
4. **Kỷ luật CV sạch là tấm khiên trước biến động thứ hạng Private:** Nhất quán giữ kiểm định chéo phân tầng 5 fold và lọc sạch nguồn public giúp độ lệch `Priv − Pub` chỉ còn `-0.00003`.
