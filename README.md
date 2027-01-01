# Kaggle Playground Series S6E12 — Dự đoán nguy cơ nghỉ việc của nhân viên

- **Tác giả** — Lê Nhựt Hào (`25520502`, Kaggle `mytivi268`), Nhánh 1, Nhóm 30. Môn CS116 – Lập trình Python cho Máy học, Trường Đại học Công nghệ Thông tin, ĐHQG TP.HCM.
- **Triển khai chính thức** — Notebook hợp nhất [`CS116_Nhom30_Nhanh1_S6E12_Full_S46_Pipeline.ipynb`](CS116_Nhom30_Nhanh1_S6E12_Full_S46_Pipeline.ipynb) (đồng bộ nguyên vẹn theo SHA-256 với [kho notebook chính thức](https://github.com/Haonhut5343/cs116-s6e12-full-s46-notebook)).
- **Kết quả chính thức** — Hạng **82/3.525** (Top **2,33%**, tăng 509 bậc). Bài nộp `S-46 X-FINAL-SUPER-01` (`ref 60786545`) đạt ROC-AUC **`0.83898`** trên Private và **`0.83901`** trên Public (chênh lệch `-0.00003`).
- **Kết quả tốt nhất của nhánh tự huấn luyện (Own)** — `S-47 X-470-5orders-own` đạt Private **`0.83894`** mà không dùng dự đoán của cộng đồng.
- **Quy trình đánh giá** — Cố định `StratifiedKFold(5, shuffle=True, random_state=42)` (mã SHA-256 của cách chia `6902f8a8...7e67`). Tách riêng nhánh tự huấn luyện và nhánh có dùng dự đoán công khai (Public-assisted). Không hiệu chỉnh dự đoán theo điểm Public. Lưu kết quả của 36 bài nộp qua API Kaggle.

> **Hướng dẫn tra cứu nhanh**
> - **Mã nguồn hợp nhất chính thức** — [`CS116_Nhom30_Nhanh1_S6E12_Full_S46_Pipeline.ipynb`](CS116_Nhom30_Nhanh1_S6E12_Full_S46_Pipeline.ipynb): tập hợp toàn bộ mã nguồn thực nghiệm của `S-46` kèm ba chế độ thực thi (`VERIFY_ONLY`, `REPRODUCE_S46`, `FULL_TRAIN`).
> - **Mã nguồn gốc theo từng module** — [`original_code/`](original_code/) ([hướng dẫn chi tiết](original_code/README.md)): lưu nguyên trạng 52 tệp mã nguồn và cấu hình gốc dùng trong quá trình thi để tra cứu và đối chứng.
> - **Triển khai tiêu biểu** — [`src/`](src/): 7 tệp độc lập minh họa các thuật toán trọng tâm (EDA, `X-63`, `GPT-2`, `TPU s9009`, `Public Bank`, `P-11`, `X-602`).
> - **Lịch sử nghiên cứu (12 chương)** — [`RESEARCH_HISTORY.md`](RESEARCH_HISTORY.md): toàn bộ giả thuyết, các hướng đã dừng (`S-08`, `X-446 Pythia-70m`), quyết định trước hạn nộp và phân tích hậu kiểm.
> - **Hướng dẫn tái lập & bằng chứng** — [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md), [`REFERENCES.md`](REFERENCES.md), [`evidence/`](evidence/), [`figures/`](figures/) và bản lưu cũ [`legacy/X_FINAL_SUPER_01_pipeline.py`](legacy/X_FINAL_SUPER_01_pipeline.py).

---

## Cấu trúc kho mã nguồn

```text
kaggle-s6e12-employee-attrition-branch1/
├── README.md                                          # Tổng quan, công thức, kết quả và hướng dẫn sử dụng
├── CS116_Nhom30_Nhanh1_S6E12_Full_S46_Pipeline.ipynb  # Notebook hợp nhất chính thức toàn bộ mã nguồn S-46
├── RESEARCH_HISTORY.md                                # Lịch sử nghiên cứu gồm 12 chương
├── REPRODUCIBILITY.md                                 # Hướng dẫn chạy 3 chế độ, chuẩn bị dữ liệu và giới hạn tái lập
├── REFERENCES.md                                      # Nguồn học thuật, mô hình và giấy phép dữ liệu
├── requirements.txt                                   # Thư viện Python phân theo từng chế độ chạy
├── original_code/                                     # 52 tệp mã nguồn & cấu hình gốc nguyên bản của S-46
│   ├── README.md                                      # Vai trò 52 tệp, đối chiếu với notebook và kiểm toán 37 mô hình
│   ├── harness.py, build_kernel.py, full_main.py, gpt_main.py, tpu_main.py, combine.py, compare_blends.py
│   ├── models/                                        # 39 tệp mô hình gốc (x44 + 35 tệp P-11 + x270 + x431 + x444)
│   ├── public/                                        # bank.py, stack_bank.py, robust.py
│   ├── kernels/                                       # x504_stack_x72.py (P-513), x602_meta.py (X-602)
│   └── blends/P-11.json                               # Tham số P-11 (--fold-norm, --drop, 37 mô hình Own)
├── src/                                               # 7 tệp triển khai tiêu biểu phục vụ đọc hiểu thuật toán
│   ├── eda_report.py                                  # Kiểm toán và phân tích khám phá dữ liệu
│   ├── x63_gentf_split.py                             # Transformer sinh tách phần nguyên và thập phân
│   ├── x431_gpt2_trainer.py                           # Tinh chỉnh hai giai đoạn và suy luận Bayes LLR ở FP32
│   ├── x431_tpu_s9009.py                              # Huấn luyện GPT-2 trên TPU với thứ tự cột s9009
│   ├── public_bank.py                                 # Kiểm tra nguồn dự đoán công khai
│   ├── p11_own_stack.py                               # Hồi quy logistic điều chuẩn trên 37 mô hình
│   └── x602_smooth_auc.py                             # Tối ưu AUC theo cặp bằng FFT và L-BFGS-B
├── evidence/                                          # Bằng chứng thực nghiệm và trích xuất từ API Kaggle
│   ├── KAGGLE_EVIDENCE.md                             # Kết quả từ API Kaggle lúc 05:30 UTC ngày 01/01/2027
│   ├── eda_report_results.json                        # Tương quan và tỷ lệ nghỉ việc theo khoảng
│   ├── submissions.csv                                # 36 bài nộp của mytivi268 từ API Kaggle
│   ├── public_leaderboard.csv                         # Bảng xếp hạng Public của 3.525 đội
│   ├── private_top20.csv                              # 20 đội dẫn đầu trên Private
│   ├── own_model_inventory.csv                        # Kiểm kê 37 mô hình P-11 (kèm họ thuật toán và vai trò pipeline)
│   ├── public_bank_audit.csv                          # Kiểm toán giấy phép và lọc nguồn dự đoán (419 → 348)
│   ├── llm_screening_results.csv                      # Kết quả sàng lọc mô hình ngôn ngữ
│   └── experiment_summary.csv                         # Tổng hợp 36 bài nộp
├── figures/                                           # Biểu đồ minh họa kết quả và kiến trúc
│   ├── eda_attrition_rates.svg                        # Tỷ lệ nghỉ việc theo khoảng giá trị
│   ├── llm_screening.svg                              # Sàng lọc mô hình sinh
│   ├── submission_progress.svg                        # Điểm Public và Private tại 12 mốc
│   └── final_ensemble.svg                             # Tổ hợp Probit từ 5 nguồn của S-46
└── legacy/
    └── X_FINAL_SUPER_01_pipeline.py                   # Bản tổng hợp Python trước đây (chỉ lưu trữ đối chiếu)
```

---

## Hướng dẫn thực thi (Notebook chính thức)

Cài đặt thư viện theo nhu cầu sử dụng (xem phân nhóm chi tiết tại [`requirements.txt`](requirements.txt) và [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)):

```bash
pip install -r requirements.txt
```

Mở [`CS116_Nhom30_Nhanh1_S6E12_Full_S46_Pipeline.ipynb`](CS116_Nhom30_Nhanh1_S6E12_Full_S46_Pipeline.ipynb), chọn giá trị `MODE` (trong Cell cấu hình hoặc qua biến môi trường `S6E12_MODE`) rồi chạy tuần tự (`Run All`):

| Chế độ (`MODE`) | Mục đích | Dữ liệu đầu vào cần có | Tài nguyên & thời gian ước tính | Đầu ra chính |
|---|---|---|---|---|
| **`VERIFY_ONLY`** *(mặc định)* | Kiểm tra cú pháp AST 54 tệp Python trích xuất, lắp ghép 42 kernel, kiểm tra đồ thị phụ thuộc DAG và kiểm định bất biến số học đa nền tảng trên 5 vector thứ hạng trung gian. **Không huấn luyện mô hình.** | Không cần `train.csv`/`test.csv` | CPU phổ thông (< 1 phút) | Báo cáo kiểm định hợp lệ trong output cell, thư mục `./s6e12_pipeline/` |
| **`REPRODUCE_S46`** | Tái tạo tệp `submission.csv` của `S-46` theo đúng công thức Probit `35/30/15/10/10` từ 5 vector thứ hạng trung gian đã đóng gói (không nhúng đáp án cuối, không cần tài khoản Kaggle cá nhân) hoặc từ 14 tệp NPZ + 2 tệp CSV gốc qua `S46_INPUTS_DIR`. | `test.csv` (bắt buộc); tùy chọn `S46_INPUTS_DIR`, `OFFICIAL_S46_CSV` | CPU phổ thông (< 15 giây) | `./s6e12_outputs/submission.csv` và chỉ số kiểm chứng |
| **`FULL_TRAIN`** | Thực thi đầy đủ các giai đoạn huấn luyện gốc theo thứ tự topo (`stage0_x44` → `stage1_own38` → `stage2_stackers` → `stage3_llms` → `stage4_s46`), hỗ trợ `ONLY_STAGES` để chạy từng phần. | `train.csv`, `test.csv`, `employee_attrition_hr_2026.csv` (CC0), `bank.npz` (hoặc `manifest.json` + nguồn công khai), 10 nguồn bổ sung | CPU + RAM `>= 16–32 GB`, GPU CUDA `>= 16 GB VRAM` (nhiều ngày quy đổi nếu chạy toàn bộ) | OOF/test/fields của từng mô hình, stacker và `submission.csv` |

> **Lưu ý kiểm thử:** Chế độ `VERIFY_ONLY` và `REPRODUCE_S46` đã được kiểm chứng thực tế. Bản hợp nhất chưa được chạy xuyên suốt chế độ `FULL_TRAIN` từ đầu đến cuối trên một môi trường sạch; phần nhánh `X-461 (s9009)` trong quá trình thi chạy trên TPU bằng JAX còn bộ điều phối trong notebook chạy bằng PyTorch. Xem chi tiết điều kiện và giới hạn tái lập tại [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

---

## Phương pháp và kết quả kỹ thuật

### 1. Kiểm toán và phân tích khám phá dữ liệu (`src/eda_report.py`, `evidence/eda_report_results.json`)
Tập `train.csv` có `699,689` dòng, `27` đặc trưng và `17.7918%` mẫu dương. Tập `test.csv` có `299,867` dòng. Kiểm tra tự động không phát hiện giá trị thiếu, mã định danh trùng, mã dùng chung giữa hai tập hay dòng trùng toàn bộ đặc trưng.
- Các đặc trưng có tương quan điểm nhị phân mạnh nhất với nhãn nghỉ việc (hệ số `r` và tỷ lệ nghỉ việc theo khoảng) gồm `engagement_score` (`-0.3790`: `< 3.0` `76.60%` so với `>= 8.5` `1.47%`), `burnout_score` (`+0.3773`: `< 3.0` `2.96%` so với `>= 8.5` `73.33%`), `manager_support_score` (`-0.2905`), `work_life_balance_score` (`-0.2502`) và `overtime_hours_per_week` (`+0.2405`: `[0, 2)h` `5.99%` so với `>= 15h` `49.68%`).
- **Cấu trúc bậc thang** — Tám cột số có một chữ số thập phân chỉ nhận `65–182` giá trị khác nhau. Tỷ lệ giá trị nguyên nằm trong khoảng `9.99%–23.56%`. Quan sát này gợi ý cách tách phần nguyên và phần thập phân thành hai token trong `X-63`.

![Tỷ lệ nghỉ việc theo khoảng giá trị](figures/eda_attrition_rates.svg)

### 2. Mô hình sinh cho dữ liệu dạng bảng và mô hình ngôn ngữ tự hồi quy đa thứ tự cột (`src/x63_gentf_split.py`, `src/x431_gpt2_trainer.py`)
Khi điểm OOF của các mô hình cây chững lại quanh `0.8370`, nhóm chuyển sang mô hình hóa phân phối dữ liệu theo từng lớp $P_\theta(x \mid y)$.
- **Transformer sinh tách token (`X-63` / `X-64`)** — Sau khi tách phần nguyên và phần thập phân, OOF của mô hình sinh riêng lẻ tăng từ `0.836040` (`X-55`) lên **`0.837280`** (`X-63`). Trên Private, `X-63` đạt `0.83858`, cao hơn tổ hợp 19 mô hình `S-06` (`0.83827`) một lượng `0.00031`.
- **Tinh chỉnh `GPT-2 Small` và `DistilGPT2` qua hai giai đoạn** — Đầu tiên, nhóm dùng `5,000` dòng dữ liệu nhân sự gốc CC0 trong `60` lượt huấn luyện (`lr = 5e-5`, xáo trộn cột). Sau đó, nhóm dùng dữ liệu cuộc thi trong `5` lượt (`lr = 7e-5`, `torch.compile`, `SDPA`, rút gọn từ vựng, `Float32LMHead`) với nhiều hoán vị cột cố định $\pi$. Điểm Bayes kết hợp log tỷ số hợp lý và log tỷ số xác suất tiên nghiệm.

$$s(x) = \log P_\theta(x \mid y = 1) - \log P_\theta(x \mid y = 0) + \log\frac{\pi_1}{1 - \pi_1}, \qquad \hat{p}(y = 1 \mid x) = \frac{1}{1 + e^{-s(x)}}$$

| Thí nghiệm | Kiến trúc và phần cứng | Phạm vi | AUC riêng | Tác động và quyết định |
|---|---|---|---:|---|
| `X-63` / `X-64` | GenTF tách phần nguyên và thập phân (Kaggle GPU) | OOF 5 fold | `0.837280` / `0.837305` | **Giữ** — thành phần chính của `P-11 own` |
| `X-71` / `X-72` | GPT-2 Small, 2 thứ tự cột cố định (Colab GPU) | OOF 5 fold | `0.836872` / `0.836872` | **Giữ** — từ `P-09 own` đến `P-11 own` `0.837528 -> 0.837714` |
| `X-461` (`s9009`) | GPT-2 Small, thứ tự `9009` (Kaggle TPU) | OOF 5 fold | chỉ ghi mức tăng | **Giữ** — `+0.000022` trên `P-11 own` (`5/5` fold tăng, cận dưới 95% `+0.000009`) |
| `X-470` (`5` thứ tự) | GPT-2 Small: `5005` (3 fold) + `4` thứ tự dùng toàn bộ dữ liệu (`fold 9`) (Colab T4) | Hỗn hợp | — (toàn bộ dữ liệu) | **Giữ** — Private `0.83894` (`S-47` Own) / `0.83896` (`S-48` Pub) |
| `X-444` | DistilGPT2, 6 tầng, nhanh gần gấp đôi (Colab T4) | OOF 2 fold | `0.837132` (`f0: 0.836981`, `f1: 0.837282`) | **Giữ** — `+0.0000235` trung bình trên `P-11 own` · `10%` dự đoán gốc trong `S-46` |
| `X-446` | Pythia-70m (Colab T4) | Sàng lọc ở fold 0 | `0.829104` | **Loại** — `-0.000062` trên `P-11 own` · dừng sau fold 0 |

![Sàng lọc mô hình ngôn ngữ](figures/llm_screening.svg)

### 3. Hai mô hình tổ hợp tầng hai và phép kết hợp Probit (`src/p11_own_stack.py`, `src/x602_smooth_auc.py`)
- **`P-11 own`** — Chuẩn hóa dự đoán của 37 mô hình tự huấn luyện (từ 35 tệp mã nguồn; phân loại chi tiết theo cả họ thuật toán và vai trò pipeline tại [`evidence/own_model_inventory.csv`](evidence/own_model_inventory.csv) và [`original_code/README.md`](original_code/README.md)) bằng Probit theo từng fold để tạo ma trận $Z \in \mathbb{R}^{699,689 \times 37}$. Hồi quy logistic điều chuẩn L2 (phương pháp Newton, $\lambda = 10^{-4}$) đạt OOF 5 fold **`0.837714`** (`S-19`, Public `0.83896`, Private `0.83888`).
- **`X-602` Smooth Pairwise AUC** — Kết hợp 38 nguồn tự huấn luyện (`37` mô hình `P-11` + `x270_bayes_pairs`), 348 nguồn công khai đã lọc và 10 nguồn công khai bổ sung. Hàm mất mát xếp hạng theo cặp có thành phần điều chuẩn để giữ trọng số gần nghiệm Ridge ban đầu $\tilde{w}_0$.

$$\mathcal{L}_{\tau, \lambda}(w) = \frac{1}{|P|\,|N|}\sum_{i \in P}\sum_{j \in N} \log\!\left(1 + \exp\!\left(-\frac{s_i - s_j}{\tau}\right)\right) + \frac{\lambda}{2}\|w - \tilde{w}_0\|_2^2, \quad s = Z w$$

  Nhóm xấp xỉ hàm mất mát và gradient trên khoảng 71,6 tỷ cặp mẫu dương–âm bằng nội suy tuyến tính trên lưới 4.000 điểm và tích chập FFT (`scipy.signal.fftconvolve`). Thuật toán `L-BFGS-B` tối ưu bốn cấu hình $(\tau, \lambda) \in \{1.0, 0.4\} \times \{0.01, 0.001\}$. `S-45` đạt OOF **`0.837909`**. Tương quan hạng Spearman với `X-605` đạt `0.9999`, nên nhóm bỏ `X-605` để dành lượt nộp cho `S-46`.
- **`S-46 X-FINAL-SUPER-01` (`s46_blend.py` trong [`CS116_Nhom30_Nhanh1_S6E12_Full_S46_Pipeline.ipynb`](CS116_Nhom30_Nhanh1_S6E12_Full_S46_Pipeline.ipynb))** — Nhóm kết hợp năm nguồn dự đoán gốc để tránh cộng lặp trực tiếp `P-11 own`. Mỗi nguồn được chuẩn hóa theo hạng bằng phép biến đổi Probit $z_k = \Phi^{-1}((\text{rank}(p_k) - 0.5)/N)$ ($N = 299,867$).

$$s = 0.35\, z_{\text{X-602}} + 0.30\, z_{\text{P-11 own}} + 0.15\, z_{\text{X-470 raw}} + 0.10\, z_{\text{s9009 raw}} + 0.10\, z_{\text{X-444 raw}}, \qquad \hat{p} = \Phi\!\left(\frac{s}{\sigma_s}\right)$$

![Cấu trúc tổ hợp cuối](figures/final_ensemble.svg)

---

## 12 mốc thực nghiệm trong 36 bài nộp

Đối chiếu toàn bộ 36 bài nộp tại [`evidence/experiment_summary.csv`](evidence/experiment_summary.csv) và [`evidence/submissions.csv`](evidence/submissions.csv).

| Bài nộp | Nhánh | Giai đoạn và cấu hình | Phạm vi OOF | AUC OOF | Public (20%) | **Private (80%)** | `Priv − Pub` |
|---|---|---|---|---:|---:|---:|---:|
| `S-02` | Tự huấn luyện | `v1` GBDT cơ sở 5 fold (`X-01`) | Đủ 5 fold | `0.836531` | `0.83803` | `0.83771` | `-0.00032` |
| `S-05` | Tự huấn luyện | `v2` Tạo đặc trưng và tổ hợp Ridge 13 mô hình (`V-13`) | Đủ 5 fold | `0.837055` | `0.83859` | `0.83822` | `-0.00037` |
| `S-06` | Tự huấn luyện | `v3` `P-02 own` (19 mô hình tự huấn luyện, Ridge lồng nhau) | Đủ 5 fold | `0.837095` | `0.83865` | `0.83827` | `-0.00038` |
| `S-07` | Có nguồn công khai | `v3` `P-04` (21 nguồn tự huấn luyện + 419 nguồn công khai trước lọc, ridge `3e-3`) | Đủ 5 fold | `0.837832` | `0.83888` | `0.83882` | `-0.00006` |
| `S-09` | Có nguồn công khai | `v3` `P-06` (30 nguồn tự huấn luyện + **348 nguồn công khai đã lọc**, ridge `1e-3`) | Đủ 5 fold | `0.837831` | `0.83887` | `0.83884` | `-0.00003` |
| `S-10` | Tự huấn luyện | `v4` `X-63` GenTF tách token riêng lẻ | Đủ 5 fold | `0.837280` | `0.83864` | `0.83858` | `-0.00006` |
| `S-19` | Tự huấn luyện | `v4` `P-11 own` (37 mô hình tự huấn luyện gồm `X-71/72`, ridge `1e-4`) | Đủ 5 fold | `0.837714` | `0.83896` | `0.83888` | `-0.00008` |
| `S-22` | Có nguồn công khai | `v5` `P-530-t-mix-gpt` (`0.8 P-513-u6 + 0.1 X-71 + 0.1 X-72`) | Đủ 5 fold | `0.837883` | `0.83897` | `0.83895` | `-0.00002` |
| `S-45` | Có nguồn công khai | `v6` `X-602-auc-all-mean` (Smooth Pairwise AUC, 4 cấu hình) | Đủ 5 fold | **`0.837909`** | `0.83893` | `0.83890` | `-0.00003` |
| `S-47` | Tự huấn luyện | `v7` `X-470-5orders-own` (`0.75 P-11 own + 0.25` 5 thứ tự cột GPT-2) | Hỗn hợp | — | `0.83898` | **`0.83894`** | `-0.00004` |
| `S-48` | Có nguồn công khai | `v7` `X-470-5orders-public` (`0.75 P-11 pub + 0.25` 5 thứ tự cột GPT-2) | Hỗn hợp | — | `0.83897` | `0.83896` | `-0.00001` |
| **`S-46`** | **Có nguồn công khai** | **`v8` `X-FINAL-SUPER-01` (5 nguồn gốc, Probit `35/30/15/10/10`)** | **Hỗn hợp** | — | **`0.83901`** | **`0.83898`** | **`-0.00003`** |

![Diễn biến điểm các bài nộp](figures/submission_progress.svg)

---

## Giới hạn nghiên cứu và nguồn dữ liệu
- **Trọng số và sự phụ thuộc giữa các nguồn** — Nhóm chọn trọng số `35/30/15/10/10` của `S-46` theo kinh nghiệm. Bốn trong năm thứ tự cột của `X-470` dùng toàn bộ dữ liệu (`fold 9`), còn `X-444` mới hoàn thành 2/5 fold nên nhóm chưa tối ưu trọng số bằng kiểm định chéo lồng nhau. `X-602` và `P-11 own` dùng chung một số mô hình cơ sở.
- **Điểm xếp hạng** — $\hat{p} = \Phi(s/\sigma_s)$ dùng để xếp hạng theo ROC-AUC. Nhóm chưa đánh giá độ hiệu chỉnh xác suất bằng điểm Brier hay LogLoss.
- **Nguồn dự đoán công khai** — Nhóm lọc từ 419 xuống 348 nguồn OOF của các mô hình riêng lẻ có giấy phép mở (`CC0-1.0`, `Apache 2.0`, `CC BY 4.0`, `MIT`). Xem [bảng kiểm toán](evidence/public_bank_audit.csv). Các mức chênh lệch Private nhỏ (`1e-5` đến `2e-5`) là kết quả quan sát, chưa được kiểm định ý nghĩa thống kê.

---

## Giấy phép
Mã nguồn được phát hành theo giấy phép MIT. Dữ liệu cuộc thi thuộc Kaggle Playground Series S6E12. Bộ dữ liệu nhân sự gốc (`uditjain13/employee-attrition-and-hr-analytics-2026`) dùng giấy phép CC0.
