# Kaggle Playground Series S6E12: Predicting Employee Attrition (Nhánh 1 — `mytivi268`)

Kho mã nguồn chính thức cho phần phụ trách **Nhánh 1 (`mytivi268`)** trong Đồ án Môn học *Lập trình Python cho Máy học* (CS116 — Nhóm 30, Khoa Khoa học Máy tính, Trường Đại học Công nghệ Thông tin – ĐHQG TP.HCM).

## Kết quả chính thức trên Kaggle (`playground-series-s6e12`)

- **Tài khoản nộp bài:** `mytivi268` (`36` bài nộp)
- **Bài chốt cao nhất (`S-46 X-FINAL-SUPER-01`):**
  - **Private ROC AUC:** **`0.83898`** — **Hạng `82 / 3,525`** (**Top `2.33%`**, ▲ `509` hạng so với Public LB)
  - **Public ROC AUC:** **`0.83901`** (chênh lệch Private − Public: `-0.00003`)
- **Đỉnh nhánh 100% tự huấn luyện (`Track Own`, `S-47 X-470-5orders-own`):** Private **`0.83894`** / Public **`0.83898`**

## Cấu trúc thư mục

```text
kaggle-s6e12-employee-attrition-branch1/
├── X_FINAL_SUPER_01_pipeline.py     # File Python tổng hợp duy nhất (5 giai đoạn: eda, lm, p11, x602, blend)
├── requirements.txt                 # Thư viện Python cần thiết
├── src/                             # Mã nguồn nguyên bản từng thành phần lõi
│   ├── eda_report.py                # Kiểm toán dữ liệu & EDA định lượng trên 699,689 dòng train
│   ├── x63_gentf_split.py           # Generative Tabular Transformer tách token nguyên–thập phân (X-63, OOF 0.837280)
│   ├── x431_gpt2_trainer.py         # Fine-tune 2 giai đoạn GPT-2 / DistilGPT2 & suy luận Bayes LLR chuẩn FP32
│   ├── x431_tpu_s9009.py            # Huấn luyện GPT-2 đa thứ tự cột (s9009) trên Kaggle TPU
│   ├── public_bank.py               # Kiểm toán giấy phép & lọc ngân hàng dự đoán công khai (419 -> 348)
│   ├── p11_own_stack.py             # Meta-stacker P-11 own (37 mô hình tự huấn luyện, Ridge Logistic Newton, OOF 0.837714)
│   └── x602_smooth_auc.py           # Meta-stacker X-602 Smooth Pairwise AUC (lưới 4,000 nút + FFT + L-BFGS-B, OOF 0.837909)
└── evidence/                        # Bằng chứng kiểm toán EDA và trích xuất trực tiếp từ Kaggle API (01/01/2027)
    ├── eda_report_results.json      # Kết quả tương quan point-biserial & tỷ lệ nghỉ việc theo khoảng [a, b)
    ├── KAGGLE_EVIDENCE.md           # Tổng hợp thống kê Public LB (3,525 đội) & Top 20 Private LB
    ├── submissions.csv              # Toàn bộ 36 bài nộp của mytivi268 (kèm ref, Public, Private)
    ├── public_leaderboard.csv       # Bảng xếp hạng Public đầy đủ 3,525 đội
    └── private_top20.csv            # Top 20 Private Leaderboard
```

## Hướng dẫn sử dụng `X_FINAL_SUPER_01_pipeline.py`

File tổng hợp hỗ trợ chạy từng giai đoạn thông qua cờ `--stage`:

1. **Kiểm toán & EDA định lượng (`eda`):**
   ```bash
   python3 X_FINAL_SUPER_01_pipeline.py eda --train train.csv --out evidence/eda_report_results.json
   ```
2. **Huấn luyện & suy luận Generative Tabular LLM (`lm` — GPT-2 / DistilGPT2):**
   ```bash
   python3 X_FINAL_SUPER_01_pipeline.py lm --train train.csv --test test.csv --orig employee_attrition_hr_2026.csv --model gpt2 --seed 4004 --fold 9 --out out/x470_4004_f9.npz
   ```
3. **Meta-stacker `P-11 own` (`p11` — 37 mô hình tự huấn luyện):**
   ```bash
   python3 X_FINAL_SUPER_01_pipeline.py p11 --input-root /path/to/oof_inputs --out-dir out/p11 --lam 0.0001
   ```
4. **Meta-stacker `X-602` Smooth Pairwise AUC (`x602`):**
   ```bash
   python3 X_FINAL_SUPER_01_pipeline.py x602 --input-root /path/to/oof_inputs --out-dir out/x602 --ridge-init 0.001
   ```
5. **Tổ hợp cuối `S-46 X-FINAL-SUPER-01` (`blend` — Probit Rank `35/30/15/10/10`):**
   ```bash
   python3 X_FINAL_SUPER_01_pipeline.py blend \
     --test-ids test.csv \
     --x602 out/x602/x602_auc_all_mean_test.csv \
     --p11-own out/p11/p11_own_0.0001_test.csv \
     --x470-raw out/x470_*.npz \
     --s9009-raw out/s9009_*.npz \
     --x444-raw out/x444_*.npz \
     --out X-FINAL-SUPER-01.csv
   ```

## Lưu ý về dữ liệu và giấy phép

- Kho mã nguồn **không** chứa dữ liệu gốc `train.csv` / `test.csv` của cuộc thi hay tệp trọng số mô hình; người dùng tải dữ liệu trực tiếp từ [Kaggle Playground Series S6E12](https://www.kaggle.com/competitions/playground-series-s6e12) và tập HR gốc [Employee Attrition and HR Analytics 2026 (CC0)](https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026).
- Các nguồn dự đoán công khai sử dụng trong nhánh `Public-assisted` đều có giấy phép mở (`CC0-1.0`, `Apache 2.0`, `CC BY 4.0`, `MIT`) và đã được kiểm toán, lọc nhiễu từ `419` xuống `348` thành phần sạch trước khi stacking.
