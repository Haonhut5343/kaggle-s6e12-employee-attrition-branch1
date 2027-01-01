# Hướng dẫn tái lập thí nghiệm — Nhánh 1 (`mytivi268`)

Tài liệu này mô tả môi trường, dữ liệu đầu vào, cách chạy từng giai đoạn và giới hạn khi tái lập kết quả.

## 1. Môi trường và thư viện

- **Python** `3.11+` / `3.12`. Các thí nghiệm chạy trên Linux của Kaggle (CPU, GPU, TPU) và Google Colab T4.
- **Thư viện chính** — Xem [`requirements.txt`](requirements.txt) (`numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `torch`, `transformers`).
- **Cách chia dữ liệu cố định cho kiểm định chéo**
  - `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` (`scikit-learn`).
  - Mã SHA-256 đã kiểm tra của bảng phân chia fold là `6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67`.

## 2. Tải dữ liệu

Kho mã nguồn không chứa `train.csv`, `test.csv`, trọng số mô hình đã lưu hay ma trận dự đoán theo từng dòng.

```bash
mkdir -p data/orig
kaggle competitions download -c playground-series-s6e12 -p data
unzip -oq data/playground-series-s6e12.zip -d data

kaggle datasets download -d uditjain13/employee-attrition-and-hr-analytics-2026 --unzip -p data/orig
```

## 3. Chạy từng giai đoạn

[Chương trình tổng hợp](X_FINAL_SUPER_01_pipeline.py) hỗ trợ năm giai đoạn của Nhánh 1. Xem thêm [mã nguồn từng thành phần](src/).

1. **Phân tích khám phá dữ liệu định lượng (khoảng 10 giây trên CPU)**
   ```bash
   python3 X_FINAL_SUPER_01_pipeline.py eda \
     --train data/train.csv \
     --out evidence/eda_report_results.json
   ```
   Lệnh này tính lại các hệ số tương quan và tỷ lệ nghỉ việc trong [kết quả EDA](evidence/eda_report_results.json), dùng khoảng nửa mở `[a, b)`, độ lệch chuẩn tổng thể `ddof=0` và mã hóa `Yes=1 / No=0`.

2. **Huấn luyện mô hình ngôn ngữ tự hồi quy trên dữ liệu dạng bảng (2–4,5 giờ cho mỗi thứ tự cột trên GPU T4)**
   - GPT-2 Small (`X-470` với các thứ tự cột `5005, 14014, 4004, 11011, 12012`):
     ```bash
     python3 X_FINAL_SUPER_01_pipeline.py lm \
       --train data/train.csv --test data/test.csv \
       --orig data/orig/employee_attrition_hr_2026.csv \
       --model gpt2 --seed 4004 --fold 9 --out out/x470_4004_f9.npz
     ```
   - DistilGPT2 (`X-444`, fold `0` và `1`):
     ```bash
     python3 X_FINAL_SUPER_01_pipeline.py lm \
       --train data/train.csv --test data/test.csv \
       --orig data/orig/employee_attrition_hr_2026.csv \
       --model distilbert/distilgpt2 --seed 8008 --fold 0 --out out/x444_8008_f0.npz
     ```
   - GPT-2 `s9009` trên Kaggle TPU: [`src/x431_tpu_s9009.py`](src/x431_tpu_s9009.py).

3. **Tổ hợp `P-11 own` bằng hồi quy logistic điều chuẩn L2 (khoảng 2 phút trên CPU)**
   ```bash
   python3 X_FINAL_SUPER_01_pipeline.py p11 \
     --input-root /path/to/oof_inputs --out-dir out/p11 --lam 0.0001
   ```

4. **Tối ưu AUC theo cặp với `X-602` (khoảng 15–25 phút trên CPU)**
   ```bash
   python3 X_FINAL_SUPER_01_pipeline.py x602 \
     --input-root /path/to/oof_inputs --out-dir out/x602 --ridge-init 0.001
   ```

5. **Kết hợp theo hạng bằng Probit cho `S-46 X-FINAL-SUPER-01` (dưới 5 giây trên CPU)**
   ```bash
   python3 X_FINAL_SUPER_01_pipeline.py blend \
     --test-ids data/test.csv \
     --x602 out/x602/x602_auc_all_mean_test.csv \
     --p11-own out/p11/p11_own_0.0001_test.csv \
     --x470-raw out/x470_*.npz \
     --s9009-raw out/s9009_*.npz \
     --x444-raw out/x444_*.npz \
     --out X-FINAL-SUPER-01.csv
   ```

## 4. Điều kiện và giới hạn tái lập

- **Tài nguyên tính toán** — Huấn luyện 37 mô hình cơ sở, 6 thứ tự cột GPT-2 và DistilGPT2 cần nhiều ngày trên các GPU/TPU. Khác biệt phần cứng và tính không tất định của một số phép tính CUDA/TPU có thể làm AUC dao động khoảng `1e-5`.
- **Đầu vào cho mô hình tổ hợp** — Nhánh tự huấn luyện (`P-11 own`, `S-47`) không dùng dự đoán của cộng đồng. Để chạy `p11`, cần chuẩn bị `bank.npz` chứa thông tin mẫu và fold cùng các tệp dự đoán OOF và test của 37 mô hình. `X-602` và `S-46` còn cần các nguồn dự đoán công khai có giấy phép mở. Xem [bảng kiểm toán](evidence/public_bank_audit.csv) và [mã xử lý nguồn dự đoán](src/public_bank.py).
- **Phạm vi OOF** — Theo [lịch sử nghiên cứu](RESEARCH_HISTORY.md), 4/5 thứ tự cột của `X-470` (`14014, 4004, 11011, 12012`) dùng toàn bộ `train.csv` (`fold 9`) nên không có OOF độc lập. `X-444` hoàn thành 2/5 fold (`8008.0, 8008.1`).
