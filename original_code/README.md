# Mã nguồn gốc đầy đủ của mô hình chính `S-46 X-FINAL-SUPER-01` (Dự phòng & Đối chứng)

Thư mục này lưu giữ **nguyên bản 100% (chưa chỉnh sửa)** đúng **`52` tệp mã nguồn và cấu hình gốc** thực sự tham gia tạo nên bài nộp cuối **`S-46 X-FINAL-SUPER-01`** (`ref 60786545`, Private ROC-AUC **`0.83898`**, hạng **`82 / 3.525`** — Top `2.33%`).

> **Phạm vi lọc có chọn lọc:** Kho thực nghiệm ban đầu có hơn `100` tệp mô hình thử nghiệm (bao gồm nhiều hướng bị loại như Pythia-70m `X-446`, các biến thể trung gian và nhánh không dùng). Thư mục này **chỉ giữ đúng `52` tệp thuộc cây phụ thuộc trực tiếp của `S-46`**.

---

## 1. Vai trò của từng nhóm tệp

### A. Khung thực thi 5-Fold cố định & Bộ lắp ghép Kernel (`7` tệp)
| Tệp | Vai trò |
|---|---|
| `harness.py` | Khung huấn luyện 5-fold dùng chung cho mọi mô hình (`StratifiedKFold(5, shuffle=True, random_state=42)`, kiểm tra SHA-256 `split_digest = 6902f8a8...7e67`, cơ chế bagging `BAGS`, đánh giá nửa-fold `HALVES=2`, tự động nối đặc trưng `FIELDS_FROM` cấp 2). |
| `build_kernel.py` | Bộ lắp ghép `harness.py` + `models/<tên>.py` thành kịch bản tự chạy (hỗ trợ `:5` bagged 5, `:5:2` bagged f10, `@2002` đổi seed, `+gpt` dựng `X-470`, `%...` dựng bản TPU JAX). |
| `full_main.py` | Khung huấn luyện trên 100% dữ liệu có nhãn (không holdout). |
| `gpt_main.py` | Khung huấn luyện **`X-470`** (checkpoint định kỳ, hỗ trợ `fold 9` full-train và tùy chọn `--ft`). |
| `tpu_main.py` | Khung huấn luyện **`X-461` (`s9009`, 5 folds)** bằng **JAX trên TPU (`8 x TPU v5 lite`)**. |
| `combine.py`, `compare_blends.py` | Tiện ích căn chỉnh ID/fold, tính ROC-AUC, kiểm định DeLong và tìm tệp `_test.csv` tương ứng với `_oof.csv`. |

### B. 39 tệp mô hình cơ sở trong `models/` (truy ngược đầy đủ từ `S-46`)
| Nhóm mô hình | Danh sách tệp trong `models/` | Vai trò trong `S-46` |
|---|---|---|
| **12 GBDT + `X-270` (`13` tệp)** | `raw.py`, `te.py`, `res.py`, `x05.py`, `x10.py`, `x18.py`, `x23.py`, `x24.py`, `x25.py`, `x26.py`, `x33.py`, `x35.py`, `x270.py` | `12` mô hình GBDT trong `P-11 own` + `x270_bayes_pairs` (thành phần Own thứ `38` trong `X-602`). |
| **Linear / GLM / AODE / MLP / TabM-PLE (`5` tệp)** | `x12.py`, `x27.py`, `x28.py`, `x36.py`, `x38.py` | `5` mô hình phi-GBDT cơ sở trong `P-11 own`. |
| **10 Generative Transformer (`10` tệp)** | `x30.py`, `x31.py`, `x34.py`, `x40.py`, **`x44.py`**, `x46.py`, `x55.py`, `x57.py`, `x61.py`, **`x63.py`** | `9` mô hình trong `P-11` (`x63` chạy 2 seed `1001` & `2002`) + nút phụ thuộc chuyển tiếp **`x44.py`** sinh `x44_gentf_ft_fields.npz` cho `x50, x51, x53`. |
| **8 mô hình cấp 2 trên Field Evidence (`8` tệp)** | `x50.py`, `x51.py`, `x53.py` *(từ `x44`)*; `x56.py`, `x60.py` *(từ `x55`, `x57`)*; `x67.py`, `x68.py`, `x69.py` *(từ `x63`)* | Học tầng 2 trên log-likelihood ratio theo từng cột (`*_fields.npz`) cho `P-11 own`. |
| **3 mô hình ngôn ngữ lớn (`3` tệp)** | `x71.py`, `x431.py`, `x444.py` | `x71` (2 seed `1001`/`2002` trong `P-11`), `x431` (nền tảng `X-470` 5 thứ tự & `X-461 s9009`), `x444` (DistilGPT2 `s8008` folds `0–1`). |

### C. Public Bank, Meta-Stackers & Cấu hình (`6` tệp)
| Tệp | Vai trò |
|---|---|
| `public/bank.py` | Thu thập & lọc các mô hình đơn lẻ công khai (`0.80 < AUC <= 0.8374`, khử trùng lặp tương quan `> 0.99995`) thành `bank.npz`. |
| `public/stack_bank.py` | Bộ giải Ridge Logistic Regression bằng **Newton-Raphson**. |
| `public/robust.py` & `blends/P-11.json` | Huấn luyện **`P-11 own`** (`37` mô hình tự huấn luyện, `--fold-norm`, `--drop ...`, $\lambda = 10^{-4}$) → xuất `p11_own_0.0001_oof/test.csv` (`30%` trọng số `S-46`). |
| `kernels/x504_stack_x72.py` | Huấn luyện **`P-513`** (`37` Own + `348` Public + `10` nguồn bổ sung) → xuất `p513_u6_oof/test.csv` làm đầu vào đối chứng cho `X-602`. |
| `kernels/x602_meta.py` | Huấn luyện **`X-602`** Smooth Pairwise AUC (lưới `4.000` điểm + tích chập nhanh FFT + `L-BFGS-B` trên 4 cấu hình) → xuất `x602_auc_all_mean_oof/test.csv` (`35%` trọng số `S-46`). |

---

## 2. Điều kiện để khởi chạy

### 2.1. Môi trường Python & Thư viện
- **Python `3.10–3.12`**
- **Thư viện bắt buộc:** `numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `numba`, `torch` (CUDA nếu chạy GPU), `transformers`, `pyarrow`.
- **Tùy chọn cho `X-461 s9009` đúng bản gốc TPU:** `jax`, `jaxlib` (bản TPU).

### 2.2. Dữ liệu đầu vào cần chuẩn bị
1. **Dữ liệu cuộc thi (bắt buộc):** `train.csv` (`699.689` dòng) và `test.csv` (`299.867` dòng) của `playground-series-s6e12`.
2. **Dữ liệu HR gốc 2026 (bắt buộc cho `x71`, `x431`, `x444`):** `employee_attrition_hr_2026.csv` (`5.000` dòng) từ `uditjain13/employee-attrition-and-hr-analytics-2026` (giấy phép `CC0`), đặt trong thư mục dữ liệu hoặc trỏ qua biến môi trường `ORIG`.
3. **Trọng số tiền huấn luyện:** `gpt2` và `distilgpt2` (tự tải từ HuggingFace khi có Internet).
4. **Nhánh Public cho `P-513` & `X-602` (chỉ cần nếu tái tạo cả nhánh Public-assisted):**
   - `bank.npz` (hoặc tải `34` nguồn công khai liệt kê trong `../evidence/public_bank_audit.csv`, tạo `manifest.json` có chứa mô hình tên `vedant26s_gpt2_fixed_order_llr` rồi chạy `public/bank.py`).
   - `10` nguồn bổ sung: `next2060/s6e12-oof-judge` (trong thư mục con có tên chứa `oof-judge`), `goodpjw2008/s6e12-attrition-series-artifacts` (trong thư mục con có tên chứa `series-artifacts`), và `omralinovtllama/narwhal-beat-gbms-at-their-game-eda-my-halnet` (`oof_narwhal.csv`, `test_members.csv`).

### 2.3. Tài nguyên phần cứng
- **Stacking (`P-11`, `P-513`, `X-602`) & ghép cuối `S-46`:** CPU + RAM `>= 16–32 GB`.
- **Huấn luyện lại toàn bộ 39 mô hình cơ sở + LLM:** GPU CUDA `>= 16 GB VRAM` (và TPU nếu chạy đúng bản JAX của `X-461`), tổng thời gian quy đổi khoảng `50–60` giờ GPU/TPU.

---

## 3. Hướng dẫn sử dụng theo thứ tự phụ thuộc (DAG)

> **Lưu ý cấu trúc thư mục của `build_kernel.py` gốc:** `build_kernel.py` tìm `harness.py` và `models/*.py` tại đường dẫn `../EXEC` (tương ứng cấu trúc repo gốc khi thi). Khi chạy trực tiếp từ thư mục này, tạo liên kết `EXEC -> original_code` (hoặc sửa dòng `ROOT = ...` trong `build_kernel.py` trỏ về thư mục hiện tại).

### Bước 1 — Lắp ghép và huấn luyện các mô hình Own (`x44` → `37 mô hình P-11` + `x270`)
```bash
# Ví dụ lắp ghép kernel từ harness.py + models/*.py:
python3 build_kernel.py x44 raw:5 te:5 res:5 x05:5 x10:5 x12:5 x18:5 \
  x23:5:2 x24:5 x25:5:2 x26:5:2 x27:5:2 x28:5:2 x33:5 x35:5 x36:5 x38 \
  x30 x31 x34 x40 x46 x55 x57 x61 x63 x63@2002 \
  x50 x51 x53 x56:5 x60:5 x67:5 x68 x69:5 x71 x71@2002 x270

# Chạy từng kernel (phải chạy x44, x55, x57, x63 trước các mô hình cấp 2 x50/51/53/56/60/67/68/69):
ORIG=./orig python3 kernels/<ten_kernel>.py --data ./data --out ./out/own
```
*(Lưu ý bản gốc `harness.py` tìm tệp `*_fields.npz` của `x44, x55, x57, x63` trong `/kaggle/input`; khi chạy ngoài Kaggle cần đặt `*_fields.npz` tại vị trí tương ứng hoặc truyền thư mục đầu ra vào hàm `add_fields`.)*

### Bước 2 — Lọc Public Bank, chạy `P-11`, `P-513` và `X-602`
```bash
# 1. Tạo bank.npz (nếu dựng từ manifest.json):
python3 public/bank.py --data ./data --manifest ./public/manifest.json --out ./all_inputs/public

# 2. Chạy P-11 own (đúng tham số blends/P-11.json):
python3 public/robust.py --id P-11 --bank ./all_inputs/public/bank.npz \
  --skip-sources --path 0.01 0.003 0.001 --fold-norm \
  --drop "^amanatar|^subodhdahal|^next2060judge|fo10|fieldllr|10f|hierboost|hierglm" \
  --own ./out/own/<37_file_oof.csv> --out ./all_inputs/p11

# 3. Gom toàn bộ OOF/test Own + P-11 + Public Bank + 10 nguồn extra dưới cùng 1 thư mục mẹ ./all_inputs rồi chạy P-513 -> X-602:
python3 kernels/x504_stack_x72.py ./all_inputs ./all_inputs/p513
python3 kernels/x602_meta.py      ./all_inputs ./all_inputs/x602
```

### Bước 3 — Huấn luyện các nhánh LLM cuối (`X-470`, `X-461 s9009`, `X-444`)
```bash
# Lắp ghép kernel X-470 (checkpoint + fold 9 full-data), X-431 (base), X-444 (DistilGPT2), và X-461 (TPU JAX):
python3 build_kernel.py x431 x431+gpt x444 "x431%9009.0,9009.1,9009.2,9009.3,9009.4"

# X-470: seed 5005 folds 0,1,2 (bản base, KHÔNG dùng --ft) + 4 seed fold 9 full-data (--ft 0):
ORIG=./orig python3 kernels/x431.py --data ./data --out ./out/x470_s5005 --seed 5005 --folds 0,1,2
for SEED in 4004 11011 12012 14014; do
  ORIG=./orig python3 kernels/x470.py --data ./data --out ./out/x470_s${SEED} --seed ${SEED} --folds 9 --ft 0
done

# X-461 (s9009, bản gốc chạy TPU JAX):
ORIG=./orig python3 kernels/x431_tpu_9009f0_9009f1_9009f2_9009f3_9009f4.py --data ./data --out ./out/x461_s9009

# X-444 (DistilGPT2 s8008 folds 0,1):
ORIG=./orig python3 kernels/x444.py --data ./data --out ./out/x444_s8008 --seed 8008 --folds 0,1
```

### Bước 4 — Hợp nhất cuối `S-46 X-FINAL-SUPER-01`
Đọc `x602_auc_all_mean_test.csv` (`35%`), `p11_own_0.0001_test.csv` (`30%`), key `"pte"` của 5 thứ tự `X-470` (`15%`, gộp 3 fold của `s5005` thành 1 thứ tự trước khi lấy trung bình đều với 4 seed `fold 9`), key `"pte"` của 5 fold `X-461 s9009` (`10%`) và 2 fold `X-444` (`10%`), chuẩn hóa **Probit Rank** $z = \Phi^{-1}((\mathrm{rank}(p)-0.5)/N)$ rồi xuất $\hat{p} = \Phi(s/\sigma_s)$ theo đúng công thức trong [`../X_FINAL_SUPER_01_pipeline.py`](../X_FINAL_SUPER_01_pipeline.py).
