# Hướng dẫn tái lập thí nghiệm — Nhánh 1 (`mytivi268`)

Tài liệu này hướng dẫn cài đặt môi trường, chuẩn bị dữ liệu và thực thi notebook chính thức [`CS116_Nhom30_Nhanh1_S6E12_Full_S46_Pipeline.ipynb`](CS116_Nhom30_Nhanh1_S6E12_Full_S46_Pipeline.ipynb) theo ba chế độ (`VERIFY_ONLY`, `REPRODUCE_S46`, `FULL_TRAIN`), đồng thời nêu rõ điều kiện và giới hạn tái lập.

> **Nguyên tắc độc lập tài khoản:** Giảng viên hoặc người kiểm chứng **không cần sử dụng tài khoản Kaggle cá nhân của sinh viên**. Mọi dữ liệu đầu vào đều thuộc cuộc thi công khai hoặc bộ dữ liệu có giấy phép mở (được liệt kê chi tiết tại [`REFERENCES.md`](REFERENCES.md) và [`evidence/public_bank_audit.csv`](evidence/public_bank_audit.csv)).

---

## 1. Môi trường Python, thư viện và quy ước chia dữ liệu

- **Phiên bản Python:** `3.10–3.12` (thí nghiệm gốc chạy trên Linux của Kaggle CPU/GPU/TPU và Google Colab T4; notebook hỗ trợ kiểm định đa nền tảng Windows / Linux / macOS).
- **Cài đặt thư viện:** xem phân nhóm theo từng chế độ tại [`requirements.txt`](requirements.txt):
  - Tối thiểu cho `VERIFY_ONLY` và `REPRODUCE_S46`: `numpy`, `pandas`, `scipy` (cùng `jupyter`/`nbformat` để mở và chạy `.ipynb`).
  - Bổ sung cho `FULL_TRAIN`: `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `numba`, `torch`, `transformers`, `pyarrow`.
  - Tùy chọn cho nhánh TPU gốc (`X-461 s9009` bản JAX): `jax`, `jaxlib`.
- **Lược đồ kiểm định chéo cố định:**
  - `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` (`scikit-learn`).
  - Mã SHA-256 kiểm chứng bảng phân chia fold: `6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67` (tự kiểm tra bên trong `harness.py`).

---

## 2. Cấu hình chế độ chạy trong Notebook

Trong Cell cấu hình đầu tiên của [`CS116_Nhom30_Nhanh1_S6E12_Full_S46_Pipeline.ipynb`](CS116_Nhom30_Nhanh1_S6E12_Full_S46_Pipeline.ipynb), chọn `MODE` trực tiếp hoặc truyền biến môi trường:

```python
MODE             = os.environ.get("S6E12_MODE", "VERIFY_ONLY")   # "VERIFY_ONLY" | "REPRODUCE_S46" | "FULL_TRAIN"
DATA_DIR         = os.environ.get("S6E12_DATA_DIR", "./data")
ORIG_DIR         = os.environ.get("S6E12_ORIG_DIR", "./orig")
PUBLIC_BANK_DIR  = os.environ.get("S6E12_PUBLIC_DIR", "./public")
S46_INPUTS_DIR   = os.environ.get("S6E12_S46_DIR", None)
OFFICIAL_S46_CSV = os.environ.get("S6E12_OFFICIAL_CSV", None)
WORK_OUT         = os.environ.get("S6E12_OUT_DIR", "./s6e12_outputs")
ONLY_STAGES      = None  # Chỉ áp dụng cho FULL_TRAIN nếu muốn chạy từng giai đoạn
```

---

## 3. Ba chế độ thực thi

### A. `VERIFY_ONLY` (mặc định — không huấn luyện, không cần tải dữ liệu)

Chế độ này kiểm tra toàn vẹn mã nguồn hợp nhất và logic ghép cuối trên CPU phổ thông trong dưới 1 phút:

1. Trích xuất toàn bộ **`54` tệp Python** vào `./s6e12_pipeline/` (gồm `51` tệp `.py` từ [`original_code/`](original_code/) cùng `eda_report.py`, `s46_blend.py` và `orchestrator.py`).
2. Dùng `build_kernel.py` lắp ghép đầy đủ **`42` kernel** thực thi và phân tích cú pháp AST trên toàn bộ `54` tệp nguồn và `42` kernel sinh ra.
3. Kiểm tra tính đóng của đồ thị phụ thuộc DAG (`FIELDS_FROM`, `stage0_x44` → `stage1_own38` → `P-11` → `P-513` → `X-602` → `S-46`), tham số `--fold-norm` của `P-11` và tên tệp đầu ra `x602_auc_all_mean_test.csv`.
4. Giải nén khối nhị phân LZMA chứa **5 vector thứ hạng trung gian độc lập** (`x602`, `p11_own`, `x470_5orders`, `s9009_5folds`, `x444_2folds`), kiểm tra SHA-256 của khối trung gian và kiểm chứng trực tiếp các bất biến số học (`min`, `q25`, `median`, `mean`, `std`, `q75`, `max`, `head5`, `tail5`) với ngưỡng sai số đa nền tảng `atol = 1e-12`.

> `VERIFY_ONLY` **không huấn luyện mô hình** và **không xuất `submission.csv`**.

---

### B. `REPRODUCE_S46` (tái tạo tệp nộp `S-46` trên CPU)

Chế độ này chạy công thức tổ hợp Probit Rank `35/30/15/10/10` (`s46_blend.py`) để xuất `./s6e12_outputs/submission.csv` (`299,867` dòng) với hai tùy chọn đầu vào:

1. **Cách 1 — Từ 5 vector thứ hạng trung gian đã đóng gói trong phụ lục notebook (mặc định khi `S46_INPUTS_DIR = None`):**
   - Chỉ cần đặt `test.csv` của cuộc thi (giữ nguyên thứ tự gốc) vào `DATA_DIR` (`./data/test.csv`).
   - Phụ lục đóng gói 5 vector thứ hạng trung gian độc lập (`x602`, `p11_own`, `x470_5orders`, `s9009_5folds`, `x444_2folds`, nén `LZMA + Base85`), **không nhúng tệp đáp án cuối `X-FINAL-SUPER-01.csv`**.
2. **Cách 2 — Từ `14` tệp `.npz` và `2` tệp `.csv` dự đoán trung gian gốc (`S46_INPUTS_DIR`):**
   - Truyền đường dẫn thư mục chứa đủ `x602_auc_all_mean_test.csv`, `p11_own_0.0001_test.csv`, 7 tệp NPZ của `X-470` (`s5005` folds `0–2` và `s4004/14014/11011/12012` fold `9`), 5 tệp NPZ của `X-461` (`s9009` folds `0–4`) và 2 tệp NPZ của `X-444` (`s8008` folds `0–1`).
   - Hàm đọc `read_prediction_strict()` chỉ lấy khóa `"pte"`/`"test_pred"` trên tệp `.npz` (tránh đọc nhầm `"pva"`).

**Phân biệt kết quả kiểm chứng trực tiếp và kiểm chứng lịch sử:**
- **Kiểm chứng trực tiếp (LIVE):** Notebook luôn tự kiểm tra số dòng (`299,867`), khớp chính xác `id` với `test.csv`, không có `NaN`/`Inf`, và đối chiếu các bất biến số học của vector dự đoán với `atol = 1e-12`. Nếu người dùng truyền thêm đường dẫn `OFFICIAL_S46_CSV`, notebook tính trực tiếp LIVE các chỉ số `MAE`, `Max Absolute Error`, `Pearson`, `Spearman` và `np.allclose`.
- **Kiểm chứng lịch sử (`S46_HISTORICAL_BENCHMARK`):** Giá trị `Max Absolute Error = 1.11e-16` trên Linux (`SciPy 1.18.1`) so với bài nộp chính thức `X-FINAL-SUPER-01.csv` (`ref 60786545`) là bằng chứng đối chiếu đã đo trước đó và được ghi chú tách biệt; không thay thế phép đo trực tiếp khi không truyền `OFFICIAL_S46_CSV`. Ngoài ra, SHA-256 của tệp CSV sinh trên Windows/macOS có thể khác ở chữ số thập phân thứ 16 (1-ULP của hàm `norm.ppf`/`norm.cdf` giữa các bản `scipy`/`libm`), nên notebook dùng bất biến số học `atol = 1e-12` thay vì so khớp cứng hash CSV giữa các hệ điều hành.

---

### C. `FULL_TRAIN` (huấn luyện đầy đủ từ dữ liệu gốc)

#### 1. Cấu trúc thư mục đầu vào
```text
./data/
├── train.csv                                  # 699,689 dòng (Kaggle playground-series-s6e12)
└── test.csv                                   # 299,867 dòng (Kaggle playground-series-s6e12)

./orig/
└── employee_attrition_hr_2026.csv             # 5,000 dòng (CC0: uditjain13/employee-attrition-and-hr-analytics-2026)

./public/                                      # Chỉ cần cho nhánh Public-assisted (P-513, X-602)
├── bank.npz                                   # Hoặc manifest.json + các tệp OOF/test công khai để bank.py tạo bank.npz
├── oof-judge/                                 # Thư mục con có tên chứa "oof-judge" (next2060/s6e12-oof-judge)
├── series-artifacts/                          # Thư mục con có tên chứa "series-artifacts" (goodpjw2008/s6e12-attrition-series-artifacts)
├── oof_narwhal.csv                            # Từ omralinovtllama/narwhal-beat-gbms-at-their-game-eda-my-halnet
└── test_members.csv                           # Từ omralinovtllama/narwhal-beat-gbms-at-their-game-eda-my-halnet
```

Nếu người dùng có tài khoản Kaggle của riêng mình và đã cài `kaggle` CLI, có thể tải hai bộ dữ liệu gốc bằng:

```bash
mkdir -p data orig
kaggle competitions download -c playground-series-s6e12 -p data
unzip -oq data/playground-series-s6e12.zip -d data
kaggle datasets download -d uditjain13/employee-attrition-and-hr-analytics-2026 --unzip -p orig
```

Đối với nhánh Public:
- **348 nguồn công khai đã lọc:** Danh sách nguồn gốc, giấy phép mở (`CC0-1.0`, `Apache 2.0`, `CC BY 4.0`, `MIT`) và quy tắc lọc (`419 → 348`) nằm tại [`evidence/public_bank_audit.csv`](evidence/public_bank_audit.csv). Khi dựng `bank.npz` từ `manifest.json` bằng `public/bank.py`, cần bảo đảm nguồn có tên `vedant26s_gpt2_fixed_order_llr` xuất hiện trong `manifest.json` vì `x504_stack_x72.py` và `x602_meta.py` tham chiếu trực tiếp khóa này.
- **10 nguồn bổ sung (`X602_EXTRA_PUBLIC`):** Đặt trong `PUBLIC_BANK_DIR` đúng cấu trúc thư mục con chứa `oof-judge` và `series-artifacts` kèm hai tệp `oof_narwhal.csv`, `test_members.csv`.
- **Trọng số tiền huấn luyện:** `gpt2` và `distilbert/distilgpt2` (tự tải từ Hugging Face khi có Internet).

#### 2. Thứ tự thực thi các giai đoạn trong `orchestrator.py`
1. **EDA định lượng (tùy chọn):** `python3 s6e12_pipeline/eda_report.py --train ./data/train.csv --out ./s6e12_outputs/eda_report_results.json` (khoảng 10 giây trên CPU; khớp cấu hình `[a, b)`, `ddof=0`, `Yes=1 / No=0` của [`evidence/eda_report_results.json`](evidence/eda_report_results.json)).
2. **`stage0_x44`:** Huấn luyện nút phụ thuộc chuyển tiếp `x44_gentf_ft` để sinh `x44_gentf_ft_fields.npz` cho nhóm mô hình Field Evidence tầng 2 (`x50`, `x51`, `x53`).
3. **`stage1_own38`:** Huấn luyện lần lượt `37` mô hình của `P-11 own` (từ `35` tệp mô hình trong `models/`, bao gồm các nút sinh `fields.npz` là `x55`, `x57`, `x63` trước các mô hình tầng 2 `x56`, `x60`, `x67`, `x68`, `x69`, và 2 seed của `x63`, `x71`) cộng thêm `x270_bayes_pairs` (thành phần Own thứ `38` cấp cho `X-602`).
4. **`stage2_stackers`:**
   - Nếu chưa có `bank.npz` nhưng có `manifest.json`, chạy `public/bank.py`.
   - Chạy `public/robust.py` với `--fold-norm --skip-sources --drop ...` để tạo **`P-11 own`** (`p11_own_0.0001_oof/test.csv`).
   - Chạy `kernels/x504_stack_x72.py` tạo **`P-513`** (`p513_u6_oof/test.csv`).
   - Chạy `kernels/x602_meta.py` tối ưu Smooth Pairwise AUC tạo **`X-602`** (`x602_auc_all_mean_oof/test.csv`).
5. **`stage3_llms`:** Huấn luyện 3 nhánh mô hình ngôn ngữ cuối:
   - **`X-470` (`x431` / `x431+gpt`):** `s5005` folds `0,1,2` (bản base, không `--ft`) và `4` thứ tự `4004, 14014, 11011, 12012` ở `fold 9` toàn bộ dữ liệu (`--ft 0`).
   - **`X-461` (`s9009`, 5 folds):** Trong quá trình thi chạy bằng `tpu_main.py` (JAX trên `8 x TPU v5 lite`); trong `orchestrator.py` của notebook chạy bằng nhánh PyTorch `x431.py`.
   - **`X-444` (`DistilGPT2`):** `s8008` folds `0,1`.
6. **`stage4_s46`:** Chạy `s46_blend.py` ghép 5 nguồn theo trọng số Probit `35/30/15/10/10` ra `./s6e12_outputs/submission.csv`.

Có thể chạy chọn lọc từng giai đoạn bằng cách gán ví dụ `ONLY_STAGES = ["stage2_stackers", "stage4_s46"]`.

#### 3. Yêu cầu tài nguyên phần cứng
- **Stacking (`P-11`, `P-513`, `X-602`) & ghép cuối `S-46`:** CPU đa nhân, RAM `>= 16–32 GB` (khoảng 20–30 phút tổng cộng).
- **Huấn luyện toàn bộ 39 tệp mô hình + 3 nhánh LLM cuối:** GPU CUDA `>= 16 GB VRAM` (và TPU nếu muốn chạy đúng bản gốc `tpu_main.py` bằng JAX cho `X-461`), tổng thời gian quy đổi ước tính `50–60` giờ GPU/TPU.

---

## 4. Điều kiện và giới hạn tái lập

1. **Trạng thái kiểm thử `FULL_TRAIN`:** Các module trong [`original_code/`](original_code/) đều đã chạy thực tế từng phần trên Kaggle và Google Colab trong quá trình thi; tuy nhiên chế độ `FULL_TRAIN` của notebook hợp nhất **chưa được chạy xuyên suốt từ đầu đến cuối trên một môi trường sạch duy nhất** do chi phí tính toán lớn.
2. **Khác biệt TPU JAX so với PyTorch ở `X-461 (s9009)`:** Trong quá trình thi, `s9009` chạy trên `8 x TPU v5 lite` qua `tpu_main.py` (JAX). Để tiện chạy trên máy GPU phổ thông, `orchestrator.py` trong notebook dùng `x431.py` (PyTorch), vì vậy điểm tái huấn luyện `s9009` có thể chênh nhẹ so với bản TPU gốc. Nếu có TPU, có thể dựng trực tiếp kernel JAX bằng `build_kernel.py "x431%9009.0,9009.1,9009.2,9009.3,9009.4"` (xem [`original_code/README.md`](original_code/README.md)).
3. **Tính không tất định phần cứng và phiên bản thư viện:** Khác biệt kiến trúc GPU/CPU, thao tác dấu phẩy động trên CUDA/TPU và phiên bản thư viện có thể làm ROC-AUC dao động quanh mức `1e-5` khi huấn luyện lại từ đầu.
4. **Phạm vi OOF của thành phần LLM cuối:** `4/5` thứ tự cột của `X-470` (`14014, 4004, 11011, 12012`) huấn luyện trên toàn bộ tập `train.csv` (`fold 9`, không có OOF độc lập), còn `X-444` hoàn thành `2/5` fold (`8008.0, 8008.1`).
5. **Phụ thuộc nguồn công khai bên ngoài cho nhánh Public-assisted:** Nhánh Own (`P-11 own`, `S-47`) chỉ cần dữ liệu cuộc thi và dữ liệu HR gốc CC0; nhánh Public-assisted (`P-513`, `X-602`, `S-46`) phụ thuộc vào khả năng truy cập hiện tại của các dataset công khai trên Kaggle nêu trong [`evidence/public_bank_audit.csv`](evidence/public_bank_audit.csv).

*(Ghi chú lưu trữ: phiên bản tổng hợp Python trước đây được giữ tại [`legacy/X_FINAL_SUPER_01_pipeline.py`](legacy/X_FINAL_SUPER_01_pipeline.py) chỉ để đối chiếu lịch sử, không còn là điểm chạy chính.)*
