# Reproducibility Guide — Branch 1 (`mytivi268`)

This document defines the exact environment, data sources, execution stages, and practical boundaries for reproducing the experiments in this repository.

## 1. Environment & Dependencies

- **Python:** `3.11+` / `3.12` (competition kernels ran on Kaggle Linux CPU/GPU/TPU and Google Colab T4).
- **Core packages:** See [`requirements.txt`](requirements.txt) (`numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `torch`, `transformers`).
- **Fixed Cross-Validation Split:**
  - `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` (`scikit-learn`).
  - Verified fold-assignment SHA-256 digest: `6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67`.

## 2. Data Acquisition (Not Committed to Git)

No competition data (`train.csv`, `test.csv`), model checkpoints, or row-level prediction matrices are stored in this repository.

```bash
mkdir -p data/orig
kaggle competitions download -c playground-series-s6e12 -p data
unzip -oq data/playground-series-s6e12.zip -d data

kaggle datasets download -d uditjain13/employee-attrition-and-hr-analytics-2026 --unzip -p data/orig
```

## 3. Stage-by-Stage Execution

All core stages of Branch 1 are unified in [`X_FINAL_SUPER_01_pipeline.py`](X_FINAL_SUPER_01_pipeline.py) and also preserved individually in [`src/`](src/):

1. **Stage 1 — Quantitative EDA (`~10s` CPU):**
   ```bash
   python3 X_FINAL_SUPER_01_pipeline.py eda \
     --train data/train.csv \
     --out evidence/eda_report_results.json
   ```
   Reproduces every correlation and binned attrition rate in [`evidence/eda_report_results.json`](evidence/eda_report_results.json) (half-open intervals `[a, b)`, population std `ddof=0`, `Yes=1 / No=0`).

2. **Stage 2 — Generative Tabular Causal LLMs (`2–4.5h` per order on T4 GPU):**
   - GPT-2 Small (`X-470` orders `5005, 14014, 4004, 11011, 12012`):
     ```bash
     python3 X_FINAL_SUPER_01_pipeline.py lm \
       --train data/train.csv --test data/test.csv \
       --orig data/orig/employee_attrition_hr_2026.csv \
       --model gpt2 --seed 4004 --fold 9 --out out/x470_4004_f9.npz
     ```
   - DistilGPT2 (`X-444`, folds `0` and `1`):
     ```bash
     python3 X_FINAL_SUPER_01_pipeline.py lm \
       --train data/train.csv --test data/test.csv \
       --orig data/orig/employee_attrition_hr_2026.csv \
       --model distilbert/distilgpt2 --seed 8008 --fold 0 --out out/x444_8008_f0.npz
     ```
   - GPT-2 `s9009` on Kaggle TPU: [`src/x431_tpu_s9009.py`](src/x431_tpu_s9009.py).

3. **Stage 3 — `P-11 own` Ridge Logistic Stacker (`~2 min` CPU):**
   ```bash
   python3 X_FINAL_SUPER_01_pipeline.py p11 \
     --input-root /path/to/oof_inputs --out-dir out/p11 --lam 0.0001
   ```

4. **Stage 4 — `X-602` Smooth Pairwise AUC Meta-Stacker (`~15–25 min` CPU):**
   ```bash
   python3 X_FINAL_SUPER_01_pipeline.py x602 \
     --input-root /path/to/oof_inputs --out-dir out/x602 --ridge-init 0.001
   ```

5. **Stage 5 — Final Probit Rank Blend `S-46 X-FINAL-SUPER-01` (`<5s` CPU):**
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

## 4. Reproducibility Boundaries (Honest Disclosure)

- **Compute & Nondeterminism:** Training all `37` self-trained base models plus `6` GPT-2 column orders and `DistilGPT2` requires distributed GPU/TPU compute over multiple days; CUDA/TPU kernel nondeterminism may cause minor floating-point variance (`~1e-5` AUC) across hardware generations.
- **Public Bank Dependency (`Track Public-assisted` only):** `Track Own` (`P-11 own`, `S-47`) is 100% self-contained without community OOF files. Reproducing `X-602` and `S-46` additionally requires downloading the openly licensed single-model public OOF datasets audited in [`evidence/public_bank_audit.csv`](evidence/public_bank_audit.csv) and filtering them via [`src/public_bank.py`](src/public_bank.py).
- **Partial & Full-Data Components:** As documented in [`RESEARCH_HISTORY.md`](RESEARCH_HISTORY.md), `4/5` orders of `X-470` (`14014, 4004, 11011, 12012`) were trained on `100%` of `train.csv` (`fold 9`, no independent OOF), and `X-444` completed `2/5` folds (`8008.0, 8008.1`).
