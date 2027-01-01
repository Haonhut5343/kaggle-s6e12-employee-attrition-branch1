# Kaggle Playground Series S6E12 — Predicting Employee Attrition (Branch 1 Research Report & Codebase)

- **Author:** Lê Nhựt Hào (`25520502`, Kaggle: `mytivi268`) — Group 30 (Branch 1), CS116 *Python Programming for Machine Learning*, University of Information Technology (UIT – VNU-HCM)
- **Final Official Private Rank:** **`82 / 3,525` (Top `2.33%`, `▲ +509` shakeup)** — Final Submission `S-46 X-FINAL-SUPER-01`: Private ROC-AUC **`0.83898`** | Public ROC-AUC **`0.83901`** (`Priv − Pub = -0.00003`)
- **Best 100% Self-Trained (`Track Own`) Private:** **`0.83894`** (`S-47 X-470-5orders-own`, zero external community predictions)
- **Validation Discipline:** Fixed `StratifiedKFold(5, shuffle=True, random_state=42)` (split SHA-256 `6902f8a8...7e67`), strict separation of `Track Own` vs `Track Public-assisted`, zero Public-LB post-fitting, and full 36-submission Kaggle API audit trail.

> **How to navigate this repository:**
> - **2–5 minutes (Overview):** Read this [`README.md`](README.md) for the architecture, equations, key results, and figures.
> - **30–45 minutes (Full Research Narrative):** Read [`RESEARCH_HISTORY.md`](RESEARCH_HISTORY.md) (12 chapters in Vietnamese) documenting every hypothesis, failed direction (`S-08`, `X-446 Pythia-70m`), pivot, and pre-deadline vs post-deadline analysis.
> - **Verification & Reproduction:** Inspect [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md), [`REFERENCES.md`](REFERENCES.md), [`X_FINAL_SUPER_01_pipeline.py`](X_FINAL_SUPER_01_pipeline.py), [`src/`](src/), and raw Kaggle API exports in [`evidence/`](evidence/).

---

## Repository Structure

```text
kaggle-s6e12-employee-attrition-branch1/
├── README.md                        # Research overview, equations, milestone results, and quickstart
├── RESEARCH_HISTORY.md              # 12-chapter Vietnamese research history (hypotheses, pivots, failures, lessons)
├── REPRODUCIBILITY.md               # Environment, data sources, execution stages, and reproducibility boundaries
├── REFERENCES.md                    # Direct academic citations, model cards, and dataset licences
├── X_FINAL_SUPER_01_pipeline.py     # Unified standalone Python pipeline (stages: eda, lm, p11, x602, blend)
├── requirements.txt                 # Core Python dependencies
├── src/
│   ├── eda_report.py                # Reproducible quantitative EDA on 699,689 rows (half-open intervals [a, b))
│   ├── x63_gentf_split.py           # From-scratch Generative Tabular Transformer with split int/decimal tokens
│   ├── x431_gpt2_trainer.py         # 2-stage GPT-2 / DistilGPT2 fine-tuning & FP32 Bayes LLR inference
│   ├── x431_tpu_s9009.py            # Multi-column-order GPT-2 training on Kaggle TPU (seed 9009)
│   ├── public_bank.py               # Open-licence single-model public bank audit & filtering (419 -> 348)
│   ├── p11_own_stack.py             # P-11 own Ridge Logistic stacker (37 self-trained models, Newton solver)
│   └── x602_smooth_auc.py           # X-602 Smooth Pairwise AUC meta-stacker (4,000-bin FFT + L-BFGS-B)
├── evidence/
│   ├── KAGGLE_EVIDENCE.md           # Kaggle API verification report (retrieved 2027-01-01T05:30Z)
│   ├── eda_report_results.json      # Verified point-biserial correlations & binned attrition rates
│   ├── submissions.csv              # Raw Kaggle API export of all 36 submissions (mytivi268)
│   ├── public_leaderboard.csv       # Full 3,525-team Public Leaderboard export
│   ├── private_top20.csv            # Official Top 20 Private Leaderboard export
│   ├── own_model_inventory.csv      # Complete inventory of 37 self-trained models across 5 families
│   ├── public_bank_audit.csv        # Source-level licence & filtering audit (419 -> 348)
│   ├── llm_screening_results.csv    # Architecture screening log (PASS/FAIL gates & deferred runs)
│   └── experiment_summary.csv       # Structured 36-submission log (track, OOF scope, Public, Private)
└── figures/
    ├── eda_attrition_rates.svg      # Observed attrition rates across key feature intervals (N = 699,689)
    ├── llm_screening.svg            # Generative & Causal LLM screening (5-Fold OOF vs 2-Fold vs Fold-0 FAIL)
    ├── submission_progress.svg      # 12-milestone Public vs Private progression (Track Own vs Public-assisted)
    └── final_ensemble.svg           # S-46 X-FINAL-SUPER-01 5-source Probit Rank architecture
```

---

## Key Modeling & Engineering Highlights

### 1. Data Audit & Quantitative EDA (`src/eda_report.py`, `evidence/eda_report_results.json`)
Automated verification on `train.csv` (`699,689` rows, `27` features, `17.7918%` positive) and `test.csv` (`299,867` rows) confirmed **`0` missing values**, **`0` duplicate IDs**, **`0` train–test ID overlap**, and **`0` duplicate feature rows**.
- Strongest univariate linear associations (point-biserial `r`): `engagement_score` (`-0.3790`: `< 3.0` `76.60%` vs `>= 8.5` `1.47%`), `burnout_score` (`+0.3773`: `< 3.0` `2.96%` vs `>= 8.5` `73.33%`), `manager_support_score` (`-0.2905`), `work_life_balance_score` (`-0.2502`), and `overtime_hours_per_week` (`+0.2405`: `[0, 2)h` `5.99%` vs `>= 15h` `49.68%`).
- **Staircase decimal structure:** `8` one-decimal numeric columns contain only `65–182` unique values with `9.99%–23.56%` landing on exact integers — motivating integer/decimal split tokenization in `X-63`.

### 2. Generative Tabular Modeling & Multi-Order Causal LLMs (`src/x63_gentf_split.py`, `src/x431_gpt2_trainer.py`)
After discriminative tree models saturated around OOF `0.8370`, we shifted to class-conditional generative modeling $P_\theta(x \mid y)$:
- **Split-token Generative Transformer (`X-63` / `X-64`):** Splitting one-decimal numbers into integer + decimal tokens lifted standalone generative OOF from `0.836040` (`X-55`) to **`0.837280`** (`X-63`, Private `0.83858` alone — beating our 19-model tabular stack `S-06` `0.83827` by `+0.00031`).
- **2-Stage Pretrained Causal LLMs (`GPT-2 Small`, `DistilGPT2`):** Fine-tuned first on the `5,000`-row original CC0 HR dataset (`60` epochs, `lr = 5e-5`, shuffled columns), then on competition rows (`5` epochs, `lr = 7e-5`, `torch.compile`, `SDPA`, pruned vocabulary, **`Float32LMHead`**) across multiple fixed column permutations $\pi$, scored by Bayes Log-Likelihood Ratio with log prior odds:

$$s(x) = \log P_\theta(x \mid y = 1) - \log P_\theta(x \mid y = 0) + \log\frac{\pi_1}{1 - \pi_1}, \qquad \hat{p}(y = 1 \mid x) = \frac{1}{1 + e^{-s(x)}}$$

| Experiment | Architecture & Hardware | Eval Scope | Single AUC | Impact / Screening Decision |
|---|---|---|---:|---|
| `X-63` / `X-64` | GenTF split int/dec tokens (Kaggle GPU) | 5-Fold OOF | `0.837280` / `0.837305` | **PASS** — core of `P-11 own` |
| `X-71` / `X-72` | GPT-2 Small, 2 fixed orders (Colab GPU) | 5-Fold OOF | `0.836872` / `0.836872` | **PASS** — lifted `P-09 own` `0.837528 -> 0.837714` |
| `X-461` (`s9009`) | GPT-2 Small, order `9009` (Kaggle TPU) | 5-Fold OOF | delta logged | **PASS** — `+0.000022` on `P-11 own` (`5/5` folds up, lower95 `+0.000009`) |
| `X-470` (`5` orders) | GPT-2 Small: `5005` (3f) + `4` full-data `fold 9` (Colab T4) | Mixed | — (full-data) | **PASS** — Private `0.83894` (`S-47` Own) / `0.83896` (`S-48` Pub) |
| `X-444` | DistilGPT2, 6 layers, `~2x` faster (Colab T4) | 2-Fold OOF | `0.837132` (`f0: 0.836981`, `f1: 0.837282`) | **PASS** — `+0.0000235` avg on `P-11 own`; `10%` raw in `S-46` |
| `X-446` | Pythia-70m (Colab T4) | Fold-0 Gate | `0.829104` | **FAIL** — `-0.000062` on `P-11 own`; stopped after Fold 0 |

![LLM Screening](figures/llm_screening.svg)

### 3. Two Complementary Meta-Stackers & Final Probit Blend (`src/p11_own_stack.py`, `src/x602_smooth_auc.py`)
- **`P-11 own` (37 self-trained models, 5 families):** Per-fold Probit normal scores $Z \in \mathbb{R}^{699,689 \times 37}$ stacked via L2-regularized Logistic Regression (Newton solver, $\lambda = 10^{-4}$), achieving 5-fold OOF **`0.837714`** (`S-19`: Public `0.83896`, Private `0.83888`).
- **`X-602` Smooth Pairwise AUC (38 own + 348 cleaned public + 10 extra public):** Directly optimizes a smooth pairwise ranking surrogate pulled toward the Ridge initialization $\tilde{w}_0$:

$$\mathcal{L}_{\tau, \lambda}(w) = \frac{1}{|P|\,|N|}\sum_{i \in P}\sum_{j \in N} \log\!\left(1 + \exp\!\left(-\frac{s_i - s_j}{\tau}\right)\right) + \frac{\lambda}{2}\|w - \tilde{w}_0\|_2^2, \quad s = Z w$$

  Loss and gradient over `~71.6B` positive–negative pairs are approximated via linear interpolation on a `4,000`-point grid + FFT convolution (`scipy.signal.fftconvolve`) and optimized with `L-BFGS-B` across `4` $(\tau, \lambda) \in \{1.0, 0.4\} \times \{0.01, 0.001\}$ settings (`S-45`: OOF **`0.837909`**). Spearman rank correlation against `X-605` was `0.9999`, motivating dropping `X-605` in favor of `S-46`.
- **`S-46 X-FINAL-SUPER-01` (`X_FINAL_SUPER_01_pipeline.py`):** Combines `5` raw prediction streams (avoiding direct double-counting of `P-11 own`) via Probit Rank Transform $z_k = \Phi^{-1}((\text{rank}(p_k) - 0.5)/N)$ ($N = 299,867$):

$$s = 0.35\, z_{\text{X-602}} + 0.30\, z_{\text{P-11 own}} + 0.15\, z_{\text{X-470 raw}} + 0.10\, z_{\text{s9009 raw}} + 0.10\, z_{\text{X-444 raw}}, \qquad \hat{p} = \Phi\!\left(\frac{s}{\sigma_s}\right)$$

![Final Ensemble Architecture](figures/final_ensemble.svg)

---

## Experimental Progression (12 Key Milestones of 36 Verified Submissions)

Full 36-submission log: [`evidence/experiment_summary.csv`](evidence/experiment_summary.csv) and [`evidence/submissions.csv`](evidence/submissions.csv).

| Sub | Track | Milestone & Configuration | OOF Scope | OOF AUC | Public (20%) | **Private (80%)** | `Priv − Pub` |
|---|---|---|---|---:|---:|---:|---:|
| `S-02` | Own | `v1` Baseline 5-fold GBDT (`X-01`) | Full 5-fold | `0.836531` | `0.83803` | `0.83771` | `-0.00032` |
| `S-05` | Own | `v2` Feature eng. + 13m Ridge stack (`V-13`) | Full 5-fold | `0.837055` | `0.83859` | `0.83822` | `-0.00037` |
| `S-06` | Own | `v3` `P-02 own` (19 self-trained models, nested Ridge) | Full 5-fold | `0.837095` | `0.83865` | `0.83827` | `-0.00038` |
| `S-07` | Public-ass. | `v3` `P-04` (21 own + 419 unfiltered public, ridge `3e-3`) | Full 5-fold | `0.837832` | `0.83888` | `0.83882` | `-0.00006` |
| `S-09` | Public-ass. | `v3` `P-06` (30 own + **348 cleaned public**, ridge `1e-3`) | Full 5-fold | `0.837831` | `0.83887` | `0.83884` | `-0.00003` |
| `S-10` | Own | `v4` `X-63` standalone GenTF split tokens | Full 5-fold | `0.837280` | `0.83864` | `0.83858` | `-0.00006` |
| `S-19` | Own | `v4` `P-11 own` (37 own models incl. `X-71/72`, ridge `1e-4`) | Full 5-fold | `0.837714` | `0.83896` | `0.83888` | `-0.00008` |
| `S-22` | Public-ass. | `v5` `P-530-t-mix-gpt` (`0.8 P-513-u6 + 0.1 X-71 + 0.1 X-72`) | Full 5-fold | `0.837883` | `0.83897` | `0.83895` | `-0.00002` |
| `S-45` | Public-ass. | `v6` `X-602-auc-all-mean` (Smooth Pairwise AUC, 4 configs) | Full 5-fold | **`0.837909`** | `0.83893` | `0.83890` | `-0.00003` |
| `S-47` | Own | `v7` `X-470-5orders-own` (`0.75 P-11 own + 0.25` 5 GPT-2 orders) | Mixed | — | `0.83898` | **`0.83894`** | `-0.00004` |
| `S-48` | Public-ass. | `v7` `X-470-5orders-public` (`0.75 P-11 pub + 0.25` 5 GPT-2 orders) | Mixed | — | `0.83897` | `0.83896` | `-0.00001` |
| **`S-46`** | **Public-ass.** | **`v8` `X-FINAL-SUPER-01` (5 raw sources, Probit `35/30/15/10/10`)** | **Mixed** | — | **`0.83901`** | **`0.83898`** | **`-0.00003`** |

![Submission Progress](figures/submission_progress.svg)

---

## Honest Limitations & Academic Transparency
- **Heuristic Final Weights & Dependence:** The `35/30/15/10/10` weights in `S-46` were chosen heuristically (not nested-CV optimized) because `4/5` orders in `X-470` are `fold 9` full-data and `X-444` completed `2/5` folds. The five streams are not strictly independent (`X-602` and `P-11 own` share self-trained base models).
- **Ranking Score vs Calibration:** $\hat{p} = \Phi(s/\sigma_s)$ is a ranking score for ROC-AUC; probability calibration (Brier Score / LogLoss) was not evaluated.
- **Public Bank Provenance:** Public-assisted models use only openly licensed single-model OOFs (`CC0-1.0`, `Apache 2.0`, `CC BY 4.0`, `MIT`), filtered from `419` to `348` ([`evidence/public_bank_audit.csv`](evidence/public_bank_audit.csv)). Small Private deltas (`1e-5` to `2e-5`) are reported as *observed differences*, not statistically tested claims.

---

## Quickstart

```bash
pip install -r requirements.txt
```

Run any stage via the unified standalone pipeline [`X_FINAL_SUPER_01_pipeline.py`](X_FINAL_SUPER_01_pipeline.py) (see [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for full instructions):

```bash
python3 X_FINAL_SUPER_01_pipeline.py eda   --train ./data/train.csv --out ./evidence/eda_report_results.json
python3 X_FINAL_SUPER_01_pipeline.py lm    --train ./data/train.csv --test ./data/test.csv --orig ./data/orig/employee_attrition_hr_2026.csv --model gpt2 --seed 4004 --fold 9 --out ./out/x470_4004_f9.npz
python3 X_FINAL_SUPER_01_pipeline.py p11   --input-root ./inputs --out-dir ./out/p11 --lam 0.0001
python3 X_FINAL_SUPER_01_pipeline.py x602  --input-root ./inputs --out-dir ./out/x602 --ridge-init 0.001
python3 X_FINAL_SUPER_01_pipeline.py blend --test-ids ./data/test.csv --x602 ./out/x602/x602_auc_all_mean_test.csv --p11-own ./out/p11/p11_own_0.0001_test.csv --x470-raw ./out/x470_*.npz --s9009-raw ./out/s9009_*.npz --x444-raw ./out/x444_*.npz --out ./X-FINAL-SUPER-01.csv
```

## License
Code in this repository is released under the MIT License. Competition data belongs to Kaggle Playground Series S6E12; the original HR dataset (`uditjain13/employee-attrition-and-hr-analytics-2026`) is CC0.
