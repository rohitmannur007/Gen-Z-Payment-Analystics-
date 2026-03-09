# FamApp Product Analytics
### End-to-End Data Analytics Portfolio Project

> A complete, production-grade product analytics project built for **FamApp** — a teen payments app operating in India. This project covers everything from synthetic data generation to SQL queries, Python EDA, machine learning (uplift modelling), A/B experiment analysis, and a live interactive web dashboard.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [What We Built — End to End](#2-what-we-built--end-to-end)
3. [Repository Structure](#3-repository-structure)
4. [The Data](#4-the-data)
5. [Analysis Modules](#5-analysis-modules)
6. [SQL Queries](#6-sql-queries)
7. [Machine Learning — Uplift Model](#7-machine-learning--uplift-model)
8. [A/B Experiment Analysis](#8-ab-experiment-analysis)
9. [Interactive Dashboard](#9-interactive-dashboard)
10. [Key Results & Findings](#10-key-results--findings)
11. [How to Run Everything](#11-how-to-run-everything)
12. [Project Deliverables](#12-project-deliverables)
13. [Skills Demonstrated](#13-skills-demonstrated)

---

## 1. Project Overview

**FamApp** is a fictional Indian fintech startup targeting teenagers (ages 12–18), giving them a supervised digital wallet and UPI payment card managed alongside a parent account.

This project simulates the work of a **Product Data Analyst / Analytics Engineer** at FamApp during 2024. It covers:

- Designing and generating a realistic synthetic dataset (5 tables, 40,000+ rows)
- Writing 20 SQL queries across activation, retention, RFM, and experiment readout
- Building a full Python EDA and ML pipeline (feature engineering, uplift model, A/B test)
- Delivering a PDF documentation package and a Power BI dashboard guide
- Building a fully interactive web dashboard with 6 analysis tabs

**Tech Stack:** Python · Pandas · Scikit-learn · Matplotlib · Seaborn · SQL · Chart.js · HTML/CSS/JS

---

## 2. What We Built — End to End

### Phase 1 — Data Generation
We wrote a reproducible synthetic data generator (`generate_data.py`) that creates 5 interlinked CSV files with realistic patterns — funnel drop-offs, seasonal transaction growth, RFM variety, A/B experiment arms, and notification engagement. All randomness is seeded for reproducibility (`SEED=42`).

### Phase 2 — SQL Analysis Layer
We wrote 20 SQL queries in 10 thematic sections covering every core product analytics question — activation funnel, WAU/MAU/DAU, cohort retention, RFM scoring, payment failure analysis, notification CTR, experiment read-out, and GMV by category. These queries are ready to run against any SQL engine (PostgreSQL, BigQuery, Redshift).

### Phase 3 — Python EDA
We ran a full exploratory data analysis producing 18 charts saved as PNGs — daily signups, age distribution, marketing source breakdown, transaction amount distribution, WAU trend, payment failure rates by method, activation funnel bars, cohort retention heatmap, RFM scatter, feature importance, ITE distribution, experiment arm comparison, and uplift by decile.

### Phase 4 — Feature Engineering & ML
We engineered 12 user-level features (recency, frequency windows, monetary, failure count, weekend ratio, lifetime) with a strict feature cutoff date to prevent data leakage, then trained a T-Learner uplift model and scored every user in the experiment with an Individual Treatment Effect (ITE) estimate.

### Phase 5 — A/B Experiment Analysis
We ran a pre-registered three-arm notification experiment (control / generic nudge / personalized nudge), performed chi-squared statistical tests, calculated 95% confidence intervals, computed the sample size needed for 80% power, and identified that the experiment was underpowered at ~600 users per arm.

### Phase 6 — Deliverables
We generated two PDFs (project documentation + Power BI dashboard guide), created three Jupyter notebooks, wrote two reusable Python modules, and built a full-featured interactive HTML dashboard with dark neon aesthetics.

---

## 3. Repository Structure

```
famapp-product-analytics/
│
├── data/                          # Generated datasets (5 CSVs)
│   ├── users.csv
│   ├── transactions.csv
│   ├── events.csv
│   ├── notifications.csv
│   └── experiment_assignments.csv
│
├── data_generation/
│   └── generate_data.py           # Reproducible synthetic data generator
│
├── notebooks/
│   ├── 01_EDA.ipynb               # Exploratory Data Analysis
│   ├── 02_features_and_model.ipynb # Feature engineering + T-Learner uplift
│   └── 03_experiment_analysis.ipynb # A/B test stats + sample size calc
│
├── models/
│   ├── feature_pipeline.py        # Standalone feature engineering module (importable)
│   └── uplift_model.py            # T-Learner class with fit/predict_ite methods
│
├── sql/
│   └── all_queries.sql            # 20 production-ready SQL queries (10 sections)
│
├── outputs/
│   ├── charts/                    # 18 PNG charts from the analysis
│   ├── user_rfm_segments.csv      # RFM segment labels for every user
│   ├── user_features.csv          # 12-feature matrix (5,000 users)
│   ├── top_uplift_users.csv       # Top 200 users by ITE uplift score
│   └── experiment_results.csv     # Per-arm conversion stats
│
├── docs/
│   ├── experiment_plan.md         # Pre-registered A/B test analysis plan
│   └── instrumentation_spec.md    # SDK event tracking spec for engineers
│
├── analysis.py                    # Full end-to-end analysis script
├── run_all.sh                     # One-command pipeline runner
└── README.md                      # This file
```

---

## 4. The Data

All data is **synthetically generated** but engineered to reflect realistic product behaviour.

### Tables

| Table | Rows | Description |
|---|---|---|
| `users.csv` | 5,000 | User profiles — age (12–18), city, device OS, marketing source, signup timestamp |
| `transactions.csv` | 9,688 | Payment attempts — amount, method, status, merchant category, error code |
| `events.csv` | ~11,840 | Product funnel events — signup_complete, add_payment_method, start_txn, txn_success |
| `notifications.csv` | ~12,458 | Push/SMS notifications — variant, channel, sent_at, open/click actions |
| `experiment_assignments.csv` | 1,782 | A/B arm assignments — user_id, arm, assigned_at |

### Key Design Decisions
- **30% of users never transact** — realistic churn / activation failure
- **7% failure rate** across 5 error codes (INSUFF_FUNDS, BANK_DECLINE, TIMEOUT, WRONG_PIN, LIMIT_EXCEEDED)
- **UPI = 55%** of payment method volume (accurate for India teen market)
- **Transaction amounts**: Gaussian(180, 100) INR, clipped at ₹10 minimum
- **Experiment window starts July 2024** — prevents pre-treatment bias
- **City distribution**: Bengaluru 22%, Mumbai 20%, Delhi 18% (Tier-1 weighted)
- `SEED=42` throughout for full reproducibility

---

## 5. Analysis Modules

### `analysis.py` — Full Pipeline

Running `python3 analysis.py` executes the entire analysis end to end:

1. **Load & sanity checks** — shape, null counts, duplicate detection
2. **EDA** — 18 charts saved to `outputs/charts/`
3. **Activation funnel** — step-over-step drop-off from events table
4. **Cohort retention heatmap** — cohort_week × week_n pivot (0–12 weeks)
5. **RFM segmentation** — K-Means (4 clusters) + rule-based labelling
6. **Feature engineering** — 12 features, cutoff date 2024-06-30
7. **T-Learner uplift model** — two Random Forest models (treated / control)
8. **A/B experiment** — chi-squared test, 95% CI, lift, sample size power calculation

### `models/feature_pipeline.py` — Standalone Feature Builder

```python
from models.feature_pipeline import build_features

features = build_features(data_dir="data/", feature_date="2024-06-30")
```

Also callable from CLI:
```bash
python3 models/feature_pipeline.py --data data/ --output outputs/user_features.csv --date 2024-06-30
```

**12 features built:**

| Feature | Description |
|---|---|
| `recency_days` | Days since last successful transaction (999 if never) |
| `freq_7d` | Successful transactions in last 7 days |
| `freq_30d` | Successful transactions in last 30 days |
| `freq_90d` | Successful transactions in last 90 days |
| `avg_amount_30d` | Average transaction amount in last 30 days |
| `total_amount_30d` | Total spend in last 30 days |
| `fail_count_30d` | Number of failed transactions in last 30 days |
| `weekend_ratio` | Proportion of transactions occurring on weekends |
| `lifetime_days` | Days since account signup |
| `age` | User age (12–18) |
| `device_enc` | Encoded device OS (android=0, ios=1) |
| `source_enc` | Encoded marketing source |

### `models/uplift_model.py` — T-Learner Class

```python
from models.uplift_model import TLearner, load_experiment_data

df = load_experiment_data()
model = TLearner()
model.fit(X, y, T)

ite_scores = model.predict_ite(X)   # P(convert|treat) - P(convert|control)
importance = model.feature_importance(FEATURE_COLS)
```

---

## 6. SQL Queries

`sql/all_queries.sql` contains **20 queries in 10 sections**, all production-ready:

| Section | Queries | What they answer |
|---|---|---|
| 1 — Sanity Checks | 2 | Row counts, null checks across all tables |
| 2 — Activation Funnel | 2 | 7-day and 30-day activation rates by marketing source |
| 3 — Engagement | 3 | DAU, WAU, MAU with rolling window calculations |
| 4 — Cohort Retention | 2 | Weekly cohort retention pivot using DATE_TRUNC |
| 5 — RFM Scoring | 2 | NTILE(5) scoring on Recency, Frequency, Monetary |
| 6 — Payment Failures | 3 | Failure rate by method, error code breakdown, weekly trend |
| 7 — Notification CTR | 2 | Open rate and click rate by variant and channel |
| 8 — Experiment | 2 | Per-arm 7-day conversion with chi-squared-ready counts |
| 9 — User Growth | 1 | Daily signups, cumulative users, by OS and source |
| 10 — Revenue | 1 | GMV by week and merchant category |

---

## 7. Machine Learning — Uplift Model

### Why Uplift Modelling?
Standard conversion models predict *who will convert* regardless of treatment. Uplift modelling predicts *who will convert because of the treatment* (the "persuadables"). This lets us send notifications only to users who will actually respond — avoiding wasted spend on "sure things" and "lost causes."

### T-Learner Architecture

```
           Users
             │
    ┌─────────────────┐
    │                 │
Treated (T=1)    Control (T=0)
    │                 │
Model_T (RF)     Model_C (RF)
    │                 │
P(Y=1|T=1, x)   P(Y=1|T=0, x)
    │                 │
    └────── ITE ──────┘
         = Model_T(x) - Model_C(x)
```

- **Model_T**: Random Forest trained on treated users (arm ≠ control), predicting 7-day conversion
- **Model_C**: Random Forest trained on control users, predicting 7-day conversion
- **ITE (Individual Treatment Effect)**: The difference — how much the nudge lifts conversion probability for each specific user
- **Hyperparameters**: 150 trees, max_depth=6, random_state=42

### Results
- CV AUC on treated model: **0.69 ± ~0.04**
- ITE mean: ~0.003 (small positive average lift across population)
- Top decile users show meaningfully higher ITE — targeting the top 200 users would concentrate the effect

### Output
`outputs/top_uplift_users.csv` — 200 users with highest predicted ITE, with their key features for prioritisation.

---

## 8. A/B Experiment Analysis

### Design

| Arm | Description | Users |
|---|---|---|
| `control` | No notification sent | 619 |
| `generic_nudge` | Standard "Don't forget to transact" push | 580 |
| `personalized_nudge` | Nudge tailored to user's top merchant category | 583 |

- **Primary metric**: Binary conversion — ≥1 successful transaction within 7 days of assignment
- **Randomisation**: User-level assignment
- **Analysis**: Two-proportion chi-squared test (two-tailed, α = 0.05)

### Results

| Comparison | Control Rate | Test Rate | Lift | p-value | Significant? |
|---|---|---|---|---|---|
| Control vs Generic | 19.87% | 20.00% | +0.7% | 0.9554 | ✗ No |
| Control vs Personalized | 19.87% | 16.98% | −14.5% | 0.1970 | ✗ No |

### Why Not Significant?

The experiment was **underpowered**. With ~600 users per arm, we can only reliably detect lifts of ~10 percentage points. To detect the target 5pp lift at 80% power (α = 0.05):

| Target Lift | Users Needed per Arm | Total (3 arms) |
|---|---|---|
| +5pp (20% → 25%) | **1,094** | **3,282** |
| +7pp | 560 | 1,680 |
| +10pp | 280 | 840 |

**Recommendation:** Extend the experiment by 3 more weeks to reach ~1,100 users per arm before drawing any conclusions. Also review personalized nudge content — it shows a directional negative effect that warrants investigation.

### Pre-registration

The full experiment plan (hypothesis, decision rules, guardrail metrics, subgroup analysis plan) is in `docs/experiment_plan.md`, timestamped before the experiment launched — following good scientific practice.

---

## 9. Interactive Dashboard

`FamApp_Dashboard.html` — a single-file, zero-dependency interactive web dashboard built with Chart.js and vanilla HTML/CSS/JS.

### 6 Tabs

| Tab | Charts & Content |
|---|---|
| **Executive Summary** | 5 KPI cards · WAU line chart · Monthly GMV bar chart · Weekly signups · GMV by category (horizontal bar) · City donut |
| **Activation Funnel** | Animated drop-off funnel · Funnel volume bar chart · Activation by channel · Source breakdown table |
| **Cohort Retention** | W0/W1/W4/W12 stat cards · Full retention heatmap (colour-coded) · Average retention curve line chart |
| **RFM Segments** | 6 segment tiles with actions · Segment share donut · Avg spend bar · Action plan table · Recency vs Frequency bubble chart |
| **A/B Experiment** | Arm comparison bars · Statistical results table · Alert status · Sample size calculator table · Notification engagement chart |
| **Operations** | 4 health stat cards · Failure rate by method · Error code horizontal bar · Alert status grid · Payment volume donut |

### Design
- Dark space theme with animated neon orbs
- Colour palette: Pink `#FF3CAC` · Cyan `#00F5D4` · Lime `#A8FF3E` · Yellow `#FFD93D` · Violet `#6C63FF` · Coral `#FF6B6B`
- Fonts: Syne (headers) + DM Sans (body)
- Fully responsive — works on mobile and desktop

**To open:** Just double-click `FamApp_Dashboard.html` in any browser. No server needed.

---

## 10. Key Results & Findings

### Activation
- **68.9%** of all registered users made at least one successful payment
- **Biggest leak**: 35% of users never add a payment method — the #1 fix opportunity
- **Facebook** is the best acquisition channel at 72.4% activation rate vs 68–69% for others
- Product bottleneck, not channel quality: the gap between channels is only ~6pp

### Engagement
- WAU grew **30×** from January (2) to December (637)
- Monthly GMV grew **97×** from January (₹4,924) to December (₹4,75,811)
- Q4 alone accounts for **55% of full-year GMV**

### User Segments
| Segment | Users | Avg Spend (₹) | Avg Recency | Action |
|---|---|---|---|---|
| Champions | 725 | 815.8 | 8.4 days | Reward & upsell |
| Loyal | 731 | 561.8 | 26.7 days | Loyalty perks |
| At Risk | 610 | 573.5 | 105.4 days | Win-back campaign |
| Lost | 768 | 214.9 | 140.6 days | Re-activation offer |
| New Users | 390 | 228.6 | 10.3 days | Onboarding nudge |
| Potential | 220 | 209.2 | 37.1 days | Engagement push |

### Payment Health
- Overall failure rate: **6.69%** (target <8% — healthy ✓)
- Card has the highest failure rate at **7.31%** — approaching threshold
- Wallet is the healthiest method at **5.97%**
- Top error: BANK_DECLINE (137 failures, 21.1% of all failures)

### Experiment
- No statistically significant effect detected — experiment underpowered
- Personalized nudge directionally negative (−14.5%) — content needs review
- Need 1,094 users per arm (currently ~600) to detect 5pp lift with 80% power

---

## 11. How to Run Everything

### Prerequisites

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy
```

### Option A — Run Everything at Once

```bash
bash run_all.sh
```

This will:
1. Generate all 5 CSVs in `data/`
2. Run the full analysis, saving 18 charts to `outputs/charts/`
3. Save RFM, features, uplift CSVs to `outputs/`

### Option B — Step by Step

```bash
# Step 1: Generate data
python3 data_generation/generate_data.py

# Step 2: Run full analysis
python3 analysis.py

# Step 3: Run feature pipeline (standalone)
python3 models/feature_pipeline.py --data data/ --output outputs/user_features.csv

# Step 4: Run uplift model (standalone)
python3 models/uplift_model.py
```

### Option C — Jupyter Notebooks

```bash
pip install jupyter
jupyter notebook notebooks/
```

Open in order:
1. `01_EDA.ipynb`
2. `02_features_and_model.ipynb`
3. `03_experiment_analysis.ipynb`

### Dashboard

No setup needed — just open `FamApp_Dashboard.html` in any modern browser.

---

## 12. Project Deliverables

| Deliverable | File | Description |
|---|---|---|
| Full Analysis Script | `analysis.py` | End-to-end Python analysis |
| Data Generator | `data_generation/generate_data.py` | Reproducible synthetic data |
| SQL Queries | `sql/all_queries.sql` | 20 production-ready queries |
| EDA Notebook | `notebooks/01_EDA.ipynb` | Annotated Jupyter notebook |
| ML Notebook | `notebooks/02_features_and_model.ipynb` | Feature engineering + uplift |
| Experiment Notebook | `notebooks/03_experiment_analysis.ipynb` | A/B test analysis |
| Feature Pipeline | `models/feature_pipeline.py` | Importable feature module |
| Uplift Model | `models/uplift_model.py` | T-Learner class |
| Interactive Dashboard | `FamApp_Dashboard.html` | 6-tab web dashboard |
| RFM Output | `outputs/user_rfm_segments.csv` | Segmented user list |
| Feature Matrix | `outputs/user_features.csv` | 12 features × 5,000 users |
| Top Uplift Users | `outputs/top_uplift_users.csv` | 200 highest-ITE users |
| 18 Charts | `outputs/charts/*.png` | PNG visualisations |
| Experiment Plan | `docs/experiment_plan.md` | Pre-registered test plan |
| Instrumentation Spec | `docs/instrumentation_spec.md` | SDK event spec for engineers |

---

## 13. Skills Demonstrated

| Area | What we did |
|---|---|
| **Data Engineering** | Designed 5-table relational schema, generated 40,000+ rows of realistic synthetic data with correct statistical distributions |
| **SQL** | Window functions, CTEs, NTILE, DATE_TRUNC, cohort pivot, rolling aggregations, chi-squared input queries |
| **Python / Pandas** | Data loading, cleaning, merging, time-series resampling, pivot tables, cohort analysis |
| **Data Visualisation** | 18 publication-quality charts (line, bar, heatmap, scatter, funnel, donut) |
| **Statistical Analysis** | Chi-squared test, confidence intervals, power analysis, sample size calculation |
| **Machine Learning** | Feature engineering with leakage prevention, T-Learner uplift model, cross-validation, feature importance |
| **Product Analytics** | Activation funnel, cohort retention, RFM segmentation, WAU/MAU, A/B experiment design and analysis |
| **Frontend / Dashboard** | Full-featured interactive single-page web app (Chart.js, HTML/CSS/JS) — no framework |
| **Documentation** | Pre-registered experiment plan, SDK instrumentation spec, annotated notebooks, this README |

---

## Author Notes

This is a **portfolio project** — all data is synthetic and FamApp is a fictional company. The goal was to demonstrate a complete, realistic, end-to-end analytics workflow that would reflect the kind of work done inside a growth-stage Indian fintech startup.

Every design decision in the data generation, SQL, and modelling reflects real-world considerations — activation funnel drop-offs, data leakage prevention in features, underpowered experiments, RFM segment action mapping — not just textbook examples.

---

*Built end-to-end with Python, SQL, and Chart.js · 2024*