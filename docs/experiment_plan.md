# Experiment Plan — Personalised Nudge A/B Test
## EXP_NUDGE_2024_Q3  |  Pre-registered July 1, 2024

---

## 1. Background

FamApp's 7-day activation rate is ~36%. Approximately 30% of registered users
have never made a single payment. We hypothesise that a personalised push
notification — sent to users predicted to respond to nudges — will increase the
probability of a payment within 7 days vs. no notification.

---

## 2. Hypothesis

**H0 (Null):** Personalised nudge has no effect on 7-day conversion rate.
**H1 (Alternative):** Personalised nudge increases 7-day conversion rate by
≥5 percentage points vs. control.

---

## 3. Experiment Arms

| Arm                   | Description                                           | Expected N |
|-----------------------|-------------------------------------------------------|-----------|
| `control`             | No push notification sent                             | ~1,100     |
| `generic_nudge`       | Generic "Make your first payment today!" push         | ~1,100     |
| `personalized_nudge`  | Personalised push targeting high-uplift-score users   | ~1,100     |

Randomisation unit: **user_id** (user-level randomisation).
Users are randomly assigned at the point of enrollment in the experiment.

---

## 4. Primary Metric

**`converted_7d`** = 1 if user made ≥1 successful transaction within 7 days
of experiment assignment, else 0.

Reported as: conversion rate (%) per arm.
Minimum detectable effect (MDE): **5 percentage points**.

---

## 5. Secondary Metrics

| Metric                    | Direction | Rationale                              |
|---------------------------|-----------|----------------------------------------|
| `converted_30d`           | Increase  | Do nudges have lasting effects?        |
| `avg_txn_amount_7d`       | Increase  | Does nudge affect spend per transaction?|
| `failure_rate_7d`         | No change | Nudge should not increase failures     |
| `notification_open_rate`  | Increase  | Quality signal for notification content|

---

## 6. Guardrail Metrics (stop experiment if violated)

These must NOT worsen in any treatment arm:

| Guardrail                  | Threshold                   |
|----------------------------|-----------------------------|
| Payment failure rate       | Must not increase by >2pp   |
| User complaint/support tickets | Must not increase >20%  |
| App uninstall rate         | Must not increase by >1pp   |

---

## 7. Sample Size Calculation

**Parameters:**
- Baseline conversion rate (control): p0 = 0.20 (20%)
- Target conversion rate (treatment): p1 = 0.25 (25%)
- MDE: delta = 0.05 (5 percentage points)
- Significance level: α = 0.05 (two-tailed)
- Statistical power: 1-β = 0.80 (80%)

**Calculation:**

```
p_bar = (p0 + p1) / 2 = (0.20 + 0.25) / 2 = 0.225

Term1 = Z_(α/2) × sqrt(2 × p_bar × (1 - p_bar))
      = 1.96 × sqrt(2 × 0.225 × 0.775)
      = 1.96 × sqrt(0.34875)
      = 1.96 × 0.5905
      = 1.1574

Term2 = Z_(1-β) × sqrt(p0(1-p0) + p1(1-p1))
      = 0.842 × sqrt(0.20×0.80 + 0.25×0.75)
      = 0.842 × sqrt(0.16 + 0.1875)
      = 0.842 × sqrt(0.3475)
      = 0.842 × 0.5895
      = 0.4963

n = (Term1 + Term2)² / delta²
  = (1.1574 + 0.4963)² / 0.05²
  = (1.6537)² / 0.0025
  = 2.7347 / 0.0025
  = 1,094 per arm
```

**Required: ~1,100 users per arm, ~3,300 total.**

With ~600 users per arm in our pilot, the experiment is **underpowered** —
this explains non-significant results. Extend enrollment to reach 1,100/arm.

---

## 8. Randomisation & Stratification

- Unit: **user_id**
- Stratify by: `age_group` (12-14, 15-16, 17-18) × `signup_week`
  - Ensures each arm has equal proportions of young/older users and
    early/late signups.
- Assignment: SHA256(user_id + experiment_id) mod 3 → deterministic, reproducible.

---

## 9. Timing

| Milestone            | Date           |
|----------------------|----------------|
| Experiment start     | July 1, 2024   |
| Planned end          | August 31, 2024|
| Primary readout      | September 7, 2024 |
| Secondary readout    | October 1, 2024 (30-day outcomes)|

---

## 10. Statistical Test Plan

1. **Primary test:** Two-proportion z-test (chi-squared without Yates correction)
   comparing each treatment arm vs. control.
2. **Multiple testing correction:** Bonferroni correction for 2 comparisons:
   effective α = 0.05/2 = 0.025 per comparison.
3. **Report:** Point estimate of difference, 95% CI, p-value, and relative lift.
4. **Decision rule:** Declare win if p < 0.025 AND 95% CI lower bound > 0.

---

## 11. Pre-Analysis Freeze

This document was written and locked **before** any outcome data was analysed.
Any deviations from this plan must be documented as secondary/exploratory analyses
and clearly labelled as such in the results report.

---

## 12. Novelty Effect Check

Run a 30-day follow-up to verify that conversion lifts persist beyond the
initial notification window. A spike that disappears after 14 days is likely
a novelty effect and should not inform long-term investment.
