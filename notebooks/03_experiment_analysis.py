# =============================================================================
# 03_experiment_analysis.py  —  A/B Test Analysis
# =============================================================================
# Run:  python3 notebooks/03_experiment_analysis.py
# Full experiment readout: conversion rates, chi-squared, CI, power analysis.
# =============================================================================

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

BASE    = os.path.join(os.path.dirname(__file__), "..")
DATA    = os.path.join(BASE, "data")
CHARTS  = os.path.join(BASE, "outputs", "charts")
OUTPUTS = os.path.join(BASE, "outputs")

BLUE, ORANGE, GREEN, RED = "#4C72B0", "#DD8452", "#55A868", "#C44E52"

def save(name):
    plt.savefig(os.path.join(CHARTS, name), dpi=150, bbox_inches="tight"); plt.close()

# ─── LOAD ─────────────────────────────────────────────────────────────────────
tx  = pd.read_csv(os.path.join(DATA, "transactions.csv"), parse_dates=["txn_time"])
exp = pd.read_csv(os.path.join(DATA, "experiment_assignments.csv"), parse_dates=["assigned_at"])

# ─── BUILD OUTCOMES ───────────────────────────────────────────────────────────
print("=== Experiment Analysis ===")
tx_succ = tx[tx.status=="success"][["user_id","txn_time"]].copy()

def check_conv(row):
    t0 = row["assigned_at"]
    t1 = t0 + pd.Timedelta(days=7)
    return int(any((tx_succ.user_id==row.user_id) &
                   (tx_succ.txn_time.between(t0, t1))))

exp_u = exp.drop_duplicates("user_id").copy()
exp_u["converted"] = exp_u.apply(check_conv, axis=1)

# ─── ARM SUMMARY ──────────────────────────────────────────────────────────────
arm_summary = (exp_u.groupby("arm")
                     .agg(users=("user_id","count"), conversions=("converted","sum"))
                     .assign(rate=lambda d: d.conversions/d.users*100)
                     .round(2))
print("\nArm Summary:")
print(arm_summary.to_string())

# ─── STATISTICAL TESTS ────────────────────────────────────────────────────────
def two_prop_test(df, arm_a, arm_b):
    a = df[df.arm == arm_a]
    b = df[df.arm == arm_b]
    n_a, c_a = len(a), a.converted.sum()
    n_b, c_b = len(b), b.converted.sum()
    p_a, p_b = c_a/n_a, c_b/n_b

    # Chi-squared test (Pearson, no Yates correction)
    table = [[c_a, n_a-c_a], [c_b, n_b-c_b]]
    chi2, pval, _, _ = stats.chi2_contingency(table, correction=False)

    # 95% confidence interval for absolute difference
    diff  = p_b - p_a
    se    = np.sqrt(p_a*(1-p_a)/n_a + p_b*(1-p_b)/n_b)
    ci_lo = diff - 1.96*se
    ci_hi = diff + 1.96*se

    # Relative lift
    lift_rel = (p_b - p_a)/p_a*100

    print(f"\n  {arm_a}  vs  {arm_b}")
    print(f"    {arm_a}:  {c_a}/{n_a}  = {p_a*100:.2f}%")
    print(f"    {arm_b}: {c_b}/{n_b}  = {p_b*100:.2f}%")
    print(f"    Absolute diff:  {diff*100:+.2f}pp")
    print(f"    Relative lift:  {lift_rel:+.1f}%")
    print(f"    95% CI:         [{ci_lo*100:.2f}pp, {ci_hi*100:.2f}pp]")
    print(f"    Chi2={chi2:.3f}  p={pval:.4f}  {'✓ SIGNIFICANT (p<0.05)' if pval<0.05 else '✗ Not significant'}")
    return {"arm_a":arm_a,"arm_b":arm_b,"p_a":p_a,"p_b":p_b,
            "diff":diff,"ci_lo":ci_lo,"ci_hi":ci_hi,"pval":pval,"chi2":chi2}

print("\n--- Statistical Tests ---")
r1 = two_prop_test(exp_u, "control", "generic_nudge")
r2 = two_prop_test(exp_u, "control", "personalized_nudge")
r3 = two_prop_test(exp_u, "generic_nudge", "personalized_nudge")

# ─── POWER ANALYSIS ───────────────────────────────────────────────────────────
print("\n--- Post-Hoc Power Analysis ---")
ctrl_rate = exp_u[exp_u.arm=="control"]["converted"].mean()
n_per_arm = arm_summary["users"].min()

for delta in [0.03, 0.05, 0.07]:
    p0   = ctrl_rate
    p1   = p0 + delta
    pbar = (p0 + p1) / 2
    se   = np.sqrt(2 * pbar * (1-pbar))
    z_a  = 1.96
    # sample size for 80% power
    z_b  = 0.842
    num  = (z_a * np.sqrt(2*pbar*(1-pbar)) + z_b * np.sqrt(p0*(1-p0)+p1*(1-p1)))**2
    n_req= int(np.ceil(num / delta**2))
    print(f"  delta={delta*100:.0f}pp → need {n_req:,} per arm  "
          f"(current: {n_per_arm:,}, {'OK' if n_per_arm>=n_req else 'UNDERPOWERED'})")

# ─── CHARTS ───────────────────────────────────────────────────────────────────
# Conversion rate by arm
arms    = ["control", "generic_nudge", "personalized_nudge"]
labels  = ["Control", "Generic\nNudge", "Personalized\nNudge"]
rates   = [arm_summary.loc[a,"rate"] if a in arm_summary.index else 0 for a in arms]
ns      = [arm_summary.loc[a,"users"] if a in arm_summary.index else 0 for a in arms]

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(labels, rates, color=[BLUE, ORANGE, GREEN], edgecolor="white", width=0.5)
for bar, n, r in zip(bars, ns, rates):
    ax.text(bar.get_x()+bar.get_width()/2, r+0.3, f"{r:.1f}%\nn={n:,}",
            ha="center", va="bottom", fontsize=9)
ax.set_title("7-Day Conversion Rate by Experiment Arm", fontsize=13, fontweight="bold")
ax.set_ylabel("Conversion Rate (%)"); ax.set_ylim(0, max(rates)*1.35)
ax.yaxis.set_major_formatter(mtick.PercentFormatter())
save("13_experiment_results.png")

# Confidence interval plot
fig, ax = plt.subplots(figsize=(8, 4))
comparisons = [
    ("Control vs\nGeneric", r1["p_a"]*100, r1["p_b"]*100, r1["pval"]),
    ("Control vs\nPersonalized", r2["p_a"]*100, r2["p_b"]*100, r2["pval"]),
]
for i, (label, base, treat, pval) in enumerate(comparisons):
    ax.barh(i*1.2,   base,  height=0.4, color=BLUE,   label="Control" if i==0 else "")
    ax.barh(i*1.2+0.45, treat, height=0.4, color=GREEN, label="Treatment" if i==0 else "")
    sig = "✓ p<0.05" if pval < 0.05 else "n.s."
    ax.text(max(base, treat) + 0.5, i*1.2+0.2, sig, va="center", fontsize=9)
ax.set_yticks([0.2, 1.4]); ax.set_yticklabels(["Control vs Generic", "Control vs Personalized"])
ax.set_xlabel("Conversion Rate (%)")
ax.set_title("Experiment Arm Comparison", fontsize=12, fontweight="bold")
ax.legend(loc="lower right"); ax.xaxis.set_major_formatter(mtick.PercentFormatter())
save("17_arm_comparison.png")

# Save experiment results
results = pd.DataFrame([
    {"comparison": "Control vs Generic",      **{k: r1[k] for k in ["p_a","p_b","diff","ci_lo","ci_hi","pval"]}},
    {"comparison": "Control vs Personalized", **{k: r2[k] for k in ["p_a","p_b","diff","ci_lo","ci_hi","pval"]}},
])
results.to_csv(os.path.join(OUTPUTS, "experiment_results.csv"), index=False)
print("\nExperiment results saved to outputs/experiment_results.csv")
print("\n=== Done ===")
