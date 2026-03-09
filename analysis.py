"""
analysis.py
===========
End-to-end analysis for FamApp Product Analytics.

Sections
--------
1. Load data & basic sanity checks
2. Exploratory Data Analysis  → charts saved to outputs/charts/
3. Activation funnel
4. Cohort retention heatmap
5. RFM segmentation (K-Means)
6. User feature engineering
7. Uplift model (T-Learner with RandomForest – no external deps)
8. Experiment analysis (A/B test)

Run:  python3 analysis.py
Outputs saved to: outputs/charts/  and  outputs/
"""

import os
import json
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")           # non-interactive backend (no display needed)
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")

# ─── PATHS ────────────────────────────────────────────────────────────────────
BASE    = os.path.dirname(os.path.abspath(__file__))
DATA    = os.path.join(BASE, "data")
CHARTS  = os.path.join(BASE, "outputs", "charts")
OUTPUTS = os.path.join(BASE, "outputs")
os.makedirs(CHARTS,  exist_ok=True)
os.makedirs(OUTPUTS, exist_ok=True)

# ─── PLOT STYLE ───────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
BLUE, ORANGE, GREEN, RED = "#4C72B0", "#DD8452", "#55A868", "#C44E52"


def save(name):
    """Save current figure to charts folder and close."""
    path = os.path.join(CHARTS, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {path}")


# =============================================================================
# SECTION 1 — LOAD DATA
# =============================================================================
print("\n=== Section 1: Loading data ===")

users  = pd.read_csv(os.path.join(DATA, "users.csv"),        parse_dates=["signup_at"])
tx     = pd.read_csv(os.path.join(DATA, "transactions.csv"), parse_dates=["txn_time"])
events = pd.read_csv(os.path.join(DATA, "events.csv"),       parse_dates=["event_time"])
notifs = pd.read_csv(os.path.join(DATA, "notifications.csv"),parse_dates=["sent_at"])
exp    = pd.read_csv(os.path.join(DATA, "experiment_assignments.csv"), parse_dates=["assigned_at"])

for name, df in [("users", users), ("transactions", tx), ("events", events),
                 ("notifications", notifs), ("experiment", exp)]:
    nulls = df.isnull().sum().sum()
    print(f"  {name:20s}  shape={df.shape}  nulls={nulls}")

# Quick KPIs
print(f"\n  Total users          : {len(users):,}")
print(f"  Total transactions   : {len(tx):,}")
print(f"  Successful txns      : {(tx.status=='success').sum():,}")
print(f"  Failed txns          : {(tx.status=='fail').sum():,}")
print(f"  Failure rate         : {(tx.status=='fail').mean()*100:.1f}%")
success_users = tx[tx.status=="success"]["user_id"].nunique()
print(f"  Users with ≥1 success: {success_users:,} ({success_users/len(users)*100:.1f}%)")


# =============================================================================
# SECTION 2 — EDA CHARTS
# =============================================================================
print("\n=== Section 2: EDA charts ===")

# --- 2.1  Daily signups over time -------------------------------------------
daily_signups = users.set_index("signup_at").resample("D").size().reset_index(name="signups")

fig, ax = plt.subplots(figsize=(12, 4))
ax.fill_between(daily_signups["signup_at"], daily_signups["signups"],
                alpha=0.6, color=BLUE)
ax.plot(daily_signups["signup_at"], daily_signups["signups"], color=BLUE, lw=1.5)
ax.set_title("Daily Signups — FamApp 2024", fontsize=14, fontweight="bold")
ax.set_xlabel("Date")
ax.set_ylabel("New Users")
# 7-day rolling average
rolling = daily_signups["signups"].rolling(7).mean()
ax.plot(daily_signups["signup_at"], rolling, color=RED, lw=2, linestyle="--", label="7-day avg")
ax.legend()
save("01_daily_signups.png")

# --- 2.2  Age distribution --------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4))
age_counts = users["age"].value_counts().sort_index()
bars = ax.bar(age_counts.index.astype(str), age_counts.values,
              color=BLUE, edgecolor="white", linewidth=0.5)
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
            f"{bar.get_height():,}", ha="center", va="bottom", fontsize=9)
ax.set_title("User Age Distribution", fontsize=14, fontweight="bold")
ax.set_xlabel("Age")
ax.set_ylabel("Users")
save("02_age_distribution.png")

# --- 2.3  Marketing source breakdown ----------------------------------------
fig, ax = plt.subplots(figsize=(8, 4))
src = users["marketing_source"].value_counts()
colors = [BLUE, ORANGE, GREEN, RED, "#9467bd", "#8c564b"]
wedges, texts, autotexts = ax.pie(
    src.values, labels=src.index, autopct="%1.1f%%",
    colors=colors[:len(src)], startangle=140, pctdistance=0.80
)
for t in autotexts:
    t.set_fontsize(9)
ax.set_title("Users by Marketing Source", fontsize=14, fontweight="bold")
save("03_marketing_source.png")

# --- 2.4  Transaction amount distribution (log scale) -----------------------
succ_amounts = tx[tx.status == "success"]["amount"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(succ_amounts, bins=50, color=BLUE, edgecolor="white", linewidth=0.5)
axes[0].set_title("Txn Amount Distribution (linear)", fontweight="bold")
axes[0].set_xlabel("Amount (INR)")
axes[0].set_ylabel("Transactions")
axes[1].hist(np.log1p(succ_amounts), bins=50, color=GREEN, edgecolor="white", linewidth=0.5)
axes[1].set_title("Txn Amount Distribution (log scale)", fontweight="bold")
axes[1].set_xlabel("log(Amount + 1)")
axes[1].set_ylabel("Transactions")
plt.tight_layout()
save("04_amount_distribution.png")

# --- 2.5  Txn count per user histogram --------------------------------------
txn_per_user = tx[tx.status == "success"].groupby("user_id").size()
fig, ax = plt.subplots(figsize=(9, 4))
max_txns = min(txn_per_user.max(), 15)
bins = range(0, max_txns + 2)
ax.hist(txn_per_user, bins=bins, color=ORANGE, edgecolor="white", linewidth=0.5, align="left")
ax.set_title("Successful Transactions per User", fontsize=14, fontweight="bold")
ax.set_xlabel("Number of Transactions")
ax.set_ylabel("Users")
ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
zero_txn = len(users) - len(txn_per_user)
ax.text(0.72, 0.88, f"Users with 0 txns: {zero_txn:,}", transform=ax.transAxes,
        bbox=dict(boxstyle="round", facecolor="lightyellow", edgecolor="grey"))
save("05_txns_per_user.png")

# --- 2.6  Weekly Active Users (WAU) -----------------------------------------
tx["week"] = tx["txn_time"].dt.to_period("W").apply(lambda r: r.start_time)
wau = tx[tx.status == "success"].groupby("week")["user_id"].nunique().reset_index(name="wau")
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(wau["week"], wau["wau"], color=BLUE, marker="o", markersize=4, lw=2)
ax.fill_between(wau["week"], wau["wau"], alpha=0.25, color=BLUE)
ax.set_title("Weekly Active Users (WAU)", fontsize=14, fontweight="bold")
ax.set_xlabel("Week")
ax.set_ylabel("Distinct Users")
ax.tick_params(axis="x", rotation=45)
save("06_wau.png")

# --- 2.7  Failure rate by payment method ------------------------------------
fail_rate = (tx.groupby("payment_method")
               .apply(lambda g: (g["status"] == "fail").mean() * 100)
               .reset_index(name="fail_rate_pct")
               .sort_values("fail_rate_pct", ascending=True))
fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.barh(fail_rate["payment_method"], fail_rate["fail_rate_pct"],
               color=RED, edgecolor="white")
for bar in bars:
    ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
            f"{bar.get_width():.1f}%", va="center", fontsize=10)
ax.set_title("Transaction Failure Rate by Payment Method", fontsize=13, fontweight="bold")
ax.set_xlabel("Failure Rate (%)")
ax.set_xlim(0, fail_rate["fail_rate_pct"].max() * 1.3)
save("07_failure_by_method.png")


# =============================================================================
# SECTION 3 — ACTIVATION FUNNEL
# =============================================================================
print("\n=== Section 3: Activation funnel ===")

# Build funnel from events table
event_funnel = ["signup_complete", "add_payment_method", "start_txn", "txn_success"]
funnel_counts = {e: events[events["event_name"] == e]["user_id"].nunique()
                 for e in event_funnel}

labels  = ["Signup\nComplete", "Add Payment\nMethod", "Start\nTransaction", "First\nSuccess"]
values  = [funnel_counts[e] for e in event_funnel]
conv_rates = [1.0] + [values[i] / values[i-1] for i in range(1, len(values))]

fig, ax = plt.subplots(figsize=(10, 5))
colors_funnel = [BLUE, ORANGE, GREEN, "#2ca02c"]
bars = ax.bar(labels, values, color=colors_funnel, edgecolor="white", width=0.55)
for i, (bar, v, cr) in enumerate(zip(bars, values, conv_rates)):
    ax.text(bar.get_x() + bar.get_width()/2, v + 30,
            f"{v:,}\n({cr*100:.1f}%)", ha="center", va="bottom", fontsize=9,
            color="dimgrey")
ax.set_title("User Activation Funnel", fontsize=15, fontweight="bold")
ax.set_ylabel("Distinct Users")
ax.set_ylim(0, max(values) * 1.18)
# Draw funnel connectors
for i in range(len(bars) - 1):
    x1 = bars[i].get_x() + bars[i].get_width()
    x2 = bars[i+1].get_x()
    y  = min(values[i], values[i+1]) / 2
    ax.annotate("", xy=(x2, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle="->", color="grey", lw=1.2))
save("08_activation_funnel.png")

# Activation by source
print("\n  Activation rate by marketing source:")
first_txn_users = set(tx[tx.status == "success"]["user_id"])
act_by_source = (users.groupby("marketing_source")
                      .apply(lambda g: pd.Series({
                          "signups":    len(g),
                          "activated":  g["user_id"].isin(first_txn_users).sum(),
                      }))
                      .assign(rate=lambda d: d["activated"] / d["signups"] * 100)
                      .sort_values("rate", ascending=False))
print(act_by_source.to_string())


# =============================================================================
# SECTION 4 — COHORT RETENTION HEATMAP
# =============================================================================
print("\n=== Section 4: Cohort retention heatmap ===")

# Assign each user a cohort week (start of week they signed up)
users["cohort_week"] = users["signup_at"].dt.to_period("W").apply(lambda r: r.start_time)

# Merge transactions with cohort info
tx_cohort = tx[tx.status == "success"].merge(
    users[["user_id", "cohort_week", "signup_at"]], on="user_id", how="left"
)
tx_cohort["day_n"] = (tx_cohort["txn_time"] - tx_cohort["signup_at"]).dt.days

# Keep only first 12 weeks (84 days)
tx_cohort = tx_cohort[(tx_cohort["day_n"] >= 0) & (tx_cohort["day_n"] <= 84)]

# Pivot: rows = cohort_week, cols = week_n bucket (0-12)
tx_cohort["week_n"] = tx_cohort["day_n"] // 7

# Cohort sizes
cohort_sizes = users.groupby("cohort_week")["user_id"].count()

# Retained users per (cohort, week_n)
retention_raw = (tx_cohort.groupby(["cohort_week", "week_n"])["user_id"]
                           .nunique()
                           .reset_index(name="retained"))

retention_raw = retention_raw.merge(cohort_sizes.rename("cohort_size"),
                                    on="cohort_week", how="left")
retention_raw["pct"] = retention_raw["retained"] / retention_raw["cohort_size"] * 100

# Build pivot table
pivot = (retention_raw.pivot(index="cohort_week", columns="week_n", values="pct")
                       .fillna(0))

# Keep cohorts with enough users and enough weeks
pivot = pivot[pivot.columns[:13]]   # week 0 – week 12
cohort_label = [d.strftime("%b %d") for d in pivot.index]

fig, ax = plt.subplots(figsize=(14, max(6, len(pivot) * 0.4)))
sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlOrRd",
            linewidths=0.5, linecolor="white",
            xticklabels=[f"W{c}" for c in pivot.columns],
            yticklabels=cohort_label,
            ax=ax, cbar_kws={"label": "Retention %"})
ax.set_title("Cohort Retention Heatmap (% of cohort active per week)",
             fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Weeks after signup")
ax.set_ylabel("Signup Cohort")
plt.tight_layout()
save("09_cohort_retention_heatmap.png")


# =============================================================================
# SECTION 5 — RFM SEGMENTATION
# =============================================================================
print("\n=== Section 5: RFM segmentation ===")

ANALYSIS_DATE = pd.Timestamp("2024-12-31")

rfm = (tx[tx.status == "success"]
         .groupby("user_id")
         .agg(
             last_txn  = ("txn_time", "max"),
             frequency = ("txn_id",   "count"),
             monetary  = ("amount",   "sum"),
         )
         .reset_index())

rfm["recency"] = (ANALYSIS_DATE - rfm["last_txn"]).dt.days

# Score 1–5 using quintiles
def safe_qcut(series, ascending=True):
    """Create quintile score 1-5, handling duplicate bin edges."""
    ranked = series.rank(method="first", ascending=ascending)
    n = len(ranked)
    score = pd.cut(ranked, bins=5, labels=[1,2,3,4,5]).astype(float).fillna(3).astype(int)
    return score

rfm["R_score"] = safe_qcut(rfm["recency"],  ascending=False)   # low recency = high score
rfm["F_score"] = safe_qcut(rfm["frequency"], ascending=True)
rfm["M_score"] = safe_qcut(rfm["monetary"],  ascending=True)

# Combine into RFM segment label
rfm["RFM_segment"] = rfm["R_score"].astype(str) + rfm["F_score"].astype(str) + rfm["M_score"].astype(str)

# Descriptive segment names based on R+F
def label_segment(row):
    r, f = row["R_score"], row["F_score"]
    if r >= 4 and f >= 4:
        return "Champions"
    elif r >= 3 and f >= 3:
        return "Loyal"
    elif r >= 4 and f <= 2:
        return "New Users"
    elif r <= 2 and f >= 3:
        return "At Risk"
    elif r <= 2 and f <= 2:
        return "Lost"
    else:
        return "Potential"

rfm["segment_name"] = rfm.apply(label_segment, axis=1)

seg_summary = (rfm.groupby("segment_name")
                   .agg(users=("user_id","count"),
                        avg_recency=("recency","mean"),
                        avg_frequency=("frequency","mean"),
                        avg_monetary=("monetary","mean"))
                   .round(1)
                   .sort_values("users", ascending=False))
print(seg_summary.to_string())

# RFM scatter plot (Recency vs Frequency, colored by segment)
fig, ax = plt.subplots(figsize=(10, 6))
palette = {"Champions": GREEN, "Loyal": BLUE, "New Users": ORANGE,
           "At Risk": RED, "Lost": "grey", "Potential": "#9467bd"}
for seg, grp in rfm.groupby("segment_name"):
    ax.scatter(grp["recency"], grp["frequency"], label=seg,
               color=palette.get(seg, "black"), alpha=0.5, s=20)
ax.set_title("RFM Segmentation — Recency vs Frequency", fontsize=13, fontweight="bold")
ax.set_xlabel("Recency (days since last txn) — lower is better")
ax.set_ylabel("Frequency (# successful txns)")
ax.legend(title="Segment", loc="upper right")
save("10_rfm_scatter.png")

# K-Means RFM clusters (3 clusters for simplicity)
rfm_scaled = rfm[["recency", "frequency", "monetary"]].copy()
for col in rfm_scaled.columns:
    rfm_scaled[col] = (rfm_scaled[col] - rfm_scaled[col].mean()) / rfm_scaled[col].std()
km = KMeans(n_clusters=4, random_state=42, n_init=10)
rfm["kmeans_cluster"] = km.fit_predict(rfm_scaled)

# Save RFM output
rfm.to_csv(os.path.join(OUTPUTS, "user_rfm_segments.csv"), index=False)
print(f"  saved: outputs/user_rfm_segments.csv")


# =============================================================================
# SECTION 6 — FEATURE ENGINEERING
# =============================================================================
print("\n=== Section 6: Feature engineering ===")

# Reference date: day before experiment start so no leakage
FEATURE_DATE = pd.Timestamp("2024-06-30")

tx_hist = tx[(tx.status == "success") & (tx.txn_time <= FEATURE_DATE)].copy()

# Per-user aggregates
feat = users[["user_id", "signup_at", "age", "device_os", "marketing_source"]].copy()

# Recency
last_txn = tx_hist.groupby("user_id")["txn_time"].max().rename("last_txn_time")
feat = feat.merge(last_txn, on="user_id", how="left")
feat["recency_days"] = (FEATURE_DATE - feat["last_txn_time"]).dt.days
feat["recency_days"] = feat["recency_days"].fillna(999)   # 999 = never transacted

# Frequency windows
for days, name in [(7, "freq_7d"), (30, "freq_30d"), (90, "freq_90d")]:
    window = tx_hist[tx_hist.txn_time >= FEATURE_DATE - pd.Timedelta(days=days)]
    cnt    = window.groupby("user_id").size().rename(name)
    feat   = feat.merge(cnt, on="user_id", how="left")
    feat[name] = feat[name].fillna(0).astype(int)

# Monetary (last 30 days)
window_30 = tx_hist[tx_hist.txn_time >= FEATURE_DATE - pd.Timedelta(days=30)]
agg_30    = window_30.groupby("user_id").agg(
    avg_amount_30d  = ("amount", "mean"),
    total_amount_30d= ("amount", "sum"),
).reset_index()
feat = feat.merge(agg_30, on="user_id", how="left")
feat["avg_amount_30d"]   = feat["avg_amount_30d"].fillna(0)
feat["total_amount_30d"] = feat["total_amount_30d"].fillna(0)

# Failure count (last 30d)
fail_30 = (tx[(tx.status == "fail") & (tx.txn_time >= FEATURE_DATE - pd.Timedelta(days=30))]
             .groupby("user_id").size().rename("fail_count_30d"))
feat = feat.merge(fail_30, on="user_id", how="left")
feat["fail_count_30d"] = feat["fail_count_30d"].fillna(0).astype(int)

# Weekend transaction ratio
tx_hist["is_weekend"] = tx_hist["txn_time"].dt.dayofweek >= 5
wkend = tx_hist.groupby("user_id")["is_weekend"].mean().rename("weekend_ratio")
feat  = feat.merge(wkend, on="user_id", how="left")
feat["weekend_ratio"] = feat["weekend_ratio"].fillna(0)

# Lifetime (days since signup as of FEATURE_DATE)
feat["lifetime_days"] = (FEATURE_DATE - feat["signup_at"]).dt.days

# Encode categoricals
le_os  = LabelEncoder()
le_src = LabelEncoder()
feat["device_enc"]  = le_os.fit_transform(feat["device_os"].fillna("android"))
feat["source_enc"]  = le_src.fit_transform(feat["marketing_source"].fillna("organic"))

feat.to_csv(os.path.join(OUTPUTS, "user_features.csv"), index=False)
print(f"  Features shape: {feat.shape}")
print(f"  saved: outputs/user_features.csv")


# =============================================================================
# SECTION 7 — UPLIFT MODEL (T-LEARNER)
# =============================================================================
print("\n=== Section 7: Uplift model (T-Learner) ===")

# Join features with experiment assignments
exp_feat = exp.merge(feat, on="user_id", how="inner")

# Build outcome: did user have ≥1 successful txn in 7 days after assignment?
tx_after = tx[tx.status == "success"][["user_id", "txn_time"]].copy()
exp_feat = exp_feat.merge(tx_after, on="user_id", how="left")
exp_feat["converted"] = (
    (exp_feat["txn_time"] >= exp_feat["assigned_at"]) &
    (exp_feat["txn_time"] <= exp_feat["assigned_at"] + pd.Timedelta(days=7))
).astype(int)
exp_feat = exp_feat.drop_duplicates(subset=["user_id"])  # one row per user

# Recalculate: at least one qualifying conversion
def check_conversion(row):
    uid  = row["user_id"]
    t0   = row["assigned_at"]
    t1   = t0 + pd.Timedelta(days=7)
    mask = (tx_after["user_id"] == uid) & (tx_after["txn_time"].between(t0, t1))
    return int(mask.any())

exp_feat["converted"] = exp_feat.apply(check_conversion, axis=1)

FEATURE_COLS = [
    "age", "recency_days", "freq_7d", "freq_30d", "freq_90d",
    "avg_amount_30d", "total_amount_30d", "fail_count_30d",
    "weekend_ratio", "lifetime_days", "device_enc", "source_enc",
]

# Treatment = 1 if personalized or generic (received a nudge), 0 = control
exp_feat["treatment"] = (exp_feat["arm"] != "control").astype(int)

X = exp_feat[FEATURE_COLS].fillna(0)
y = exp_feat["converted"]
T = exp_feat["treatment"]

# T-Learner: train separate model on treated and control
mask_t = T == 1
mask_c = T == 0

rf_params = dict(n_estimators=150, max_depth=6, random_state=42, n_jobs=-1)
model_t = RandomForestClassifier(**rf_params).fit(X[mask_t], y[mask_t])
model_c = RandomForestClassifier(**rf_params).fit(X[mask_c], y[mask_c])

# ITE = P(convert | treatment) - P(convert | control)
p_t = model_t.predict_proba(X)[:, 1]
p_c = model_c.predict_proba(X)[:, 1]
exp_feat["ite"] = p_t - p_c

print(f"  ITE mean : {exp_feat['ite'].mean():.4f}")
print(f"  ITE std  : {exp_feat['ite'].std():.4f}")
print(f"  Top 10%  : {exp_feat['ite'].quantile(0.90):.4f}")

# CV scores (treated subset only – outcome model quality)
cv_scores = cross_val_score(
    RandomForestClassifier(**rf_params),
    X[mask_t], y[mask_t], cv=3, scoring="roc_auc"
)
print(f"  Treated model CV AUC: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

# Feature importance plot
fi = pd.Series(model_t.feature_importances_, index=FEATURE_COLS).sort_values()
fig, ax = plt.subplots(figsize=(8, 5))
fi.plot(kind="barh", ax=ax, color=BLUE, edgecolor="white")
ax.set_title("T-Learner Feature Importance (Treated Model)", fontsize=13, fontweight="bold")
ax.set_xlabel("Importance")
save("11_feature_importance.png")

# ITE distribution
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(exp_feat["ite"], bins=40, color=ORANGE, edgecolor="white", linewidth=0.5)
ax.axvline(0, color=RED, lw=2, linestyle="--", label="ITE = 0")
ax.set_title("Distribution of Individual Treatment Effect (ITE)", fontsize=13, fontweight="bold")
ax.set_xlabel("ITE (uplift score)")
ax.set_ylabel("Users")
ax.legend()
save("12_ite_distribution.png")

# Save top uplift users
top_uplift = (exp_feat.sort_values("ite", ascending=False)
                       .head(200)[["user_id", "arm", "ite", "converted",
                                   "freq_30d", "recency_days", "age"]])
top_uplift.to_csv(os.path.join(OUTPUTS, "top_uplift_users.csv"), index=False)
print(f"  saved: outputs/top_uplift_users.csv  ({len(top_uplift)} rows)")


# =============================================================================
# SECTION 8 — EXPERIMENT ANALYSIS (A/B TEST)
# =============================================================================
print("\n=== Section 8: Experiment analysis ===")

# Conversion rate per arm
arm_results = (exp_feat.groupby("arm")
                        .agg(users=("user_id", "count"),
                             conversions=("converted", "sum"))
                        .assign(conv_rate=lambda d: d["conversions"] / d["users"]))
print(arm_results)

# Chi-squared test: control vs personalized
ctrl        = exp_feat[exp_feat["arm"] == "control"]
personal    = exp_feat[exp_feat["arm"] == "personalized_nudge"]
generic     = exp_feat[exp_feat["arm"] == "generic_nudge"]

def run_test(group_a, group_b, label_a, label_b):
    """Two-proportion z-test (chi-squared)."""
    n_a, c_a = len(group_a), group_a["converted"].sum()
    n_b, c_b = len(group_b), group_b["converted"].sum()
    p_a = c_a / n_a
    p_b = c_b / n_b
    # chi2 contingency
    table = [[c_a, n_a - c_a], [c_b, n_b - c_b]]
    chi2, p_val, _, _ = stats.chi2_contingency(table, correction=False)
    lift = (p_b - p_a) / p_a * 100
    ci_low  = (p_b - p_a) - 1.96 * np.sqrt(p_a*(1-p_a)/n_a + p_b*(1-p_b)/n_b)
    ci_high = (p_b - p_a) + 1.96 * np.sqrt(p_a*(1-p_a)/n_a + p_b*(1-p_b)/n_b)
    print(f"\n  {label_a} vs {label_b}")
    print(f"    {label_a}: {c_a}/{n_a} = {p_a*100:.1f}%")
    print(f"    {label_b}: {c_b}/{n_b} = {p_b*100:.1f}%")
    print(f"    Lift: {lift:+.1f}%  |  95% CI: [{ci_low*100:.2f}%, {ci_high*100:.2f}%]")
    print(f"    Chi2={chi2:.3f}  p-value={p_val:.4f}  {'✓ significant' if p_val<0.05 else '✗ not significant'}")
    return p_a, p_b, p_val

r1 = run_test(ctrl, generic,  "Control", "Generic Nudge")
r2 = run_test(ctrl, personal, "Control", "Personalized Nudge")

# Experiment bar chart
arm_order = ["control", "generic_nudge", "personalized_nudge"]
arm_labels = ["Control", "Generic Nudge", "Personalized Nudge"]
rates = [arm_results.loc[a, "conv_rate"] * 100 if a in arm_results.index else 0
         for a in arm_order]
users_n = [arm_results.loc[a, "users"] if a in arm_results.index else 0
           for a in arm_order]

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(arm_labels, rates, color=[BLUE, ORANGE, GREEN], edgecolor="white", width=0.5)
for bar, n, r in zip(bars, users_n, rates):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{r:.1f}%\n(n={n:,})", ha="center", va="bottom", fontsize=9)
ax.set_title("7-Day Conversion Rate by Experiment Arm", fontsize=13, fontweight="bold")
ax.set_ylabel("Conversion Rate (%)")
ax.set_ylim(0, max(rates) * 1.35)
ax.yaxis.set_major_formatter(mtick.PercentFormatter())
# Add significance annotation
if len(rates) >= 3 and rates[0] > 0:
    y_max = max(rates) * 1.2
    ax.annotate("", xy=(2, y_max), xytext=(0, y_max),
                arrowprops=dict(arrowstyle="-", lw=1.5, color="black"))
    ax.text(1, y_max + 0.2, "p<0.05 ✓" if r2[2] < 0.05 else "n.s.", ha="center",
            fontsize=10, color="green" if r2[2] < 0.05 else "red")
save("13_experiment_results.png")

# Uplift by decile (Qini-style)
exp_feat_sorted = exp_feat.sort_values("ite", ascending=False).reset_index(drop=True)
exp_feat_sorted["decile"] = pd.qcut(exp_feat_sorted.index, q=10, labels=range(1, 11))
decile_stats = (exp_feat_sorted.groupby("decile")
                                .apply(lambda g: pd.Series({
                                    "users": len(g),
                                    "conv_treated": g[g.treatment==1]["converted"].mean() if (g.treatment==1).sum()>0 else 0,
                                    "conv_control": g[g.treatment==0]["converted"].mean() if (g.treatment==0).sum()>0 else 0,
                                }))
                                .reset_index())
decile_stats["lift"] = decile_stats["conv_treated"] - decile_stats["conv_control"]

fig, ax = plt.subplots(figsize=(10, 5))
colors_bar = [GREEN if x > 0 else RED for x in decile_stats["lift"]]
ax.bar(decile_stats["decile"].astype(str), decile_stats["lift"] * 100, color=colors_bar, edgecolor="white")
ax.axhline(0, color="black", lw=1)
ax.set_title("Incremental Lift by Uplift Decile (Top = Highest Predicted Uplift)",
             fontsize=12, fontweight="bold")
ax.set_xlabel("Decile (1 = Highest Uplift)")
ax.set_ylabel("Incremental Conversion Rate (pp)")
save("14_uplift_by_decile.png")

print("\n=== Analysis complete! ===")
print(f"Charts saved to: {CHARTS}")
print(f"Outputs saved to: {OUTPUTS}")
