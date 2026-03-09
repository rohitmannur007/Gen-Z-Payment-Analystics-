# =============================================================================
# 02_features_and_model.py  —  Feature Engineering + Uplift Model
# =============================================================================
# Run:  python3 notebooks/02_features_and_model.py
# Builds user features and runs T-Learner uplift model.
# Outputs: outputs/user_features.csv, outputs/top_uplift_users.csv
# =============================================================================

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings("ignore")

BASE    = os.path.join(os.path.dirname(__file__), "..")
DATA    = os.path.join(BASE, "data")
CHARTS  = os.path.join(BASE, "outputs", "charts")
OUTPUTS = os.path.join(BASE, "outputs")

sns.set_theme(style="whitegrid", font_scale=1.05)
BLUE, ORANGE, GREEN, RED = "#4C72B0", "#DD8452", "#55A868", "#C44E52"

def save(name):
    plt.savefig(os.path.join(CHARTS, name), dpi=150, bbox_inches="tight"); plt.close()

# ─── LOAD ─────────────────────────────────────────────────────────────────────
users = pd.read_csv(os.path.join(DATA, "users.csv"),        parse_dates=["signup_at"])
tx    = pd.read_csv(os.path.join(DATA, "transactions.csv"), parse_dates=["txn_time"])
exp   = pd.read_csv(os.path.join(DATA, "experiment_assignments.csv"), parse_dates=["assigned_at"])

# =============================================================================
# SECTION 1: FEATURE ENGINEERING
# Feature cutoff = June 30, 2024 (day before experiment start July 1)
# NEVER use data after this date — it would be data leakage.
# =============================================================================
print("=== Feature Engineering ===")
FEATURE_DATE = pd.Timestamp("2024-06-30")

# Only use historical transactions (before cutoff)
tx_hist = tx[(tx.status=="success") & (tx.txn_time <= FEATURE_DATE)].copy()

# Start with user demographics
feat = users[["user_id","signup_at","age","device_os","marketing_source"]].copy()

# --- FEATURE 1: RECENCY ---
# Days since last successful transaction. Lower = more active user.
last_txn = tx_hist.groupby("user_id")["txn_time"].max().rename("last_txn_time")
feat     = feat.merge(last_txn, on="user_id", how="left")
feat["recency_days"] = (FEATURE_DATE - feat["last_txn_time"]).dt.days
feat["recency_days"] = feat["recency_days"].fillna(999)  # 999 = never transacted

# --- FEATURES 2-4: FREQUENCY WINDOWS ---
# How many successful transactions did this user make in the last N days?
for days, col in [(7, "freq_7d"), (30, "freq_30d"), (90, "freq_90d")]:
    cutoff = FEATURE_DATE - pd.Timedelta(days=days)
    cnt    = tx_hist[tx_hist.txn_time >= cutoff].groupby("user_id").size().rename(col)
    feat   = feat.merge(cnt, on="user_id", how="left")
    feat[col] = feat[col].fillna(0).astype(int)

# --- FEATURES 5-6: MONETARY (last 30 days) ---
m30 = tx_hist[tx_hist.txn_time >= FEATURE_DATE - pd.Timedelta(30)].groupby("user_id").agg(
    avg_amount_30d   = ("amount", "mean"),
    total_amount_30d = ("amount", "sum"),
).reset_index()
feat = feat.merge(m30, on="user_id", how="left")
feat["avg_amount_30d"]   = feat["avg_amount_30d"].fillna(0)
feat["total_amount_30d"] = feat["total_amount_30d"].fillna(0)

# --- FEATURE 7: FAILURE COUNT ---
fail_30 = (tx[(tx.status=="fail") & (tx.txn_time >= FEATURE_DATE - pd.Timedelta(30))]
             .groupby("user_id").size().rename("fail_count_30d"))
feat = feat.merge(fail_30, on="user_id", how="left")
feat["fail_count_30d"] = feat["fail_count_30d"].fillna(0).astype(int)

# --- FEATURE 8: WEEKEND RATIO ---
tx_hist["is_weekend"] = tx_hist["txn_time"].dt.dayofweek >= 5
wkend = tx_hist.groupby("user_id")["is_weekend"].mean().rename("weekend_ratio")
feat  = feat.merge(wkend, on="user_id", how="left")
feat["weekend_ratio"] = feat["weekend_ratio"].fillna(0)

# --- FEATURE 9: LIFETIME DAYS ---
feat["lifetime_days"] = (FEATURE_DATE - feat["signup_at"]).dt.days

# --- FEATURES 10-11: ENCODED CATEGORICALS ---
le_os  = LabelEncoder()
le_src = LabelEncoder()
feat["device_enc"]  = le_os.fit_transform(feat["device_os"].fillna("android"))
feat["source_enc"]  = le_src.fit_transform(feat["marketing_source"].fillna("organic"))

feat.to_csv(os.path.join(OUTPUTS, "user_features.csv"), index=False)
print(f"  User features: {feat.shape[0]} rows × {feat.shape[1]} columns")
print(f"  Saved to outputs/user_features.csv")

# Feature correlation heatmap
FEATURE_COLS = ["age","recency_days","freq_7d","freq_30d","freq_90d",
                "avg_amount_30d","total_amount_30d","fail_count_30d",
                "weekend_ratio","lifetime_days","device_enc","source_enc"]
fig, ax = plt.subplots(figsize=(10, 8))
corr = feat[FEATURE_COLS].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, linewidths=0.5, ax=ax)
ax.set_title("Feature Correlation Matrix", fontsize=13, fontweight="bold")
save("15_feature_correlation.png")

# Feature distributions
fig, axes = plt.subplots(3, 4, figsize=(16, 10))
for i, col in enumerate(FEATURE_COLS):
    ax = axes[i//4][i%4]
    feat[col].hist(bins=30, ax=ax, color=BLUE, edgecolor="white")
    ax.set_title(col, fontsize=9)
    ax.set_xlabel("")
plt.suptitle("Feature Distributions", fontsize=13, fontweight="bold")
plt.tight_layout()
save("16_feature_distributions.png")

# =============================================================================
# SECTION 2: T-LEARNER UPLIFT MODEL
# =============================================================================
print("\n=== Uplift Model (T-Learner) ===")

# Join features with experiment assignments
exp_feat = exp.merge(feat, on="user_id", how="inner")
print(f"  Users in experiment with features: {len(exp_feat)}")

# Build outcome: ≥1 successful txn within 7 days of assignment
tx_succ = tx[tx.status=="success"][["user_id","txn_time"]].copy()

def check_conv(row):
    t0   = row["assigned_at"]
    t1   = t0 + pd.Timedelta(days=7)
    hits = tx_succ[(tx_succ.user_id == row["user_id"]) &
                   (tx_succ.txn_time >= t0) &
                   (tx_succ.txn_time <= t1)]
    return int(len(hits) > 0)

exp_feat = exp_feat.drop_duplicates("user_id").copy()
exp_feat["converted"] = exp_feat.apply(check_conv, axis=1)

# Treatment: 1 = received any nudge, 0 = control
exp_feat["treatment"] = (exp_feat["arm"] != "control").astype(int)

print(f"  Overall conversion rate: {exp_feat['converted'].mean()*100:.1f}%")
print(f"  Control rate:   {exp_feat[exp_feat.arm=='control']['converted'].mean()*100:.1f}%")
print(f"  Treated rate:   {exp_feat[exp_feat.arm!='control']['converted'].mean()*100:.1f}%")

X  = exp_feat[FEATURE_COLS].fillna(0)
y  = exp_feat["converted"]
T  = exp_feat["treatment"]

mask_t = T == 1
mask_c = T == 0

# T-Learner: separate models for treated and control
rf = dict(n_estimators=200, max_depth=6, min_samples_leaf=10, random_state=42, n_jobs=-1)

print("\n  Training treated model...")
model_t = RandomForestClassifier(**rf).fit(X[mask_t], y[mask_t])

print("  Training control model...")
model_c = RandomForestClassifier(**rf).fit(X[mask_c], y[mask_c])

# Individual treatment effects
p_treated = model_t.predict_proba(X)[:, 1]
p_control = model_c.predict_proba(X)[:, 1]
exp_feat["ite"] = p_treated - p_control

print(f"\n  ITE summary:")
print(exp_feat["ite"].describe().round(4).to_string())

# Cross-validation AUC
cv = cross_val_score(RandomForestClassifier(**rf), X[mask_t], y[mask_t],
                     cv=3, scoring="roc_auc")
print(f"\n  Treated model — 3-fold CV AUC: {cv.mean():.3f} ± {cv.std():.3f}")

# Feature importance
fi = pd.Series(model_t.feature_importances_, index=FEATURE_COLS).sort_values()
fig, ax = plt.subplots(figsize=(8, 5))
fi.plot(kind="barh", ax=ax, color=BLUE, edgecolor="white")
ax.set_title("Feature Importance — Treated Model", fontsize=12, fontweight="bold")
ax.set_xlabel("Importance Score")
save("11_feature_importance.png")

# ITE distribution
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(exp_feat["ite"], bins=40, color=ORANGE, edgecolor="white")
ax.axvline(0, color=RED, lw=2, ls="--", label="ITE = 0 (no effect)")
ax.axvline(exp_feat["ite"].mean(), color=GREEN, lw=2, ls="-",
           label=f"Mean ITE = {exp_feat['ite'].mean():.3f}")
ax.set_title("Distribution of Individual Treatment Effect (ITE)", fontsize=12, fontweight="bold")
ax.set_xlabel("ITE — Predicted Uplift")
ax.set_ylabel("Users")
ax.legend()
save("12_ite_distribution.png")

# Uplift by decile
exp_sorted = exp_feat.sort_values("ite", ascending=False).reset_index(drop=True)
exp_sorted["decile"] = pd.qcut(exp_sorted.index, q=10, labels=range(1, 11))

decile_stats = []
for d, grp in exp_sorted.groupby("decile"):
    t_grp = grp[grp.treatment == 1]
    c_grp = grp[grp.treatment == 0]
    r_t   = t_grp["converted"].mean() if len(t_grp) > 0 else 0
    r_c   = c_grp["converted"].mean() if len(c_grp) > 0 else 0
    decile_stats.append({"decile": d, "lift": r_t - r_c, "n": len(grp)})

decile_df = pd.DataFrame(decile_stats)
fig, ax   = plt.subplots(figsize=(10, 5))
colors    = [GREEN if x > 0 else RED for x in decile_df["lift"]]
ax.bar(decile_df["decile"].astype(str), decile_df["lift"]*100,
       color=colors, edgecolor="white")
ax.axhline(0, color="black", lw=1)
ax.set_title("Incremental Lift by Predicted Uplift Decile\n(Decile 1 = Highest Predicted Uplift)",
             fontsize=12, fontweight="bold")
ax.set_xlabel("Decile"); ax.set_ylabel("Incremental Conversion Rate (pp)")
save("14_uplift_by_decile.png")

# Save top uplift users
top = (exp_feat.sort_values("ite", ascending=False)
               .head(200)[["user_id","arm","ite","converted",
                            "freq_30d","recency_days","age","total_amount_30d"]]
               .reset_index(drop=True))
top.to_csv(os.path.join(OUTPUTS, "top_uplift_users.csv"), index=False)
print(f"\n  Top 200 uplift users saved to outputs/top_uplift_users.csv")
print(f"  Top 10 users by ITE:\n{top.head(10).to_string(index=False)}")
