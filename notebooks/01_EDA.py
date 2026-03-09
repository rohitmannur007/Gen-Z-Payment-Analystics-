# =============================================================================
# 01_EDA.py  —  Exploratory Data Analysis
# =============================================================================
# Run:  python3 notebooks/01_EDA.py
# This script is the notebook-equivalent for the EDA section.
# All charts are saved to outputs/charts/.
# =============================================================================

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns

BASE   = os.path.join(os.path.dirname(__file__), "..")
DATA   = os.path.join(BASE, "data")
CHARTS = os.path.join(BASE, "outputs", "charts")
os.makedirs(CHARTS, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
BLUE, ORANGE, GREEN, RED = "#4C72B0", "#DD8452", "#55A868", "#C44E52"

# ─── LOAD ─────────────────────────────────────────────────────────────────────
print("Loading data...")
users  = pd.read_csv(os.path.join(DATA, "users.csv"),        parse_dates=["signup_at"])
tx     = pd.read_csv(os.path.join(DATA, "transactions.csv"), parse_dates=["txn_time"])
events = pd.read_csv(os.path.join(DATA, "events.csv"),       parse_dates=["event_time"])
notifs = pd.read_csv(os.path.join(DATA, "notifications.csv"),parse_dates=["sent_at"])
exp    = pd.read_csv(os.path.join(DATA, "experiment_assignments.csv"), parse_dates=["assigned_at"])

# ─── SECTION 1: BASIC INFO ────────────────────────────────────────────────────
print("\n--- BASIC INFO ---")
for name, df in [("users", users), ("transactions", tx), ("events", events),
                 ("notifications", notifs), ("experiment", exp)]:
    print(f"\n{name.upper()} — shape: {df.shape}")
    print(df.dtypes.to_string())
    print(f"Null counts:\n{df.isnull().sum().to_string()}")

print("\n--- KEY KPIs ---")
print(f"Total users:              {len(users):,}")
print(f"Successful transactions:  {(tx.status=='success').sum():,}")
print(f"Failed transactions:      {(tx.status=='fail').sum():,}")
print(f"Overall failure rate:     {(tx.status=='fail').mean()*100:.2f}%")
print(f"Users with ≥1 success:    {tx[tx.status=='success']['user_id'].nunique():,}")
print(f"Average txn amount (INR): {tx[tx.status=='success']['amount'].mean():.2f}")
print(f"Median txn amount (INR):  {tx[tx.status=='success']['amount'].median():.2f}")

# ─── SECTION 2: DISTRIBUTION PLOTS ───────────────────────────────────────────
print("\n--- GENERATING CHARTS ---")

# 1) Daily signups
daily = users.set_index("signup_at").resample("D").size().reset_index(name="signups")
fig, ax = plt.subplots(figsize=(12, 4))
ax.fill_between(daily["signup_at"], daily["signups"], alpha=0.5, color=BLUE)
ax.plot(daily["signup_at"], daily["signups"].rolling(7).mean(),
        color=RED, lw=2, linestyle="--", label="7-day rolling avg")
ax.set_title("Daily Signups — 2024", fontsize=13, fontweight="bold")
ax.set_xlabel("Date"); ax.set_ylabel("New Users"); ax.legend()
plt.savefig(os.path.join(CHARTS, "01_daily_signups.png"), dpi=150, bbox_inches="tight")
plt.close()

# 2) Age distribution
fig, ax = plt.subplots(figsize=(8, 4))
age_c = users["age"].value_counts().sort_index()
ax.bar(age_c.index.astype(str), age_c.values, color=BLUE, edgecolor="white")
ax.set_title("Age Distribution", fontsize=13, fontweight="bold")
ax.set_xlabel("Age"); ax.set_ylabel("Users")
for i, v in enumerate(age_c.values):
    ax.text(i, v + 5, str(v), ha="center", fontsize=9)
plt.savefig(os.path.join(CHARTS, "02_age_distribution.png"), dpi=150, bbox_inches="tight")
plt.close()

# 3) Marketing source pie
fig, ax = plt.subplots(figsize=(8, 4))
src = users["marketing_source"].value_counts()
ax.pie(src.values, labels=src.index, autopct="%1.1f%%", startangle=140)
ax.set_title("Users by Marketing Source", fontsize=13, fontweight="bold")
plt.savefig(os.path.join(CHARTS, "03_marketing_source.png"), dpi=150, bbox_inches="tight")
plt.close()

# 4) Transaction amount histogram (linear + log)
succ_amt = tx[tx.status=="success"]["amount"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(succ_amt, bins=50, color=BLUE, edgecolor="white")
axes[0].set_title("Amount Distribution (Linear)", fontweight="bold")
axes[0].set_xlabel("Amount (INR)"); axes[0].set_ylabel("Count")
axes[1].hist(np.log1p(succ_amt), bins=50, color=GREEN, edgecolor="white")
axes[1].set_title("Amount Distribution (Log Scale)", fontweight="bold")
axes[1].set_xlabel("log(Amount + 1)"); axes[1].set_ylabel("Count")
plt.tight_layout()
plt.savefig(os.path.join(CHARTS, "04_amount_distribution.png"), dpi=150, bbox_inches="tight")
plt.close()

# 5) Txn count per user
txn_per_user = tx[tx.status=="success"].groupby("user_id").size()
fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(txn_per_user, bins=range(0, 15), color=ORANGE, edgecolor="white", align="left")
ax.set_title("Successful Transactions Per User", fontsize=13, fontweight="bold")
ax.set_xlabel("Number of Transactions"); ax.set_ylabel("Users")
zero_txn = len(users) - len(txn_per_user)
ax.text(0.72, 0.88, f"0-txn users: {zero_txn:,}", transform=ax.transAxes,
        bbox=dict(boxstyle="round", facecolor="lightyellow"))
plt.savefig(os.path.join(CHARTS, "05_txns_per_user.png"), dpi=150, bbox_inches="tight")
plt.close()

# 6) WAU
tx["week"] = tx["txn_time"].dt.to_period("W").apply(lambda r: r.start_time)
wau = tx[tx.status=="success"].groupby("week")["user_id"].nunique().reset_index(name="wau")
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(wau["week"], wau["wau"], color=BLUE, marker="o", markersize=4, lw=2)
ax.fill_between(wau["week"], wau["wau"], alpha=0.2, color=BLUE)
ax.set_title("Weekly Active Users (WAU)", fontsize=13, fontweight="bold")
ax.set_xlabel("Week"); ax.set_ylabel("Distinct Users")
ax.tick_params(axis="x", rotation=45)
plt.savefig(os.path.join(CHARTS, "06_wau.png"), dpi=150, bbox_inches="tight")
plt.close()

# 7) Failure rate by method
fail_rate = (tx.groupby("payment_method")
               .apply(lambda g: (g["status"]=="fail").mean()*100)
               .reset_index(name="pct").sort_values("pct"))
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(fail_rate["payment_method"], fail_rate["pct"], color=RED, edgecolor="white")
for _, row in fail_rate.iterrows():
    ax.text(row["pct"] + 0.1, row.name, f'{row["pct"]:.1f}%', va="center")
ax.set_title("Failure Rate by Payment Method", fontsize=13, fontweight="bold")
ax.set_xlabel("Failure Rate (%)")
plt.savefig(os.path.join(CHARTS, "07_failure_by_method.png"), dpi=150, bbox_inches="tight")
plt.close()

# 8) Device OS split
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
dev_c = users["device_os"].value_counts()
axes[0].pie(dev_c.values, labels=dev_c.index, autopct="%1.1f%%",
            colors=[BLUE, ORANGE])
axes[0].set_title("Users by Device OS")
city_c = users["city"].value_counts().head(6)
axes[1].barh(city_c.index, city_c.values, color=TEAL if False else BLUE, edgecolor="white")
axes[1].set_title("Top 6 Cities")
axes[1].set_xlabel("Users")
plt.tight_layout()
plt.savefig(os.path.join(CHARTS, "00_device_city.png"), dpi=150, bbox_inches="tight")
plt.close()

# ─── SECTION 3: NOTIFICATION ANALYSIS ────────────────────────────────────────
print("\n--- NOTIFICATION STATS ---")
open_rate = notifs[notifs["action"].isin(["open","click"])].shape[0] / len(notifs) * 100
print(f"Overall notification engagement rate: {open_rate:.1f}%")
print(notifs.groupby("variant_id")["action"].value_counts(normalize=True).unstack(fill_value=0).round(3).to_string())

print("\nEDA complete. Charts saved to outputs/charts/")
