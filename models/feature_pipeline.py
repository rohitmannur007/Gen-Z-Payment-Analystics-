"""
models/feature_pipeline.py
===========================
Reusable feature engineering pipeline.
Can be imported by any notebook or script.

Usage:
    from models.feature_pipeline import build_features
    features = build_features(users_df, transactions_df, as_of_date="2024-06-30")
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


def build_features(users: pd.DataFrame,
                   tx: pd.DataFrame,
                   as_of_date: str = "2024-06-30") -> pd.DataFrame:
    """
    Build one feature row per user using all transaction history up to as_of_date.

    Parameters
    ----------
    users    : users DataFrame (user_id, signup_at, age, device_os, marketing_source)
    tx       : transactions DataFrame (user_id, txn_time, amount, status)
    as_of_date : feature cutoff — do NOT use data after this date (prevents leakage)

    Returns
    -------
    feat : DataFrame with one row per user and 12 feature columns
    """
    cutoff = pd.Timestamp(as_of_date)
    tx_ok  = tx[(tx["status"] == "success") & (tx["txn_time"] <= cutoff)].copy()
    tx_fail= tx[(tx["status"] == "fail")    & (tx["txn_time"] <= cutoff)].copy()

    # Base
    feat = users[["user_id", "signup_at", "age", "device_os", "marketing_source"]].copy()

    # ── RECENCY ──────────────────────────────────────────────────────────────
    last = tx_ok.groupby("user_id")["txn_time"].max().rename("last_txn_time")
    feat = feat.merge(last, on="user_id", how="left")
    feat["recency_days"] = (cutoff - feat["last_txn_time"]).dt.days
    feat["recency_days"] = feat["recency_days"].fillna(999)  # never transacted

    # ── FREQUENCY WINDOWS ────────────────────────────────────────────────────
    for days, col in [(7, "freq_7d"), (30, "freq_30d"), (90, "freq_90d")]:
        window = tx_ok[tx_ok["txn_time"] >= cutoff - pd.Timedelta(days=days)]
        cnt    = window.groupby("user_id").size().rename(col)
        feat   = feat.merge(cnt, on="user_id", how="left")
        feat[col] = feat[col].fillna(0).astype(int)

    # ── MONETARY (last 30 days) ───────────────────────────────────────────────
    m30 = (tx_ok[tx_ok["txn_time"] >= cutoff - pd.Timedelta(30)]
               .groupby("user_id")
               .agg(avg_amount_30d=("amount","mean"),
                    total_amount_30d=("amount","sum"))
               .reset_index())
    feat = feat.merge(m30, on="user_id", how="left")
    feat["avg_amount_30d"]   = feat["avg_amount_30d"].fillna(0)
    feat["total_amount_30d"] = feat["total_amount_30d"].fillna(0)

    # ── FAILURE COUNT (last 30 days) ──────────────────────────────────────────
    f30 = (tx_fail[tx_fail["txn_time"] >= cutoff - pd.Timedelta(30)]
               .groupby("user_id").size().rename("fail_count_30d"))
    feat = feat.merge(f30, on="user_id", how="left")
    feat["fail_count_30d"] = feat["fail_count_30d"].fillna(0).astype(int)

    # ── WEEKEND RATIO ─────────────────────────────────────────────────────────
    tx_ok["is_weekend"] = tx_ok["txn_time"].dt.dayofweek >= 5
    wkend = tx_ok.groupby("user_id")["is_weekend"].mean().rename("weekend_ratio")
    feat  = feat.merge(wkend, on="user_id", how="left")
    feat["weekend_ratio"] = feat["weekend_ratio"].fillna(0)

    # ── LIFETIME DAYS ─────────────────────────────────────────────────────────
    feat["lifetime_days"] = (cutoff - feat["signup_at"]).dt.days.clip(lower=0)

    # ── CATEGORICAL ENCODINGS ─────────────────────────────────────────────────
    le_os  = LabelEncoder()
    le_src = LabelEncoder()
    feat["device_enc"]  = le_os.fit_transform(feat["device_os"].fillna("android"))
    feat["source_enc"]  = le_src.fit_transform(feat["marketing_source"].fillna("organic"))

    # Drop raw columns we encoded
    feat = feat.drop(columns=["last_txn_time"])

    return feat


FEATURE_COLS = [
    "age", "recency_days", "freq_7d", "freq_30d", "freq_90d",
    "avg_amount_30d", "total_amount_30d", "fail_count_30d",
    "weekend_ratio", "lifetime_days", "device_enc", "source_enc",
]
