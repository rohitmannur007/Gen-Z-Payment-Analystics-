"""
models/uplift_model.py
======================
Standalone uplift model module.
Trains a T-Learner and returns per-user ITE scores.
Can be imported or run directly.

Usage:
    from models.uplift_model import TLearnerUplift
    model = TLearnerUplift()
    model.fit(X_treated, y_treated, X_control, y_control)
    ite_scores = model.predict(X_all)
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score


class TLearnerUplift:
    """
    T-Learner Uplift Model.

    Trains two separate models:
      - model_t: trained on treated users → predicts P(outcome | treated)
      - model_c: trained on control users → predicts P(outcome | control)

    Individual Treatment Effect (ITE) = model_t.predict(x) - model_c.predict(x)
    Positive ITE → user more likely to convert if treated.
    Negative ITE → do NOT target this user (backfire risk).
    """

    def __init__(self, n_estimators=200, max_depth=6, min_samples_leaf=10,
                 random_state=42):
        params = dict(
            n_estimators    = n_estimators,
            max_depth       = max_depth,
            min_samples_leaf= min_samples_leaf,
            random_state    = random_state,
            n_jobs          = -1,
        )
        self.model_t = RandomForestClassifier(**params)
        self.model_c = RandomForestClassifier(**params)
        self.is_fitted = False

    def fit(self, X_treated, y_treated, X_control, y_control):
        """
        Train both models.

        Parameters
        ----------
        X_treated : array-like, features for treated users
        y_treated : array-like, outcomes for treated users (0/1)
        X_control : array-like, features for control users
        y_control : array-like, outcomes for control users (0/1)
        """
        self.model_t.fit(X_treated, y_treated)
        self.model_c.fit(X_control, y_control)
        self.is_fitted = True

        print(f"Treated model trained on {len(X_treated):,} users "
              f"(conversion rate: {y_treated.mean()*100:.1f}%)")
        print(f"Control model trained on {len(X_control):,} users "
              f"(conversion rate: {y_control.mean()*100:.1f}%)")
        return self

    def predict(self, X):
        """
        Predict Individual Treatment Effect (ITE) for each user.

        Returns
        -------
        ite : np.ndarray of shape (n_users,)
            ITE score for each user. Higher = more responsive to treatment.
        """
        if not self.is_fitted:
            raise RuntimeError("Call .fit() before .predict()")

        p_treated = self.model_t.predict_proba(X)[:, 1]
        p_control = self.model_c.predict_proba(X)[:, 1]
        return p_treated - p_control

    def feature_importance(self, feature_names=None):
        """Return a DataFrame of feature importances from the treated model."""
        importances = self.model_t.feature_importances_
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(len(importances))]
        return (pd.Series(importances, index=feature_names)
                  .sort_values(ascending=False)
                  .rename("importance"))

    def cv_auc(self, X, y, cv=3):
        """Cross-validated AUC for the treated model (as a quality check)."""
        scores = cross_val_score(self.model_t, X, y, cv=cv, scoring="roc_auc")
        return scores.mean(), scores.std()


# ─── STANDALONE RUN ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    import pandas as pd

    BASE    = os.path.join(os.path.dirname(__file__), "..")
    DATA    = os.path.join(BASE, "data")
    OUTPUTS = os.path.join(BASE, "outputs")

    # Load pre-built features
    feat = pd.read_csv(os.path.join(OUTPUTS, "user_features.csv"), parse_dates=["signup_at","last_txn_time"])
    exp  = pd.read_csv(os.path.join(DATA, "experiment_assignments.csv"), parse_dates=["assigned_at"])
    tx   = pd.read_csv(os.path.join(DATA, "transactions.csv"), parse_dates=["txn_time"])

    FEATURE_COLS = ["age","recency_days","freq_7d","freq_30d","freq_90d",
                    "avg_amount_30d","total_amount_30d","fail_count_30d",
                    "weekend_ratio","lifetime_days","device_enc","source_enc"]

    # Build outcome
    tx_s = tx[tx.status=="success"][["user_id","txn_time"]]
    exp_u = exp.drop_duplicates("user_id").copy()

    def conv(row):
        t0, t1 = row.assigned_at, row.assigned_at + pd.Timedelta(7,"D")
        return int(any((tx_s.user_id==row.user_id)&(tx_s.txn_time.between(t0,t1))))

    exp_u["converted"] = exp_u.apply(conv, axis=1)
    exp_feat = exp_u.merge(feat, on="user_id", how="inner")
    exp_feat["treatment"] = (exp_feat["arm"] != "control").astype(int)

    X = exp_feat[FEATURE_COLS].fillna(0)
    y = exp_feat["converted"]
    T = exp_feat["treatment"]

    model = TLearnerUplift()
    model.fit(X[T==1], y[T==1], X[T==0], y[T==0])

    ite = model.predict(X)
    exp_feat["ite"] = ite

    auc_mean, auc_std = model.cv_auc(X[T==1], y[T==1])
    print(f"\nCV AUC (treated model): {auc_mean:.3f} ± {auc_std:.3f}")

    print("\nTop feature importances:")
    print(model.feature_importance(FEATURE_COLS).head(5).to_string())

    top = exp_feat.sort_values("ite", ascending=False).head(200)
    top[["user_id","arm","ite","converted","freq_30d","recency_days"]].to_csv(
        os.path.join(OUTPUTS, "top_uplift_users.csv"), index=False
    )
    print(f"\nTop 200 uplift users saved.")
