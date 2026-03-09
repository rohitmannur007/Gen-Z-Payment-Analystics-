"""
generate_data.py
================
Generates synthetic CSV data for the FamApp Product Analytics project.

Produces five files in ../data/:
  users.csv                - one row per registered user
  transactions.csv         - payment events (success + fail)
  events.csv               - analytics SDK events (funnel steps)
  notifications.csv        - push / SMS notification audit log
  experiment_assignments.csv - A/B test arm allocations

All timestamps are ISO-8601. Amounts are in INR (Indian Rupees).
Run:  python3 data_generation/generate_data.py
"""

import csv
import json
import os
import random
from datetime import datetime, timedelta

# ─── CONFIG ───────────────────────────────────────────────────────────────────
SEED       = 42
N_USERS    = 5_000          # total registered users
START_DATE = datetime(2024, 1, 1)
END_DATE   = datetime(2024, 12, 31)
DATE_RANGE = (END_DATE - START_DATE).days

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUT_DIR, exist_ok=True)

random.seed(SEED)

# ─── HELPERS ──────────────────────────────────────────────────────────────────
def rand_dt(after=None, window_days=DATE_RANGE):
    """Return a random datetime within window_days of START_DATE (or after a given dt)."""
    base = after if after else START_DATE
    offset = timedelta(
        days=random.randint(0, window_days - 1),
        hours=random.randint(0, 23),
        minutes=random.randint(0, 59),
        seconds=random.randint(0, 59),
    )
    result = base + offset
    # keep within overall date range
    if result > END_DATE:
        result = END_DATE - timedelta(hours=random.randint(1, 48))
    return result

def fmt(dt):
    return dt.strftime("%Y-%m-%d %H:%M:%S")

CITIES           = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Chennai", "Pune", "Kolkata", "Other"]
CITY_WEIGHTS     = [0.22, 0.20, 0.18, 0.12, 0.10, 0.08, 0.05, 0.05]
SOURCES          = ["organic", "google", "referral", "facebook", "youtube", "influencer"]
SRC_WEIGHTS      = [0.35, 0.25, 0.15, 0.12, 0.08, 0.05]
DEVICES          = ["android", "ios"]
DEV_WEIGHTS      = [0.72, 0.28]
METHODS          = ["upi", "card", "wallet", "netbanking"]
METHOD_WEIGHTS   = [0.55, 0.22, 0.15, 0.08]
CATEGORIES       = ["food", "recharge", "shopping", "games", "transport", "education", "bill", "entertainment"]
CAT_WEIGHTS      = [0.25, 0.20, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04]
ERROR_CODES      = ["INSUFF_FUNDS", "BANK_DECLINE", "TIMEOUT", "WRONG_PIN", "LIMIT_EXCEEDED"]
NOTIF_TYPES      = ["habit_nudge", "cashback_offer", "feature_discovery", "re_engagement"]
CHANNELS         = ["push", "sms", "email"]
AGES             = list(range(12, 19))   # FamApp targets teens 12–18
EXP_ARMS         = ["control", "generic_nudge", "personalized_nudge"]
EXP_ARM_WEIGHTS  = [0.34, 0.33, 0.33]

# ─── 1. USERS ─────────────────────────────────────────────────────────────────
print("Generating users...")
users = []
user_ids = []

for i in range(1, N_USERS + 1):
    uid         = f"U{i:05d}"
    signup_dt   = rand_dt(window_days=DATE_RANGE)
    age         = random.choice(AGES)
    device      = random.choices(DEVICES, weights=DEV_WEIGHTS)[0]
    city        = random.choices(CITIES, weights=CITY_WEIGHTS)[0]
    source      = random.choices(SOURCES, weights=SRC_WEIGHTS)[0]
    # ~15 % of users were referred by another user
    referred_by = f"U{random.randint(1, i-1):05d}" if source == "referral" and i > 1 else ""

    users.append({
        "user_id":          uid,
        "signup_at":        fmt(signup_dt),
        "age":              age,
        "device_os":        device,
        "city":             city,
        "marketing_source": source,
        "referred_by":      referred_by,
        "_signup_dt":       signup_dt,   # internal – removed before writing
    })
    user_ids.append(uid)

user_map = {u["user_id"]: u for u in users}   # quick lookup

with open(os.path.join(OUT_DIR, "users.csv"), "w", newline="") as f:
    cols = ["user_id", "signup_at", "age", "device_os", "city", "marketing_source", "referred_by"]
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for u in users:
        w.writerow({k: u[k] for k in cols})

print(f"  users.csv → {len(users)} rows")

# ─── 2. TRANSACTIONS ──────────────────────────────────────────────────────────
print("Generating transactions...")
# Distribution of transaction count per user (realistic for teen payments app)
TXN_COUNTS   = [0, 1, 2, 3, 4, 5, 6, 7, 8]
TXN_WEIGHTS  = [0.30, 0.22, 0.16, 0.12, 0.08, 0.05, 0.04, 0.02, 0.01]

transactions = []
txn_id = 1

for u in users:
    uid       = u["user_id"]
    signup_dt = u["_signup_dt"]
    days_left = max(1, (END_DATE - signup_dt).days)
    n_txns    = random.choices(TXN_COUNTS, weights=TXN_WEIGHTS)[0]

    for _ in range(n_txns):
        txn_dt  = rand_dt(after=signup_dt, window_days=days_left)
        # amounts skewed toward small values (teens)
        amount  = round(max(10.0, abs(random.gauss(180, 100))), 2)
        status  = "success" if random.random() > 0.07 else "fail"
        method  = random.choices(METHODS, weights=METHOD_WEIGHTS)[0]
        cat     = random.choices(CATEGORIES, weights=CAT_WEIGHTS)[0]
        err     = random.choice(ERROR_CODES) if status == "fail" else ""

        transactions.append({
            "txn_id":           f"T{txn_id:07d}",
            "user_id":          uid,
            "txn_time":         fmt(txn_dt),
            "amount":           amount,
            "status":           status,
            "payment_method":   method,
            "merchant_category": cat,
            "error_code":       err,
        })
        txn_id += 1

with open(os.path.join(OUT_DIR, "transactions.csv"), "w", newline="") as f:
    cols = ["txn_id", "user_id", "txn_time", "amount", "status", "payment_method", "merchant_category", "error_code"]
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(transactions)

print(f"  transactions.csv → {len(transactions)} rows")

# ─── 3. EVENTS (analytics SDK) ────────────────────────────────────────────────
print("Generating events...")
# Each user has a funnel: signup_complete → (maybe) add_payment_method → (maybe) start_txn → txn_success/fail
EVENT_NAMES = [
    "signup_complete",
    "add_payment_method",
    "start_txn",
    "txn_success",
    "txn_fail",
    "notification_open",
]

events = []
ev_id  = 1

for u in users:
    uid       = u["user_id"]
    signup_dt = u["_signup_dt"]

    # Every user fires signup_complete
    events.append({
        "event_id":   f"E{ev_id:08d}",
        "user_id":    uid,
        "event_name": "signup_complete",
        "event_time": fmt(signup_dt),
        "properties": json.dumps({"signup_source": u["marketing_source"], "age": u["age"]}),
    })
    ev_id += 1

    # 65 % add a payment method within a day
    if random.random() < 0.65:
        add_dt = signup_dt + timedelta(hours=random.randint(0, 24))
        method = random.choices(METHODS, weights=METHOD_WEIGHTS)[0]
        events.append({
            "event_id":   f"E{ev_id:08d}",
            "user_id":    uid,
            "event_name": "add_payment_method",
            "event_time": fmt(add_dt),
            "properties": json.dumps({"method_type": method}),
        })
        ev_id += 1

        # of those, 55 % start a transaction
        if random.random() < 0.55:
            start_dt = add_dt + timedelta(minutes=random.randint(5, 120))
            cat      = random.choices(CATEGORIES, weights=CAT_WEIGHTS)[0]
            amt      = round(max(10.0, abs(random.gauss(180, 100))), 2)
            events.append({
                "event_id":   f"E{ev_id:08d}",
                "user_id":    uid,
                "event_name": "start_txn",
                "event_time": fmt(start_dt),
                "properties": json.dumps({"merchant_category": cat, "expected_amount": amt}),
            })
            ev_id += 1

            # 93 % succeed
            outcome    = "txn_success" if random.random() > 0.07 else "txn_fail"
            outcome_dt = start_dt + timedelta(seconds=random.randint(3, 15))
            props      = {"amount": amt, "payment_method": method, "gateway_latency_ms": random.randint(200, 2500)}
            if outcome == "txn_fail":
                props["error_code"] = random.choice(ERROR_CODES)
            events.append({
                "event_id":   f"E{ev_id:08d}",
                "user_id":    uid,
                "event_name": outcome,
                "event_time": fmt(outcome_dt),
                "properties": json.dumps(props),
            })
            ev_id += 1

with open(os.path.join(OUT_DIR, "events.csv"), "w", newline="") as f:
    cols = ["event_id", "user_id", "event_name", "event_time", "properties"]
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(events)

print(f"  events.csv → {len(events)} rows")

# ─── 4. NOTIFICATIONS ─────────────────────────────────────────────────────────
print("Generating notifications...")
notifs = []
notif_id = 1
VARIANTS = ["V_control", "V_generic", "V_personalized"]
ACTIONS  = ["delivered", "open", "click", "dismiss", "ignored"]
ACT_W    = [0.40, 0.20, 0.15, 0.10, 0.15]

for u in users:
    uid       = u["user_id"]
    signup_dt = u["_signup_dt"]
    # each user gets 1–4 notifications on random days after signup
    n = random.randint(1, 4)
    for _ in range(n):
        sent_dt = rand_dt(after=signup_dt, window_days=max(1, (END_DATE - signup_dt).days))
        notifs.append({
            "notif_id":   f"N{notif_id:07d}",
            "user_id":    uid,
            "notif_type": random.choice(NOTIF_TYPES),
            "sent_at":    fmt(sent_dt),
            "channel":    random.choice(CHANNELS),
            "variant_id": random.choice(VARIANTS),
            "action":     random.choices(ACTIONS, weights=ACT_W)[0],
        })
        notif_id += 1

with open(os.path.join(OUT_DIR, "notifications.csv"), "w", newline="") as f:
    cols = ["notif_id", "user_id", "notif_type", "sent_at", "channel", "variant_id", "action"]
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(notifs)

print(f"  notifications.csv → {len(notifs)} rows")

# ─── 5. EXPERIMENT ASSIGNMENTS ────────────────────────────────────────────────
print("Generating experiment assignments...")
# Only users who signed up after June 1 are enrolled (late-year experiment window)
EXP_START    = datetime(2024, 7, 1)
EXP_ID       = "EXP_NUDGE_2024_Q3"
assignments  = []

for u in users:
    signup_dt = u["_signup_dt"]
    if signup_dt >= EXP_START and random.random() < 0.70:   # 70 % enrolled
        assigned_dt = signup_dt + timedelta(days=random.randint(0, 3))
        arm         = random.choices(EXP_ARMS, weights=EXP_ARM_WEIGHTS)[0]
        assignments.append({
            "user_id":       u["user_id"],
            "experiment_id": EXP_ID,
            "assigned_at":   fmt(assigned_dt),
            "arm":           arm,
        })

with open(os.path.join(OUT_DIR, "experiment_assignments.csv"), "w", newline="") as f:
    cols = ["user_id", "experiment_id", "assigned_at", "arm"]
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(assignments)

print(f"  experiment_assignments.csv → {len(assignments)} rows")
print("\nAll data generated successfully!")
print(f"Output directory: {os.path.abspath(OUT_DIR)}")
