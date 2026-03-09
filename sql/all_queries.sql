-- =============================================================================
-- FamApp Product Analytics — Master SQL Query File
-- =============================================================================
-- Engine:  PostgreSQL (syntax used below).
--          For SQLite replace ::date with DATE(), DATE_TRUNC with strftime.
-- Tables:  users | transactions | events | notifications | experiment_assignments
-- =============================================================================

-- ─── SECTION 1: BASIC COUNTS (sanity checks) ─────────────────────────────────

-- 1.1  Total registered users
SELECT COUNT(*) AS total_users FROM users;

-- 1.2  Total transactions and split by status
SELECT
    status,
    COUNT(*)            AS txn_count,
    ROUND(AVG(amount),2)AS avg_amount,
    SUM(amount)         AS total_volume
FROM transactions
GROUP BY status;

-- 1.3  Distinct active users (at least one successful txn)
SELECT COUNT(DISTINCT user_id) AS active_users
FROM transactions
WHERE status = 'success';


-- ─── SECTION 2: ACTIVATION FUNNEL ────────────────────────────────────────────
-- Goal: measure the conversion rate from signup → first successful transaction
-- within 7 days.  Each step is counted separately so we can see drop-off.

WITH signups AS (
    -- Step 0 – all registered users and their signup date
    SELECT
        user_id,
        DATE(signup_at) AS signup_date
    FROM users
),
first_txn AS (
    -- Step 1 – earliest successful transaction per user
    SELECT
        user_id,
        DATE(MIN(txn_time)) AS first_txn_date
    FROM transactions
    WHERE status = 'success'
    GROUP BY user_id
),
funnel AS (
    SELECT
        s.user_id,
        s.signup_date,
        f.first_txn_date,
        -- flag: activated within 7 days of signup
        CASE
            WHEN f.first_txn_date <= s.signup_date + INTERVAL '7 days' THEN 1
            ELSE 0
        END AS activated_7d,
        -- flag: activated within 30 days
        CASE
            WHEN f.first_txn_date <= s.signup_date + INTERVAL '30 days' THEN 1
            ELSE 0
        END AS activated_30d
    FROM signups s
    LEFT JOIN first_txn f ON s.user_id = f.user_id
)
SELECT
    COUNT(*)                             AS total_signups,
    COUNT(first_txn_date)                AS ever_transacted,
    SUM(activated_7d)                    AS activated_7d,
    SUM(activated_30d)                   AS activated_30d,
    ROUND(100.0 * SUM(activated_7d)  / NULLIF(COUNT(*), 0), 2) AS pct_7d,
    ROUND(100.0 * SUM(activated_30d) / NULLIF(COUNT(*), 0), 2) AS pct_30d
FROM funnel;

-- Activation by marketing source (to find best-quality channel)
WITH first_txn AS (
    SELECT user_id, MIN(txn_time) AS first_txn_time
    FROM transactions WHERE status = 'success'
    GROUP BY user_id
)
SELECT
    u.marketing_source,
    COUNT(DISTINCT u.user_id)              AS signups,
    COUNT(DISTINCT f.user_id)              AS converted,
    ROUND(100.0 * COUNT(DISTINCT f.user_id) /
          NULLIF(COUNT(DISTINCT u.user_id), 0), 2) AS conv_rate_pct
FROM users u
LEFT JOIN first_txn f
       ON u.user_id = f.user_id
      AND f.first_txn_time <= u.signup_at + INTERVAL '7 days'
GROUP BY u.marketing_source
ORDER BY conv_rate_pct DESC;


-- ─── SECTION 3: WEEKLY ACTIVE USERS (WAU) & STICKINESS ───────────────────────
-- WAU = distinct users who made at least one successful txn in a calendar week.
-- Stickiness = DAU / MAU  (not computed here but MAU is shown for context).

-- 3.1  WAU over time
SELECT
    DATE_TRUNC('week', txn_time)::date  AS week_start,
    COUNT(DISTINCT user_id)             AS wau
FROM transactions
WHERE status = 'success'
GROUP BY 1
ORDER BY 1;

-- 3.2  Monthly Active Users (MAU)
SELECT
    DATE_TRUNC('month', txn_time)::date AS month,
    COUNT(DISTINCT user_id)             AS mau
FROM transactions
WHERE status = 'success'
GROUP BY 1
ORDER BY 1;

-- 3.3  DAU (daily, useful for stickiness = DAU / MAU)
SELECT
    DATE(txn_time)          AS day,
    COUNT(DISTINCT user_id) AS dau
FROM transactions
WHERE status = 'success'
GROUP BY 1
ORDER BY 1;


-- ─── SECTION 4: COHORT RETENTION ─────────────────────────────────────────────
-- Cohort = the calendar week a user signed up.
-- Retention on day N = % of cohort who made a successful txn on day N after signup.

WITH cohort AS (
    SELECT
        user_id,
        DATE_TRUNC('week', signup_at)::date AS cohort_week
    FROM users
),
activity AS (
    SELECT
        user_id,
        DATE(txn_time) AS activity_date
    FROM transactions
    WHERE status = 'success'
),
joined AS (
    SELECT
        c.cohort_week,
        c.user_id,
        a.activity_date,
        (a.activity_date - c.cohort_week)::int AS day_n
    FROM cohort c
    LEFT JOIN activity a ON c.user_id = a.user_id
),
cohort_size AS (
    SELECT cohort_week, COUNT(DISTINCT user_id) AS cohort_users
    FROM cohort
    GROUP BY cohort_week
)
SELECT
    j.cohort_week,
    cs.cohort_users,
    j.day_n,
    COUNT(DISTINCT j.user_id)                                    AS retained_users,
    ROUND(100.0 * COUNT(DISTINCT j.user_id) /
          NULLIF(cs.cohort_users, 0), 2)                         AS retention_pct
FROM joined j
JOIN cohort_size cs ON j.cohort_week = cs.cohort_week
WHERE j.day_n BETWEEN 0 AND 90
GROUP BY j.cohort_week, cs.cohort_users, j.day_n
ORDER BY j.cohort_week, j.day_n;


-- ─── SECTION 5: RFM (Recency, Frequency, Monetary) ───────────────────────────
-- Computed as of the last date in the data (2024-12-31).

WITH rfm_raw AS (
    SELECT
        user_id,
        MAX(txn_time)               AS last_txn_time,
        COUNT(*)                    AS frequency,
        ROUND(SUM(amount)::numeric, 2) AS monetary
    FROM transactions
    WHERE status = 'success'
    GROUP BY user_id
)
SELECT
    user_id,
    -- Recency: days since last purchase (lower = better)
    ('2024-12-31'::date - DATE(last_txn_time))::int  AS recency_days,
    frequency,
    monetary,
    -- Recency score 1–5 (5 = most recent)
    NTILE(5) OVER (ORDER BY last_txn_time ASC)        AS r_score,
    -- Frequency score 1–5 (5 = most frequent)
    NTILE(5) OVER (ORDER BY frequency)                AS f_score,
    -- Monetary score 1–5 (5 = highest spender)
    NTILE(5) OVER (ORDER BY monetary)                 AS m_score
FROM rfm_raw;


-- ─── SECTION 6: PAYMENT FAILURE ANALYSIS ─────────────────────────────────────
-- Understand where failures happen so engineering can prioritise fixes.

-- 6.1  Failure rate by payment method
SELECT
    payment_method,
    COUNT(*) FILTER (WHERE status = 'success') AS successes,
    COUNT(*) FILTER (WHERE status = 'fail')    AS failures,
    ROUND(100.0 * COUNT(*) FILTER (WHERE status = 'fail') /
          NULLIF(COUNT(*), 0), 2)               AS failure_rate_pct
FROM transactions
GROUP BY payment_method
ORDER BY failure_rate_pct DESC;

-- 6.2  Top error codes
SELECT
    error_code,
    COUNT(*) AS occurrences
FROM transactions
WHERE status = 'fail'
  AND error_code IS NOT NULL AND error_code != ''
GROUP BY error_code
ORDER BY occurrences DESC;

-- 6.3  Failures over time (weekly) — useful for spike detection
SELECT
    DATE_TRUNC('week', txn_time)::date AS week_start,
    COUNT(*) FILTER (WHERE status = 'fail')    AS failures,
    COUNT(*)                                   AS total,
    ROUND(100.0 * COUNT(*) FILTER (WHERE status = 'fail') /
          NULLIF(COUNT(*), 0), 2)              AS failure_rate_pct
FROM transactions
GROUP BY 1
ORDER BY 1;


-- ─── SECTION 7: NOTIFICATION EFFECTIVENESS ───────────────────────────────────

-- 7.1  Open / click rates by variant
SELECT
    variant_id,
    COUNT(*)                                          AS sent,
    COUNT(*) FILTER (WHERE action = 'open')           AS opens,
    COUNT(*) FILTER (WHERE action = 'click')          AS clicks,
    ROUND(100.0 * COUNT(*) FILTER (WHERE action = 'open')
          / NULLIF(COUNT(*),0), 2)                    AS open_rate_pct,
    ROUND(100.0 * COUNT(*) FILTER (WHERE action = 'click')
          / NULLIF(COUNT(*),0), 2)                    AS click_rate_pct
FROM notifications
GROUP BY variant_id
ORDER BY click_rate_pct DESC;

-- 7.2  Open rates by channel
SELECT
    channel,
    COUNT(*) AS sent,
    ROUND(100.0 * COUNT(*) FILTER (WHERE action IN ('open','click'))
          / NULLIF(COUNT(*),0), 2) AS engagement_rate_pct
FROM notifications
GROUP BY channel
ORDER BY engagement_rate_pct DESC;


-- ─── SECTION 8: EXPERIMENT RESULTS ───────────────────────────────────────────
-- Primary metric: % users with ≥1 successful txn within 7 days of assignment.

WITH assigned AS (
    SELECT
        ea.user_id,
        ea.arm,
        ea.assigned_at,
        ea.assigned_at + INTERVAL '7 days' AS window_end
    FROM experiment_assignments ea
    WHERE ea.experiment_id = 'EXP_NUDGE_2024_Q3'
),
outcomes AS (
    SELECT
        a.user_id,
        a.arm,
        MAX(CASE
                WHEN t.txn_time BETWEEN a.assigned_at AND a.window_end
                 AND t.status = 'success'
                THEN 1 ELSE 0
            END) AS converted
    FROM assigned a
    LEFT JOIN transactions t ON a.user_id = t.user_id
    GROUP BY a.user_id, a.arm
)
SELECT
    arm,
    COUNT(*)           AS users_in_arm,
    SUM(converted)     AS conversions,
    ROUND(100.0 * SUM(converted) / NULLIF(COUNT(*), 0), 2) AS conversion_rate_pct
FROM outcomes
GROUP BY arm
ORDER BY arm;


-- ─── SECTION 9: USER GROWTH & ACQUISITION ────────────────────────────────────

-- 9.1  Daily signups over time
SELECT
    DATE(signup_at)   AS signup_day,
    COUNT(*)          AS new_users
FROM users
GROUP BY 1
ORDER BY 1;

-- 9.2  Cumulative user growth
SELECT
    DATE(signup_at) AS day,
    COUNT(*)        AS new_users,
    SUM(COUNT(*)) OVER (ORDER BY DATE(signup_at)) AS cumulative_users
FROM users
GROUP BY DATE(signup_at)
ORDER BY 1;

-- 9.3  Signups by OS and source
SELECT
    device_os,
    marketing_source,
    COUNT(*) AS signups
FROM users
GROUP BY 1, 2
ORDER BY signups DESC;


-- ─── SECTION 10: REVENUE METRICS ─────────────────────────────────────────────

-- 10.1  Weekly GMV (Gross Merchandise Value = total successful payment volume)
SELECT
    DATE_TRUNC('week', txn_time)::date AS week,
    ROUND(SUM(amount)::numeric, 2)     AS gmv,
    COUNT(DISTINCT user_id)            AS paying_users,
    ROUND(AVG(amount)::numeric, 2)     AS avg_txn_value
FROM transactions
WHERE status = 'success'
GROUP BY 1
ORDER BY 1;

-- 10.2  GMV by merchant category
SELECT
    merchant_category,
    ROUND(SUM(amount)::numeric, 2)     AS total_gmv,
    COUNT(*)                           AS txn_count,
    ROUND(AVG(amount)::numeric, 2)     AS avg_amount
FROM transactions
WHERE status = 'success'
GROUP BY merchant_category
ORDER BY total_gmv DESC;
