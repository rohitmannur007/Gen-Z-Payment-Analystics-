# Instrumentation Specification — FamApp Analytics
## Version 1.0 | Product Analytics Team

---

## Purpose
This document defines all analytics events that the engineering team must
implement in the FamApp mobile SDK. Every event listed here is required for the
dashboards, activation funnel, cohort retention, and uplift model to function.

---

## 1. Event Naming Convention

- All event names: `snake_case`, lowercase, descriptive verb + noun.
- All timestamps: ISO 8601 UTC string — `"2024-03-15T10:34:00Z"`.
- All amounts: float, INR (Indian Rupees), 2 decimal places max.
- All IDs: string, not integer.
- `user_id` must be present on every event (except `app_open` before login).

---

## 2. Required Events

### 2.1 `signup_complete`
Fired once when the user successfully creates an account.

| Property            | Type    | Required | Example              | Notes                          |
|---------------------|---------|----------|----------------------|--------------------------------|
| `user_id`           | string  | yes      | `"U00123"`           | Assigned at account creation   |
| `signup_source`     | string  | yes      | `"google"`           | organic/google/referral/etc.   |
| `age`               | integer | yes      | `16`                 | Age in years at time of signup |
| `device_os`         | string  | yes      | `"android"`          | android or ios                 |
| `city`              | string  | no       | `"Bengaluru"`        | Detected from IP or GPS        |
| `marketing_campaign`| string  | no       | `"campaign_apr_2024"`| UTM campaign name if applicable|

---

### 2.2 `add_payment_method`
Fired when a user successfully links a payment method for the first time.

| Property       | Type   | Required | Example    | Notes                        |
|----------------|--------|----------|------------|------------------------------|
| `user_id`      | string | yes      | `"U00123"` |                              |
| `method_type`  | string | yes      | `"upi"`    | upi/card/wallet/netbanking   |
| `is_first_method` | bool | yes     | `true`     | true if this is their first  |

---

### 2.3 `start_txn`
Fired when user taps the "Pay" button, before any payment processing begins.

| Property            | Type    | Required | Example       | Notes                   |
|---------------------|---------|----------|---------------|-------------------------|
| `user_id`           | string  | yes      | `"U00123"`    |                         |
| `merchant_category` | string  | yes      | `"food"`      | Category of merchant    |
| `expected_amount`   | float   | yes      | `149.00`      | Amount user is paying   |
| `payment_method`    | string  | yes      | `"upi"`       | Method selected by user |
| `session_id`        | string  | yes      | `"sess_abc"`  | To link with outcome    |

---

### 2.4 `txn_success`
Fired when payment gateway confirms a successful payment.

| Property              | Type    | Required | Example    | Notes                          |
|-----------------------|---------|----------|------------|--------------------------------|
| `user_id`             | string  | yes      | `"U00123"` |                                |
| `txn_id`              | string  | yes      | `"T001234"`| Internal transaction ID        |
| `amount`              | float   | yes      | `149.00`   | Actual debited amount (INR)    |
| `payment_method`      | string  | yes      | `"upi"`    |                                |
| `merchant_category`   | string  | yes      | `"food"`   |                                |
| `gateway_latency_ms`  | integer | yes      | `320`      | Time from submit to confirm    |
| `session_id`          | string  | yes      | `"sess_abc"`| Link back to start_txn        |

---

### 2.5 `txn_fail`
Fired when payment gateway returns a failure response.

| Property            | Type   | Required | Example              | Notes                       |
|---------------------|--------|----------|----------------------|-----------------------------|
| `user_id`           | string | yes      | `"U00123"`           |                             |
| `txn_id`            | string | yes      | `"T001235"`          |                             |
| `amount`            | float  | yes      | `149.00`             |                             |
| `payment_method`    | string | yes      | `"card"`             |                             |
| `error_code`        | string | yes      | `"INSUFF_FUNDS"`     | Standardised error code     |
| `error_message`     | string | no       | `"Insufficient funds"` | Human-readable for support|
| `session_id`        | string | yes      | `"sess_abc"`         |                             |

**Valid error codes:**
- `INSUFF_FUNDS` — User does not have enough balance
- `BANK_DECLINE` — Bank rejected the transaction
- `TIMEOUT` — Gateway timed out (>30 seconds)
- `WRONG_PIN` — Incorrect PIN entered
- `LIMIT_EXCEEDED` — Daily/monthly limit hit
- `INVALID_VPA` — UPI VPA address not found
- `UNKNOWN` — Unclassified failure

---

### 2.6 `notification_sent` (server-side)
Fired by the backend when a push/SMS notification is dispatched.

| Property     | Type   | Required | Example               |
|--------------|--------|----------|-----------------------|
| `user_id`    | string | yes      | `"U00123"`            |
| `notif_id`   | string | yes      | `"N0012345"`          |
| `notif_type` | string | yes      | `"habit_nudge"`       |
| `channel`    | string | yes      | `"push"`              |
| `variant_id` | string | yes      | `"V_personalized"`    |
| `sent_at`    | string | yes      | `"2024-07-04T09:00Z"` |

---

### 2.7 `notification_interaction`
Fired when the user interacts with a notification.

| Property     | Type   | Required | Example          | Notes                            |
|--------------|--------|----------|------------------|----------------------------------|
| `user_id`    | string | yes      | `"U00123"`       |                                  |
| `notif_id`   | string | yes      | `"N0012345"`     | Links back to notification_sent  |
| `action`     | string | yes      | `"click"`        | open/click/dismiss               |
| `action_time`| string | yes      | `"2024-07-04T09:05Z"` |                             |

---

## 3. Event Flow Diagram

```
User opens app
     │
     ▼
signup_complete ──────────────────────────────────────────┐
     │                                                     │
     ▼                                                     │
add_payment_method (65% of users)                         │
     │                                                     │
     ▼                                                     │
start_txn (55% of those)                                  │
     │                                                     │
     ├─── txn_success (93% of attempts)                   │
     │                                                     │
     └─── txn_fail (7% of attempts)                       │
                                                          │
[Server]: notification_sent ──────────────────────────────┘
     │
     └─── notification_interaction (open/click/dismiss)
```

---

## 4. Implementation Notes for Engineers

1. **Client-side events** (`signup_complete` through `txn_fail`): send via the
   analytics SDK on the mobile app. Batch and flush every 30 seconds or on app
   background.

2. **Server-side events** (`notification_sent`): send directly from the
   notification service backend. Do NOT send from the mobile client.

3. **Session ID**: generate a UUID at the start of each payment attempt.
   Pass the same `session_id` in `start_txn`, `txn_success`, and `txn_fail`.
   This lets us correlate attempt intent with outcome.

4. **Idempotency**: each event should carry a unique `event_id` (UUID).
   The event pipeline will deduplicate on `event_id`.

5. **Testing**: before shipping, run the SDK in debug mode and confirm
   every event appears in the staging analytics database within 60 seconds.

---

## 5. Validation Checklist (QA before go-live)

- [ ] `signup_complete` fires exactly once per new account
- [ ] `txn_success` + `txn_fail` counts match gateway logs within 0.1%
- [ ] `notification_interaction.notif_id` always has a matching `notification_sent` row
- [ ] No PII in event properties (no full names, emails, phone numbers)
- [ ] All timestamps are UTC (not local time)
- [ ] `amount` is always a positive number > 0
