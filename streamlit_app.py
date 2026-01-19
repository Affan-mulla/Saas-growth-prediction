import streamlit as st
import pandas as pd
import numpy as np
import datetime as dt
import joblib
from pathlib import Path

st.set_page_config(page_title="SaaS Growth Simulator", layout="wide")

# -----------------------------------------------------------------------------
# Load pre-trained models (A: total users, B: paid users, C: MRR)
# If model files are missing, fallback to simple linear baselines so the app runs.
# -----------------------------------------------------------------------------

def load_or_dummy(model_path, kind):
    if Path(model_path).exists():
        return joblib.load(model_path)
    # Minimal dummy model with predict method
    class Dummy:
        def predict(self, X):
            X = np.asarray(X)
            # Simple proportional growth baseline
            if kind == "total":
                return X[:, 0] * 1.01  # slight growth
            if kind == "paid":
                prev_paid = X[:, 1] if X.shape[1] > 1 else X[:, 0]
                return prev_paid * 1.02  # mild growth over previous paid
            if kind == "mrr":
                return X[:, 0] * X[:, 1]  # paid_users * arpu
            return np.zeros(len(X))
    return Dummy()

model_total = load_or_dummy("model_total.pkl", kind="total")
model_paid = load_or_dummy("model_paid.pkl", kind="paid")
model_mrr = load_or_dummy("model_mrr.pkl", kind="mrr")

# -----------------------------------------------------------------------------
# Inputs
# -----------------------------------------------------------------------------
st.title("SaaS Growth Simulator (Academic Prototype)")
st.markdown("""
- Models: A (total users) → B (paid users) → C (MRR)
- Multi-month roll-forward, no retraining.
- Assumptions are approximate; results are illustrative, not exact forecasts.
""")

col1, col2, col3 = st.columns(3)
with col1:
    current_users = st.number_input("Current total users", value=5000, min_value=0, step=100)
    churn_rate = st.number_input("Monthly churn rate (0-1)", value=0.04, min_value=0.0, max_value=1.0, step=0.01)
with col2:
    current_paid = st.number_input("Current paid users", value=1800, min_value=0, step=50)
    marketing_spend = st.number_input("Monthly marketing spend ($)", value=50000, min_value=0, step=5000)
with col3:
    current_mrr = st.number_input("Current MRR ($)", value=90000, min_value=0, step=5000)
    months = st.slider("Forecast horizon (months)", 6, 24, 12)

# Derived ARPU (held constant for deterministic MRR)
arpu = current_mrr / current_paid if current_paid > 0 else 0
st.write(f"Assumed ARPU (held constant): ${arpu:,.2f}")

# -----------------------------------------------------------------------------
# Forecast loop
# -----------------------------------------------------------------------------

def predict_next_total(curr_users, churn, spend):
    X = np.array([[curr_users, churn, spend]])
    return float(model_total.predict(X)[0])

def predict_next_paid(next_total, prev_paid, churn):
    X = np.array([[next_total, prev_paid, churn]])
    return float(model_paid.predict(X)[0])


def cap_growth(pred_raw, base_value, up_cap=0.2, down_cap=0.25):
    if base_value <= 0:
        return max(pred_raw, 0.0)
    change_pct = (pred_raw - base_value) / base_value
    change_pct = np.clip(change_pct, -down_cap, up_cap)
    return float(max(base_value * (1 + change_pct), 0.0))

# Initialize series
start_date = dt.date.today().replace(day=1)
records = []
users_t = current_users
paid_t = current_paid
mrr_t = current_mrr

for m in range(1, months + 1):
    forecast_date = start_date + pd.DateOffset(months=m)
    # Apply churn before growth
    base_total = max(users_t * (1 - churn_rate), 0.0)
    base_paid = max(paid_t * (1 - churn_rate), 0.0)

    # Total users projection with mild organic growth bound when marketing spend is zero
    raw_total = predict_next_total(users_t, churn_rate, marketing_spend)
    next_total = cap_growth(raw_total, base_total, up_cap=0.25, down_cap=0.3)
    if marketing_spend <= 0:
        next_total = min(next_total, base_total * 1.01)  # muted organic drift only

    # Paid users projection with capped month-over-month change and ceiling at total
    raw_paid = predict_next_paid(next_total, base_paid, churn_rate)
    next_paid = cap_growth(raw_paid, base_paid, up_cap=0.2, down_cap=0.25)
    next_paid = float(np.clip(next_paid, 0.0, next_total))

    # Deterministic MRR = paid users × ARPU
    next_mrr = float(max(next_paid * arpu, 0.0))

    records.append({
        "date": forecast_date,
        "users_total": next_total,
        "users_paid": next_paid,
        "mrr_usd": next_mrr,
    })

    users_t = next_total
    paid_t = next_paid

forecast_df = pd.DataFrame(records)

# -----------------------------------------------------------------------------
# Plots
# -----------------------------------------------------------------------------
st.subheader("Forecast Trajectories")

c1, c2, c3 = st.columns(3)
with c1:
    st.line_chart(forecast_df.set_index("date")["users_total"], height=260)
with c2:
    st.line_chart(forecast_df.set_index("date")["users_paid"], height=260)
with c3:
    st.line_chart(forecast_df.set_index("date")["mrr_usd"], height=260)

# -----------------------------------------------------------------------------
# Assumptions
# -----------------------------------------------------------------------------
st.markdown("""
**Assumptions (explicit):**
- Models are pre-trained; no retraining during simulation.
- Churn and marketing spend are held constant across the horizon unless changed by the user.
- ARPU is fixed at the current level; MRR is deterministically paid_users × ARPU.
- Growth is projection-based with mild organic drift when marketing spend is zero; high churn reduces the base before growth.
- Month-over-month changes are capped to avoid unrealistic spikes; paid users cannot exceed total users.
- Outputs are illustrative projections, not guarantees or point-accurate forecasts.
""")
