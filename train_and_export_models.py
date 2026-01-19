"""
Academic SaaS growth models: train simple linear regressions and export
Streamlit-ready pickles (model_total.pkl, model_paid.pkl, model_mrr.pkl).
- Time-based split (last 12 months as test) respects temporal order.
- Next-month targets are created via company-level time shift.
- No custom wrappers to ensure clean serialization; apply any clipping after inference.
"""

import pandas as pd
import joblib
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

DATA_PATH = Path("saas_growth_realistic.csv")  # switch to saas_growth_dataset.csv if preferred
TEST_HORIZON_MONTHS = 12


def load_and_prepare(path: Path) -> pd.DataFrame:
    """Load data, sort by time, and create next-month targets per company."""
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values(["company_id", "date"]).reset_index(drop=True)

    # Next-month targets (per company)
    for col in ["users_total", "users_paid", "mrr_usd"]:
        df[f"{col}_next"] = df.groupby("company_id")[col].shift(-1)

    targets = ["users_total_next", "users_paid_next", "mrr_usd_next"]
    df = df.dropna(subset=targets)  # drop last month per company where targets are null
    return df


def time_split(df: pd.DataFrame, horizon_months: int):
    """Time-based split: last `horizon_months` are reserved for testing."""
    cutoff = df["date"].max() - pd.DateOffset(months=horizon_months)
    train_df = df[df["date"] < cutoff].copy()
    test_df = df[df["date"] >= cutoff].copy()
    return train_df, test_df


def train_and_export():
    df = load_and_prepare(DATA_PATH)
    train_df, test_df = time_split(df, TEST_HORIZON_MONTHS)

    # Feature schemas aligned with Streamlit inference pipeline
    feats_total = ["users_total", "churn_rate", "marketing_spend_usd"]
    # Paid users depend on prior paid base, total scale, and churn pressure.
    feats_paid = ["users_total", "users_paid", "churn_rate"]
    feats_mrr = ["users_paid", "arpu_usd"]

    model_total = LinearRegression()
    model_paid = LinearRegression()
    model_mrr = LinearRegression()

    # Train on time-respecting splits (simple, interpretable baselines)
    model_total.fit(train_df[feats_total], train_df["users_total_next"])
    model_paid.fit(train_df[feats_paid], train_df["users_paid_next"])
    model_mrr.fit(train_df[feats_mrr], train_df["mrr_usd_next"])

    # Lightweight evaluation for academic reporting
    mae_total = mean_absolute_error(test_df["users_total_next"], model_total.predict(test_df[feats_total]))
    mae_paid = mean_absolute_error(test_df["users_paid_next"], model_paid.predict(test_df[feats_paid]))
    mae_mrr = mean_absolute_error(test_df["mrr_usd_next"], model_mrr.predict(test_df[feats_mrr]))

    print("MAE (users_total_next):", round(mae_total, 2))
    print("MAE (users_paid_next):", round(mae_paid, 2))
    print("MAE (mrr_usd_next):", round(mae_mrr, 2))

    joblib.dump(model_total, "model_total.pkl")
    joblib.dump(model_paid, "model_paid.pkl")
    joblib.dump(model_mrr, "model_mrr.pkl")
    print("Saved: model_total.pkl, model_paid.pkl, model_mrr.pkl")


if __name__ == "__main__":
    train_and_export()
