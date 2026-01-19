import numpy as np
import pandas as pd
import uuid
from datetime import datetime

np.random.seed(42)

NUM_COMPANIES = 110
START_DATE = pd.Timestamp("2021-01-01")
END_DATE = pd.Timestamp("2025-12-01")

industries = ["B2B SaaS", "DevTools", "FinTech", "MarTech", "HealthTech"]
industry_weights = [0.35, 0.2, 0.2, 0.15, 0.1]

stages = ["startup", "growth", "scale"]
stage_weights = [0.55, 0.3, 0.15]

records = []

for _ in range(NUM_COMPANIES):
    company_id = f"cmp_{uuid.uuid4().hex[:8]}"
    industry = np.random.choice(industries, p=industry_weights)
    stage = np.random.choice(stages, p=stage_weights)

    company_start = START_DATE + pd.DateOffset(
        months=np.random.randint(0, 24)
    )

    dates = pd.date_range(company_start, END_DATE, freq="MS")

    users_total = np.random.randint(80, 1500)
    arpu_usd = np.random.lognormal(mean=3.2, sigma=0.25)

    for date in dates:
        base_growth = {
            "startup": np.random.uniform(0.04, 0.12),
            "growth": np.random.uniform(0.02, 0.06),
            "scale": np.random.uniform(0.005, 0.025),
        }[stage]

        churn_rate = np.clip(
            np.random.normal(0.045, 0.015), 0.015, 0.09
        )

        # occasional bad months
        if np.random.rand() < 0.08:
            base_growth *= np.random.uniform(0.3, 0.6)
            churn_rate *= np.random.uniform(1.2, 1.6)

        users_new = int(users_total * base_growth)
        users_churned = int(users_total * churn_rate)

        users_total = max(users_total + users_new - users_churned, 50)
        users_active = int(users_total * np.random.uniform(0.7, 0.9))

        paid_ratio = np.clip(
            np.random.normal(0.28, 0.08), 0.12, 0.55
        )
        users_paid = int(users_active * paid_ratio)
        users_free = users_active - users_paid

        marketing_spend_usd = np.random.lognormal(mean=8.5, sigma=0.6)
        cac_usd = marketing_spend_usd / max(users_new, 1)

        expansion_mrr_usd = users_paid * np.random.uniform(0.8, 4.5)
        contraction_mrr_usd = users_paid * np.random.uniform(0.3, 3.0)

        mrr_usd = (
            users_paid * arpu_usd
            + expansion_mrr_usd
            - contraction_mrr_usd
        )

        records.append([
            company_id,
            industry,
            stage,
            date,
            users_total,
            users_new,
            users_churned,
            users_active,
            users_free,
            users_paid,
            round(arpu_usd, 2),
            round(mrr_usd, 2),
            round(marketing_spend_usd, 2),
            round(cac_usd, 2),
            round(churn_rate, 4),
            round(expansion_mrr_usd, 2),
            round(contraction_mrr_usd, 2),
        ])

columns = [
    "company_id",
    "industry",
    "company_stage",
    "date",
    "users_total",
    "users_new",
    "users_churned",
    "users_active",
    "users_free",
    "users_paid",
    "arpu_usd",
    "mrr_usd",
    "marketing_spend_usd",
    "cac_usd",
    "churn_rate",
    "expansion_mrr_usd",
    "contraction_mrr_usd",
]

df = pd.DataFrame(records, columns=columns)
df.to_csv("saas_growth_realistic.csv", index=False)

print("✅ Realistic SaaS dataset generated")
print("Rows:", len(df))
