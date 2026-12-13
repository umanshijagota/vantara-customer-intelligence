"""One-time script to train and serialize the Vantara churn prediction model."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

FEATURE_COLUMNS = [
    "recency_days",
    "frequency",
    "monetary_value",
    "tenure_months",
    "support_tickets",
]

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"


def train_and_save_model(output_path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Train the baseline Random Forest churn model and save it to disk."""
    np.random.seed(42)
    n = 600
    recency = np.random.randint(1, 180, n)
    frequency = np.random.randint(1, 30, n)
    monetary = np.random.uniform(20, 500, n)
    tenure = np.random.randint(1, 60, n)
    tickets = np.random.randint(0, 8, n)

    risk_score = (
        (recency / 180) * 0.45
        + (tickets / 8) * 0.30
        - (frequency / 30) * 0.25
        - (tenure / 60) * 0.15
    )
    churned = (risk_score + np.random.normal(0, 0.08, n) > 0.22).astype(int)

    X = pd.DataFrame(
        {
            "recency_days": recency,
            "frequency": frequency,
            "monetary_value": monetary,
            "tenure_months": tenure,
            "support_tickets": tickets,
        },
        columns=FEATURE_COLUMNS,
    )

    model = RandomForestClassifier(n_estimators=120, random_state=42)
    model.fit(X, churned)

    joblib.dump(model, output_path)
    return output_path


if __name__ == "__main__":
    saved_path = train_and_save_model()
    print(f"Saved trained model to {saved_path}")
