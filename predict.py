import joblib
import pandas as pd
from pipeline import CATEGORICAL_FEATURES, NUMERIC_FEATURES, add_engineered_features

ARTIFACT_PATH = "artifacts/best_pipeline.joblib"
CUTOFF = 0.50


def load_pipeline(path: str = ARTIFACT_PATH):
    return joblib.load(path)


def validate_input(df: pd.DataFrame) -> None:
    """Reject invalid or out-of-range inputs before inference."""
    required = ["income", "loan_amount", "credit_score", "employment_type", "city"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if (df["income"] <= 0).any():
        raise ValueError("Income must be greater than 0.")
    if (df["loan_amount"] <= 0).any():
        raise ValueError("Loan amount must be greater than 0.")
    if ((df["credit_score"] < 300) | (df["credit_score"] > 850)).any():
        raise ValueError("Credit score must be between 300 and 850.")


def predict_dataframe(df: pd.DataFrame, pipe=None, cutoff: float = CUTOFF) -> pd.DataFrame:
    validate_input(df)
    if pipe is None:
        pipe = load_pipeline()

    enriched = add_engineered_features(df)
    X = enriched[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    probs = pipe.predict_proba(X)[:, 1]
    preds = (probs >= cutoff).astype(int)

    out = df.copy()
    out["approval_probability"] = probs.round(3)
    out["predicted_approved"] = preds
    return out
