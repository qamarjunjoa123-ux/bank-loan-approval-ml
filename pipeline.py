import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "approved"

# Rejected columns (document in README & MODEL_CARD):
# - customer_name, cnic, phone: PII (privacy risk, zero predictive value)
# - post_approval_disbursement_date: future leakage (only exists after loan is approved)
REJECTED_COLUMNS = ["customer_name", "cnic", "phone", "post_approval_disbursement_date"]

NUMERIC_FEATURES = ["income", "loan_amount", "credit_score", "loan_to_income"]
CATEGORICAL_FEATURES = ["employment_type", "city"]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features safely without using target information."""
    out = df.copy()
    income_safe = out["income"].replace(0, float("nan"))
    out["loan_to_income"] = out["loan_amount"] / income_safe
    return out


def build_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def build_model_pipeline(model) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", model),
        ]
    )
