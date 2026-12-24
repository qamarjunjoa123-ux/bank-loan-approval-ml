import json
import os
import re
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from pipeline import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    add_engineered_features,
    build_model_pipeline,
)

RANDOM_STATE = 42
CUTOFF = 0.50
ARTIFACT_PATH = "artifacts/best_pipeline.joblib"
METRICS_PATH = "artifacts/metrics.json"
DATA_PATH = "data/loans.csv"
MODEL_CARD_PATH = "MODEL_CARD.md"


def make_synthetic_data(n: int = 800) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    income = rng.normal(120000, 45000, n).clip(25000, 350000)
    loan_amount = rng.normal(350000, 180000, n).clip(50000, 1200000)
    credit_score = rng.normal(660, 80, n).clip(300, 850)
    employment_type = rng.choice(["salaried", "self_employed", "contract"], n, p=[0.6, 0.25, 0.15])
    city = rng.choice(["Karachi", "Lahore", "Islamabad"], n)

    lti = loan_amount / income
    score = (
        0.015 * (credit_score - 600)
        - 0.45 * (lti - 3.0)
        + np.where(employment_type == "salaried", 0.5, -0.2)
        + rng.normal(0, 0.6, n)
    )
    approved = (score > 0.2).astype(int)

    df = pd.DataFrame({
        "customer_name": [f"User_{i}" for i in range(n)],
        "cnic": [f"42101-{1000000+i}-1" for i in range(n)],
        "phone": [f"0300-{1000000+i}" for i in range(n)],
        "post_approval_disbursement_date": np.where(approved == 1, "2026-05-01", None),
        "income": income.round(0),
        "loan_amount": loan_amount.round(0),
        "credit_score": credit_score.round(0),
        "employment_type": employment_type,
        "city": city,
        TARGET: approved,
    })
    return df


def compute_metrics(pipe, X, y, cutoff: float = CUTOFF) -> dict:
    probs = pipe.predict_proba(X)[:, 1]
    preds = (probs >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, preds).ravel()
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision_score(y, preds, zero_division=0)),
        "recall": float(recall_score(y, preds, zero_division=0)),
        "f1": float(f1_score(y, preds, zero_division=0)),
        "preds": preds,
        "probs": probs,
    }


def print_metrics(name: str, m: dict, cutoff: float = CUTOFF) -> None:
    print(f"\n--- {name} (cutoff={cutoff}) ---")
    print(f"Confusion Matrix: TN={m['tn']}, FP={m['fp']}, FN={m['fn']}, TP={m['tp']}")
    print(f"Precision={m['precision']:.3f} | Recall={m['recall']:.3f} | F1={m['f1']:.3f}")


def update_model_card(report: dict, card_path: str = MODEL_CARD_PATH) -> None:
    rows = [
        "| Model | TN | FP | FN | TP | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in report["validation_models"].items():
        rows.append(
            f"| {name} | {m['tn']} | {m['fp']} | {m['fn']} | {m['tp']} | "
            f"{m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} |"
        )

    test = report["sealed_test"]
    summary_lines = [
        f"- **Winning model:** `{report['winner']}` (cutoff `{report['cutoff']:.2f}`)",
        f"- **Sealed test set:** TN={test['tn']}, FP={test['fp']}, FN={test['fn']}, TP={test['tp']} "
        f"| Precision={test['precision']:.3f} | Recall={test['recall']:.3f} | F1={test['f1']:.3f}",
        "",
        *rows,
    ]
    metrics_block = "<!-- METRICS:START -->\n" + "\n".join(summary_lines) + "\n<!-- METRICS:END -->"

    fp_text = (
        f"`income={report['sample_fp']['income']:.0f}`, `loan_amount={report['sample_fp']['loan_amount']:.0f}`, "
        f"`credit_score={report['sample_fp']['credit_score']:.0f}`, `loan_to_income={report['sample_fp']['loan_to_income']:.2f}`, "
        f"`employment_type={report['sample_fp']['employment_type']}`, `city={report['sample_fp']['city']}`, "
        f"`prob={report['sample_fp']['prob']:.3f}`"
        if report.get("sample_fp")
        else "None in validation split."
    )
    fn_text = (
        f"`income={report['sample_fn']['income']:.0f}`, `loan_amount={report['sample_fn']['loan_amount']:.0f}`, "
        f"`credit_score={report['sample_fn']['credit_score']:.0f}`, `loan_to_income={report['sample_fn']['loan_to_income']:.2f}`, "
        f"`employment_type={report['sample_fn']['employment_type']}`, `city={report['sample_fn']['city']}`, "
        f"`prob={report['sample_fn']['prob']:.3f}`"
        if report.get("sample_fn")
        else "None in validation split."
    )
    error_block = (
        "<!-- ERRORS:START -->\n"
        f"- **False Positive (FP):** {fp_text}\n"
        f"- **False Negative (FN):** {fn_text}\n"
        "<!-- ERRORS:END -->"
    )

    path = Path(card_path)
    text = path.read_text(encoding="utf-8")

    text, c1 = re.subn(r"<!-- METRICS:START -->.*?<!-- METRICS:END -->", metrics_block, text, flags=re.DOTALL)
    text, c2 = re.subn(r"<!-- ERRORS:START -->.*?<!-- ERRORS:END -->", error_block, text, flags=re.DOTALL)
    if c1 == 0 or c2 == 0:
        raise ValueError("Missing METRICS or ERRORS markers in MODEL_CARD.md.")

    path.write_text(text, encoding="utf-8")


def main():
    os.makedirs("artifacts", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
    else:
        df = make_synthetic_data()
        df.to_csv(DATA_PATH, index=False)

    df = add_engineered_features(df)

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols]
    y = df[TARGET]

    # Leakage-aware stratified split: Train (60%), Val (20%), Sealed Test (20%)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, stratify=y_train_val, random_state=RANDOM_STATE
    )

    candidates = {
        "DummyBaseline": DummyClassifier(strategy="most_frequent"),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=RANDOM_STATE),
    }

    best_name, best_f1, best_pipe, best_eval = None, -1.0, None, None
    val_reports = {}

    for name, model in candidates.items():
        pipe = build_model_pipeline(model)
        pipe.fit(X_train, y_train)
        m = compute_metrics(pipe, X_val, y_val, cutoff=CUTOFF)
        print_metrics(name, m, cutoff=CUTOFF)

        val_reports[name] = {k: v for k, v in m.items() if k not in {"preds", "probs"}}
        if name != "DummyBaseline" and m["f1"] > best_f1:
            best_name = name
            best_f1 = m["f1"]
            best_pipe = pipe
            best_eval = m

    print(f"\nWinner on validation set: {best_name} (F1={best_f1:.3f})")

    val_errors = X_val.copy()
    val_errors["actual"] = y_val.values
    val_errors["pred"] = best_eval["preds"]
    val_errors["prob"] = np.round(best_eval["probs"], 3)

    fps = val_errors[(val_errors["actual"] == 0) & (val_errors["pred"] == 1)]
    fns = val_errors[(val_errors["actual"] == 1) & (val_errors["pred"] == 0)]

    sample_fp = fps.iloc[0].to_dict() if not fps.empty else None
    sample_fn = fns.iloc[0].to_dict() if not fns.empty else None

    print("\n--- Error Analysis ---")
    if sample_fp:
        print("Example False Positive (FP):", sample_fp)
    if sample_fn:
        print("Example False Negative (FN):", sample_fn)

    joblib.dump(best_pipe, ARTIFACT_PATH)
    print(f"\nSaved winning pipeline to {ARTIFACT_PATH}")

    test_m = compute_metrics(best_pipe, X_test, y_test, cutoff=CUTOFF)
    print_metrics(f"{best_name} [SEALED TEST]", test_m, cutoff=CUTOFF)

    report = {
        "winner": best_name,
        "cutoff": CUTOFF,
        "validation_models": val_reports,
        "sealed_test": {k: v for k, v in test_m.items() if k not in {"preds", "probs"}},
        "sample_fp": sample_fp,
        "sample_fn": sample_fn,
    }
    Path(METRICS_PATH).write_text(json.dumps(report, indent=2), encoding="utf-8")
    update_model_card(report, MODEL_CARD_PATH)
    print(f"Updated {MODEL_CARD_PATH} and wrote {METRICS_PATH}")


if __name__ == "__main__":
    main()