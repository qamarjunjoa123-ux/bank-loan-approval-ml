# Model Card: Loan Approval Predictor

## Intended Use
Assist loan officers in screening retail loan applications for initial review. Not intended for fully automated final credit decisions without human oversight.

## Dataset & Leakage Prevention
- **Target (`y`):** `approved` (1 = approved, 0 = rejected)
- **Safe features (`X`):** `income`, `loan_amount`, `credit_score`, `loan_to_income` (engineered), `employment_type`, `city`
- **Rejected columns:** `customer_name`, `cnic`, `phone` (PII), and `post_approval_disbursement_date` (future leakage)
- **Split:** Stratified 60/20/20 (train/validation/sealed test) with `random_state=42` performed before fitting any imputer, encoder, or scaler.

## Validation Metrics & Model Choice
<!-- METRICS:START -->
- **Winning model:** `LogisticRegression` (cutoff `0.50`)
- **Sealed test set:** TN=43, FP=11, FN=5, TP=101 | Precision=0.902 | Recall=0.953 | F1=0.927

| Model | TN | FP | FN | TP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DummyBaseline | 0 | 55 | 0 | 105 | 0.656 | 1.000 | 0.792 |
| LogisticRegression | 44 | 11 | 5 | 100 | 0.901 | 0.952 | 0.926 |
| RandomForest | 43 | 12 | 10 | 95 | 0.888 | 0.905 | 0.896 |
<!-- METRICS:END -->

## Error Analysis
<!-- ERRORS:START -->
- **False Positive (FP):** `income=155206`, `loan_amount=431057`, `credit_score=573`, `loan_to_income=2.78`, `employment_type=salaried`, `city=Islamabad`, `prob=0.569`
- **False Negative (FN):** `income=96478`, `loan_amount=93115`, `credit_score=512`, `loan_to_income=0.97`, `employment_type=salaried`, `city=Lahore`, `prob=0.211`
<!-- ERRORS:END -->

## Subgroup Fairness, Drift & Limitations
- Synthetic/historical data may underrepresent `contract` or `self_employed` workers and specific cities.
- Data drift can occur if inflation shifts typical `income` and `loan_amount` distributions over time.

## When NOT to Use ML
Do not use ML for regulatory compliance checks (e.g., verifying legal minimum age or blacklisted CNICs). Use deterministic rule-based checks instead.