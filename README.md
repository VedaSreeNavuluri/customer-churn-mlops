# Customer Churn Prediction – MLOps Project

A customer churn classification project with feature engineering, model comparison, a saved scikit-learn pipeline, and a FastAPI prediction service.

## Selected model

**Logistic Regression** (selected using the highest F1-score on a stratified 20% hold-out test set).

Evaluation results are saved in `models/model_metrics.json`. The model is a fitted preprocessing + classifier pipeline, so the API applies the same imputation, scaling, and categorical encoding learned during training.

## Project structure

```text
customer-churn-mlops/
├── app/
│   ├── __init__.py
│   └── main.py
├── models/
│   ├── best_churn_model.joblib
│   └── model_metrics.json
├── data/
│   ├── customer_churn.csv
│   └── unseen_customers.csv
├── config.json
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

## Run locally

Python 3.11 or newer is recommended.

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
uvicorn main:app --reload
```

Open:
- API docs: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health

## Example prediction request

Send a `POST` request to `/predict` with JSON:

```json
{
  "tenure_months": 44,
  "monthly_charges_inr": 1224.17,
  "total_charges_inr": 59757.62,
  "contract_type": "Two year",
  "internet_service": "Fiber",
  "phone_service": "Yes",
  "tech_support": "No",
  "streaming_service": "No",
  "payment_method": "Credit card",
  "support_calls_last_90_days": 1,
  "late_payments_last_6_months": 1
}
```

The response includes `prediction` (`Churn` or `Not Churn`) and `churn_probability`.

## Run with Docker

```bash
docker build -t customer-churn-api .
docker run --rm -p 8000:8000 customer-churn-api
```

Then open http://localhost:8000/docs.

## Model evaluation

The project compares Logistic Regression and Random Forest using accuracy, precision, recall, and F1-score. The selected model and evaluation metrics are in `models/model_metrics.json`.

## Notes

- The API expects the raw customer fields and derives the engineered features itself.
- Missing numeric and categorical values are imputed by the fitted model pipeline.
- The model artifact was generated from the supplied `customer_churn.csv` dataset.
- Only use trusted model artifacts: loading joblib/pickle files can execute code.
