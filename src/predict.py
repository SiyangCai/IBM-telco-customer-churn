from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path("models/xgboost_churn_model.joblib")
THRESHOLD_PATH = Path("models/xgboost_churn_threshold.joblib")


def load_artifacts(model_path=MODEL_PATH, threshold_path=THRESHOLD_PATH):
    """Load trained model pipeline and decision threshold."""
    model = joblib.load(model_path)
    threshold = joblib.load(threshold_path)

    return model, threshold


def predict_churn(input_data, model, threshold):
    """Predict churn probability and class for input customer data."""
    if isinstance(input_data, dict):
        input_data = pd.DataFrame([input_data])

    churn_probability = model.predict_proba(input_data)[:, 1]
    churn_prediction = (churn_probability >= threshold).astype(int)

    results = input_data.copy()
    results["churn_probability"] = churn_probability
    results["churn_prediction"] = churn_prediction

    return results


def main():
    model, threshold = load_artifacts()

    sample_customer = {
        "Gender": "Female",
        "Senior Citizen": "No",
        "Partner": "Yes",
        "Dependents": "No",
        "Tenure Months": 12,
        "Phone Service": "Yes",
        "Multiple Lines": "No",
        "Internet Service": "Fiber optic",
        "Online Security": "No",
        "Online Backup": "No",
        "Device Protection": "No",
        "Tech Support": "No",
        "Streaming TV": "Yes",
        "Streaming Movies": "Yes",
        "Contract": "Month-to-month",
        "Paperless Billing": "Yes",
        "Payment Method": "Electronic check",
        "Monthly Charges": 90.0,
        "Total Charges": 1080.0,
        "CLTV": 3000,
    }

    prediction = predict_churn(sample_customer, model, threshold)

    print(prediction[["churn_probability", "churn_prediction"]])


if __name__ == "__main__":
    main()