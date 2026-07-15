import json
from pathlib import Path

import joblib
import pandas as pd


# model_fn
# input_fn
# predict_fn
# output_fn



MODEL_FILE = "xgboost_churn_model.joblib"
THRESHOLD_FILE = "xgboost_churn_threshold.joblib"


def model_fn(model_dir): # load the model
    """Load model artifacts from SageMaker model directory."""
    model_dir = Path(model_dir)

    model = joblib.load(model_dir / MODEL_FILE)
    threshold = joblib.load(model_dir / THRESHOLD_FILE)

    return {
        "model": model,
        "threshold": threshold,
    }


def input_fn(request_body, request_content_type): # parse incoming data
    """Deserialize incoming request data."""
    if request_content_type == "application/json":
        payload = json.loads(request_body)

        if isinstance(payload, dict):
            return pd.DataFrame([payload])

        if isinstance(payload, list):
            return pd.DataFrame(payload)

    raise ValueError(f"Unsupported content type: {request_content_type}")


def predict_fn(input_data, model_artifacts): # run prediction
    """Run churn prediction."""
    model = model_artifacts["model"]
    threshold = model_artifacts["threshold"]

    churn_probability = model.predict_proba(input_data)[:, 1]
    churn_prediction = (churn_probability >= threshold).astype(int)

    results = []

    for probability, prediction in zip(churn_probability, churn_prediction):
        results.append({
            "churn_probability": float(probability),
            "churn_prediction": int(prediction),
        })

    return results


def output_fn(prediction, response_content_type): # format response
    """Serialize prediction response."""
    if response_content_type == "application/json":
        return json.dumps(prediction)

    raise ValueError(f"Unsupported response content type: {response_content_type}")