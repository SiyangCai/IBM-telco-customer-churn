from pathlib import Path
import json

import joblib
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from data import load_data, prepare_features_target
from features import build_preprocessor, get_feature_columns

CONFIG_PATH = Path("config/model_config.json")
DATA_PATH = Path("data/raw/Telco_customer_churn.xlsx")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "xgboost_churn_model.joblib"
THRESHOLD_PATH = MODEL_DIR / "xgboost_churn_threshold.joblib"


def load_config(config_path):
    """Load model training configuration."""
    with open(config_path, "r", encoding="utf-8") as file:
        return json.load(file)
    

def build_model(preprocessor, xgboost_params, random_state):
    """Build the final XGBoost model pipeline."""
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", XGBClassifier(
                random_state=random_state,
                **xgboost_params,
            )),
        ]
    )

    return model


def evaluate_model(model, X_test, y_test, threshold):
    """Evaluate model using probability threshold."""
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
    }

    return metrics


def main():

    config = load_config(CONFIG_PATH)

    random_state = config["random_state"]
    test_size = config["test_size"]
    threshold = config["threshold"]
    xgboost_params = config["xgboost_params"]


    df = load_data(DATA_PATH)
    X, y = prepare_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    numeric_features, categorical_features = get_feature_columns(X_train)
    preprocessor = build_preprocessor(numeric_features, categorical_features)

    model = build_model(preprocessor, xgboost_params, random_state)
    model.fit(X_train, y_train)

    metrics = evaluate_model(model, X_test, y_test, threshold)

    print("Final model test metrics")
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(threshold, THRESHOLD_PATH)

    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved threshold to {THRESHOLD_PATH}")


if __name__ == "__main__":
    main()