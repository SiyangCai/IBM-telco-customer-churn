import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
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
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


TARGET = "Churn Value"

DROP_COLS = [
    "CustomerID",
    "Count",
    "Country",
    "State",
    "Churn Label",
    "Churn Value",
    "Churn Score",
    "Churn Reason",
    "City",
    "Zip Code",
    "Lat Long",
    "Latitude",
    "Longitude",
]

# define batch command
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train", type=str, default="/opt/ml/input/data/train") # where SageMaker puts input data
    parser.add_argument("--model-dir", type=str, default="/opt/ml/model") # where SageMaker expects saved model artifacts
    parser.add_argument("--config", type=str, default="model_config.json") # configuration

    return parser.parse_args()


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_training_data(train_dir):
    train_dir = Path(train_dir)
    csv_files = list(train_dir.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {train_dir}")

    return pd.read_csv(csv_files[0])


def prepare_features_target(df):
    X = df.drop(columns=DROP_COLS).copy()
    y = df[TARGET].copy()

    X["Total Charges"] = pd.to_numeric(X["Total Charges"], errors="coerce")

    return X, y


def get_feature_columns(X):
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

    return numeric_features, categorical_features


def build_preprocessor(numeric_features, categorical_features):
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def build_model(preprocessor, xgboost_params, random_state):
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", XGBClassifier(
                random_state=random_state,
                **xgboost_params,
            )),
        ]
    )


def evaluate_model(model, X_test, y_test, threshold):
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def main():
    args = parse_args()

    config = load_config(args.config)

    random_state = config["random_state"]
    test_size = config["test_size"]
    threshold = config["threshold"]
    xgboost_params = config["xgboost_params"]

    df = load_training_data(args.train)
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

    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_dir / "xgboost_churn_model.joblib")
    joblib.dump(threshold, model_dir / "xgboost_churn_threshold.joblib")

    print(f"Saved model artifacts to {model_dir}")


if __name__ == "__main__":
    main()