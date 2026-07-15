from pathlib import Path

import pandas as pd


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


def load_data(data_path):
    """Load the raw Telco churn dataset."""
    data_path = Path(data_path)
    return pd.read_excel(data_path)


def prepare_features_target(df):
    """Clean the dataset and split it into features and target."""
    X = df.drop(columns=DROP_COLS).copy()
    y = df[TARGET].copy()

    X["Total Charges"] = pd.to_numeric(X["Total Charges"], errors="coerce")

    return X, y