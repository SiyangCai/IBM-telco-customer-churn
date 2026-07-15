from pathlib import Path

import sagemaker
from sagemaker.sklearn.model import SKLearnModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]

AWS_REGION = "eu-west-2"
ROLE_ARN = "arn:aws:iam::893338225098:role/service-role/AmazonSageMakerAdminIAMExecutionRole"

MODEL_ARTIFACT = (
    "s3://caisy-ibm-telco-churn-sagemaker/"
    "models/ibm-telco-churn-xgb-2026-07-14-20-52-23-932/output/model.tar.gz"
)

SOURCE_DIR = str(PROJECT_ROOT / "sagemaker")
ENTRY_POINT = "inference.py"
ENDPOINT_NAME = "ibm-telco-churn-endpoint"


def main():
    session = sagemaker.Session()

    model = SKLearnModel(
        model_data=MODEL_ARTIFACT,
        role=ROLE_ARN,
        entry_point=ENTRY_POINT,
        source_dir=SOURCE_DIR,
        framework_version="1.2-1",
        py_version="py3",
        sagemaker_session=session,
    )

    predictor = model.deploy(
        initial_instance_count=1,
        instance_type="ml.m5.large",
        endpoint_name=ENDPOINT_NAME,
    )

    print(f"Endpoint deployed: {predictor.endpoint_name}")


if __name__ == "__main__":
    main()