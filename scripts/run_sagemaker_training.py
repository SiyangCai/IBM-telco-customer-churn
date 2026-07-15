from pathlib import Path

import sagemaker
from sagemaker.sklearn.estimator import SKLearn


PROJECT_ROOT = Path(__file__).resolve().parents[1]

AWS_REGION = "eu-west-2"
ROLE_ARN = "arn:aws:iam::893338225098:role/service-role/AmazonSageMakerAdminIAMExecutionRole"
BUCKET = "caisy-ibm-telco-churn-sagemaker"

S3_TRAINING_DATA = f"s3://{BUCKET}/data/"
S3_OUTPUT_PATH = f"s3://{BUCKET}/models/"

SOURCE_DIR = str(PROJECT_ROOT / "sagemaker")
ENTRY_POINT = "train.py"


def main():

    # create connection
    session = sagemaker.Session()

    estimator = SKLearn(
        entry_point=ENTRY_POINT,
        source_dir=SOURCE_DIR,
        role=ROLE_ARN,
        instance_type="ml.m5.large",
        instance_count=1,
        framework_version="1.2-1",
        py_version="py3",
        output_path=S3_OUTPUT_PATH,
        base_job_name="ibm-telco-churn-xgb",
        sagemaker_session=session,
        hyperparameters={
            "config": "model_config.json"
        },
    )

    estimator.fit({
        "train": S3_TRAINING_DATA
    })


if __name__ == "__main__":
    main()