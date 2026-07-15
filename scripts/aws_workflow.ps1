# AWS S3 setup commands for IBM Telco Customer Churn project
# Run from the project root:
# C:\Users\caisy\OneDrive\IBM customer churn

$BucketName = "your-bucket-name-here"
$Region = "eu-west-2"
$LocalDataPath = "data/processed/telco_customer_churn.csv"
$S3DataPath = "s3://$BucketName/data/telco_customer_churn.csv"

# Check AWS identity
aws sts get-caller-identity

# Create S3 bucket
# mb: make bucket
aws s3 mb "s3://$BucketName" --region $Region

# Upload processed training data
# cp: copy
aws s3 cp $LocalDataPath $S3DataPath

# Verify upload
#ls: list
aws s3 ls "s3://$BucketName/data/"



# Optional: Start SageMaker training job
# This runs the cloud training job using the SageMaker Python SDK.
python scripts/run_sagemaker_training.py

# Optional: List generated SageMaker model artifacts, looking for model.tar.gz when finished.
aws s3 ls "s3://$BucketName/models/" --recursive

# for example:
$ModelArtifactS3Path = "s3://caisy-ibm-telco-churn-sagemaker/models/ibm-telco-churn-xgb-2026-07-14-20-52-23-932/output/model.tar.gz"
$LocalModelArtifactPath = "models/sagemaker-model.tar.gz"

aws s3 cp $ModelArtifactS3Path $LocalModelArtifactPath


# Deploy SageMaker endpoint
python scripts/deploy_sagemaker_endpoint.py

# Test SageMaker endpoint
python scripts/test_sagemaker_endpoint.py

# Delete SageMaker endpoint to stop ongoing charges
python scripts/delete_sagemaker_endpoint.py --endpoint-name ibm-telco-churn-endpoint