import json

import boto3


ENDPOINT_NAME = "ibm-telco-churn-endpoint"
REGION = "eu-west-2"


def main():

    # creates a client connected to the SageMaker Runtime service
    runtime = boto3.client("sagemaker-runtime", region_name=REGION)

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

    # locate endpoint

    response = runtime.invoke_endpoint(
        EndpointName=ENDPOINT_NAME,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(sample_customer),
    )

    result = response["Body"].read().decode("utf-8")
    print(result)


if __name__ == "__main__":
    main()