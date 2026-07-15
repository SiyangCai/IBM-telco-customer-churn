import argparse

import boto3


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint-name", required=True)
    parser.add_argument("--region", default="eu-west-2")
    return parser.parse_args()


def main():
    args = parse_args()

    client = boto3.client("sagemaker", region_name=args.region)

    print(f"Deleting endpoint: {args.endpoint_name}")
    client.delete_endpoint(EndpointName=args.endpoint_name)

    print(f"Deleting endpoint config: {args.endpoint_name}")
    client.delete_endpoint_config(EndpointConfigName=args.endpoint_name)

    print("Done.")


if __name__ == "__main__":
    main()