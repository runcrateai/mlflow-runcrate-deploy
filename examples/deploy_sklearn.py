"""Example: deploy a scikit-learn MLflow model to a Runcrate GPU instance."""

from __future__ import annotations

import os
import pandas as pd
from mlflow.deployments import get_deploy_client


def main() -> None:
    model_uri = os.environ.get("MODEL_URI", "s3://my-bucket/mlflow/iris-classifier")
    deployment_name = os.environ.get("DEPLOYMENT_NAME", "iris-classifier")

    client = get_deploy_client("runcrate")

    deployment = client.create_deployment(
        name=deployment_name,
        model_uri=model_uri,
        config={
            "gpu_type": "L40S",
            "gpu_count": 1,
            "extra_pip_packages": ["boto3", "scikit-learn"],
            "idle_shutdown_minutes": 30,
        },
    )
    print(f"Deployed {deployment['name']} at {deployment['endpoint_url']}")

    sample = pd.DataFrame(
        [
            {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
            {"sepal_length": 6.7, "sepal_width": 3.1, "petal_length": 4.7, "petal_width": 1.5},
        ]
    )
    predictions = client.predict(deployment_name, sample)
    print("Predictions:", predictions.get_predictions())

    client.delete_deployment(deployment_name)
    print(f"Deleted {deployment_name}")


if __name__ == "__main__":
    main()
