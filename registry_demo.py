"""VTX-04 Step 2: Register model v1 and v2 in Vertex AI Model Registry ($0 compute)."""

import os
from dotenv import load_dotenv
from google.cloud import aiplatform, storage

load_dotenv()

PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT")
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
BUCKET_NAME = os.environ.get("GCS_BUCKET")
LOCAL_MODEL_PATH = "models/model.joblib"
SERVING_IMAGE = "us-docker.pkg.dev/vertex-ai/prediction/sklearn-cpu.1-6:latest"


def upload_to_gcs(gcs_prefix: str) -> str:
    """Upload local model.joblib into gs://<bucket>/<gcs_prefix>/model.joblib."""
    client = storage.Client(project=PROJECT_ID)
    bucket = client.bucket(BUCKET_NAME)
    blob = bucket.blob(f"{gcs_prefix}/model.joblib")
    blob.upload_from_filename(LOCAL_MODEL_PATH)
    uri = f"gs://{BUCKET_NAME}/{gcs_prefix}"
    print(f"[OK] Uploaded {LOCAL_MODEL_PATH} -> {uri}/model.joblib")
    return uri


def main() -> None:
    if not PROJECT_ID or not BUCKET_NAME:
        raise RuntimeError(
            "Set GOOGLE_CLOUD_PROJECT and GCS_BUCKET in your environment or .env file."
        )

    aiplatform.init(project=PROJECT_ID, location=LOCATION)

    # 1. Upload & register v1 (baseline)
    v1_uri = upload_to_gcs("models/v1")
    model_v1 = aiplatform.Model.upload(
        display_name="retail-stockout-classifier",
        artifact_uri=v1_uri,
        serving_container_image_uri=SERVING_IMAGE,
        version_aliases=["baseline"],
        version_description="v1 baseline RandomForest model",
        labels={"stage": "dev", "track": "vtx04"},
        sync=True,
    )
    print(
        f"[OK] Registered v1: {model_v1.resource_name} (version={model_v1.version_id})"
    )

    # 2. Upload & register v2 under the SAME Model (using parent_model)
    v2_uri = upload_to_gcs("models/v2")
    model_v2 = aiplatform.Model.upload(
        display_name="retail-stockout-classifier",
        parent_model=model_v1.resource_name,
        artifact_uri=v2_uri,
        serving_container_image_uri=SERVING_IMAGE,
        version_aliases=["champion"],
        version_description="v2 tuned RandomForest (f1=0.831)",
        is_default_version=True,
        labels={"stage": "staging", "track": "vtx04"},
        sync=True,
    )
    print(
        f"[OK] Registered v2: {model_v2.resource_name} (version={model_v2.version_id})"
    )

    # 3. List all versions in Model Registry for this model
    print("\n--- Model Registry Versions ---")
    for ver in model_v2.versioning_registry.list_versions():
        print(
            f"  version={ver.version_id} | aliases={ver.version_aliases} | desc={ver.version_description}"
        )

    print(
        f"\nView in Console: https://console.cloud.google.com/vertex-ai/models?project={PROJECT_ID}"
    )


if __name__ == "__main__":
    main()
