"""VTX-03 Starter: 2-step Retail ETL Pipeline using Kubeflow Pipelines (KFP v2).

Step 1: Runs locally at $0 cost to compile this Python DAG into `pipeline.json`.
Step 2 (optional): Pass `--submit` to run the compiled pipeline on Vertex AI.
"""

import argparse
import os
from dotenv import load_dotenv
from kfp import compiler, dsl

load_dotenv()


@dsl.component(base_image="python:3.11")
def extract_retail_skus(raw_csv_text: str) -> list[str]:
    """Step 1 (Extract): Clean and split raw SKU strings."""
    return [item.strip().upper() for item in raw_csv_text.split(",") if item.strip()]


@dsl.component(base_image="python:3.11")
def summarize_catalog(sku_list: list[str]) -> str:
    """Step 2 (Transform/Load): Build a quick catalog summary string."""
    unique_skus = sorted(set(sku_list))
    return f"Processed {len(sku_list)} rows ({len(unique_skus)} unique SKUs): {', '.join(unique_skus)}"


@dsl.pipeline(
    name="vtx03-retail-etl-demo",
    description="2-step ETL demo: clean SKU list -> summarize catalog",
)
def retail_etl_pipeline(
    raw_csv_text: str = "sku-101, sku-202, sku-101, sku-303",
) -> str:
    extract_task = extract_retail_skus(raw_csv_text=raw_csv_text)
    summary_task = summarize_catalog(sku_list=extract_task.output)
    return summary_task.output


def compile_pipeline(output_path: str = "pipeline.json") -> None:
    compiler.Compiler().compile(
        pipeline_func=retail_etl_pipeline,
        package_path=output_path,
    )
    print(f"[OK] Compiled pipeline to {output_path} ($0 local step).")


def submit_pipeline(template_path: str = "pipeline.json") -> None:
    from google.cloud import aiplatform

    project_id = os.environ.get("GOOGLE_CLOUD_PROJECT")
    location = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
    gcs_bucket = os.environ.get("GCS_BUCKET")

    if not project_id or not gcs_bucket:
        raise RuntimeError(
            "Set GOOGLE_CLOUD_PROJECT and GCS_BUCKET in your environment or .env file before using --submit."
        )

    aiplatform.init(project=project_id, location=location)
    job = aiplatform.PipelineJob(
        display_name="vtx03-retail-etl-demo",
        template_path=template_path,
        pipeline_root=f"gs://{gcs_bucket}/pipeline_root",
        enable_caching=True,
    )
    print(f"Submitting PipelineJob to Vertex AI ({location})...")
    job.run(sync=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VTX-03 KFP demo")
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Also submit the compiled pipeline.json to Vertex AI (incurs minor cloud usage)",
    )
    args = parser.parse_args()

    compile_pipeline("pipeline.json")
    if args.submit:
        submit_pipeline("pipeline.json")
