# Vertex AI Retail MLOps & Agentic RAG Lab

Hands-on implementation of end-to-end **GenAI + Classical MLOps** workflows on **Google Cloud Vertex AI**, built around a retail inventory & store-operations scenario.

## Architecture Overview

```mermaid
flowchart LR
    A["Retail Policy Docs (sample_policy.md)"] -->|Upload| B["GCS Bucket (us-central1)"]
    B -->|Serverless RAG Ingestion| C["Vertex AI RAG Engine (Vector Search)"]
    C -->|Semantic Retrieval| D["Google ADK Agent (my_agent/)"]
    D -->|Tool Call| E["lookup_sku_stock Tool"]

    F["Retail SKU / Tabular Data"] -->|"@dsl.component ETL"| G["Vertex AI Pipelines (KFP v2)"]
    G -->|Artifact & Metadata Lineage| H["Vertex ML Metadata + GCS pipeline_root"]
    I["scikit-learn Training Trials"] -->|"log_params & log_metrics"| J["Vertex AI Experiments"]
    J -->|"Model.upload (v1 -> v2)"| K["Vertex AI Model Registry (champion alias)"]
```

---

## Modules & Verified Highlights

| Module | Stack | What It Demonstrates | Verified Results / Learnings |
| :--- | :--- | :--- | :--- |
| **[`my_agent/`](my_agent/agent.py)** | Google ADK, Gemini | Agent with structured tool calling (`lookup_sku_stock`) | Verified tool-augmented SKU inventory queries via `adk run` |
| **[`rag_demo.py`](rag_demo.py)** | Vertex AI RAG Engine, Vector Search, GCS | Serverless RAG corpus creation, chunking (`512` / overlap `100`), similarity threshold filtering (`0.5`), cleanup | Switched new-project regional endpoint from Spanner mode to **Serverless mode** in `us-central1` |
| **[`pipeline_demo.py`](pipeline_demo.py)** | Kubeflow Pipelines (`kfp` v2), Vertex AI Pipelines | 2-step containerized ETL DAG (`@dsl.component`, `@dsl.pipeline`), local IR compilation (`pipeline.json`), `enable_caching=True` | **Cold run:** `9m 04s` (VM cold start + `pip install`) → **Cached re-run:** `~2.8s` (`SKIPPED`, `$0` VM compute) |
| **[`experiments_demo.py`](experiments_demo.py)** | Vertex AI Experiments, `scikit-learn` | Reproducible experiment tracking comparing hyperparameters & metrics locally to GCP | Logged `rf-baseline-d2` (`F1=0.7259`) vs `rf-tuned-d6` (`F1=0.8310`) |
| **[`registry_demo.py`](registry_demo.py)** | Vertex AI Model Registry, GCS | Artifact upload & immutable versioning (`v1` `baseline` → `v2` `champion`) using `parent_model` | Registered versioned `sklearn-cpu.1-6` models without spinning up idle 24/7 endpoints |

---

## Quickstart

### 1. Prerequisites
- Python 3.11+
- Google Cloud project with billing enabled and Application Default Credentials (`gcloud auth application-default login`)
- Enabled APIs: `aiplatform.googleapis.com`, `storage.googleapis.com`, `compute.googleapis.com`, `vectorsearch.googleapis.com`

### 2. Local Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```
Edit `.env` with your `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION=us-central1`, and `GCS_BUCKET`.

### 3. Run Each Module

- **KFP v2 Pipeline — Local Compile Only (`$0`):**
  ```powershell
  python .\pipeline_demo.py
  ```
- **KFP v2 Pipeline — Submit to Vertex AI (`us-central1`):**
  ```powershell
  python .\pipeline_demo.py --submit
  ```
- **Experiments Tracking:**
  ```powershell
  python .\experiments_demo.py
  ```
- **Model Registry Versioning (`v1` → `v2`):**
  ```powershell
  python .\registry_demo.py
  ```
- **RAG Engine Demo:**
  ```powershell
  python .\rag_demo.py
  ```
- **ADK Agent CLI:**
  ```powershell
  adk run .\my_agent\
  ```

---

## Cost-Safety Notes
- **Local KFP compilation (`pipeline_demo.py` without `--submit`) costs `$0`.**
- **`--submit` incurs a `$0.03` pipeline orchestrator fee per run**, while `enable_caching=True` avoids VM compute for unchanged steps.
- **No idle Endpoints:** Model Registry registration (`$0` compute) is intentionally decoupled from `model.deploy()` so no 24/7 Endpoint VMs remain billed after testing.
