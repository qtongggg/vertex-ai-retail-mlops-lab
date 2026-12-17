"""VTX-02 Demo: Vertex AI RAG Engine (Serverless Vector Search in us-central1)."""

import os
from dotenv import load_dotenv
import vertexai
from vertexai.preview import rag

load_dotenv()

PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT")
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
GCS_BUCKET = os.environ.get("GCS_BUCKET")

if not PROJECT_ID or not GCS_BUCKET:
    raise RuntimeError(
        "Set GOOGLE_CLOUD_PROJECT and GCS_BUCKET in your environment or .env file."
    )

GCS_URI = f"gs://{GCS_BUCKET}/docs/"


def main() -> None:
    vertexai.init(project=PROJECT_ID, location=LOCATION)

    print(f"0. Switching RAG Engine to Serverless mode in {LOCATION}...")
    rag_engine_config = rag.RagEngineConfig(
        name=f"projects/{PROJECT_ID}/locations/{LOCATION}/ragEngineConfig",
        rag_managed_db_config=rag.RagManagedDbConfig(mode=rag.Serverless()),
    )
    rag.update_rag_engine_config(rag_engine_config=rag_engine_config)

    print("1. Creating RAG corpus...")
    rag_corpus = rag.create_corpus(display_name="vtx-learning-corpus")
    print("   Corpus:", rag_corpus.name)

    print("2. Importing & chunking files from GCS...")
    import_response = rag.import_files(
        corpus_name=rag_corpus.name,
        paths=[GCS_URI],
        transformation_config=rag.TransformationConfig(
            chunking_config=rag.ChunkingConfig(
                chunk_size=512,
                chunk_overlap=100,
            )
        ),
    )
    print("   Imported files count:", import_response.imported_rag_files_count)

    print("3. Querying RAG corpus...")
    rag_retrieval_config = rag.RagRetrievalConfig(
        top_k=5,
        filter=rag.Filter(vector_distance_threshold=0.5),
    )
    response = rag.retrieval_query(
        rag_resources=[rag.RagResource(rag_corpus=rag_corpus.name)],
        text="What are the key return and inventory policies?",
        rag_retrieval_config=rag_retrieval_config,
    )

    for idx, ctx in enumerate(response.contexts.contexts, start=1):
        print(f"\n--- Chunk {idx} (source: {ctx.source_uri}) ---")
        print(ctx.text)


if __name__ == "__main__":
    main()
