"""VTX-04 Step 1: Track local ML training runs in Vertex AI Experiments (~$0, runs in seconds)."""

import os
import joblib
from dotenv import load_dotenv
from google.cloud import aiplatform
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

load_dotenv()

PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT")
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
EXPERIMENT_NAME = "retail-stockout-rf"


def main() -> None:
    if not PROJECT_ID:
        raise RuntimeError(
            "Set GOOGLE_CLOUD_PROJECT in your environment or .env file."
        )

    # 1. Generate small synthetic retail stockout dataset (local, instant)
    X, y = make_classification(
        n_samples=600,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    # 2. Connect SDK to our Vertex AI Experiment
    aiplatform.init(
        project=PROJECT_ID,
        location=LOCATION,
        experiment=EXPERIMENT_NAME,
    )

    configs = [
        {"run_name": "rf-baseline-d2", "n_estimators": 20, "max_depth": 2},
        {"run_name": "rf-tuned-d6", "n_estimators": 100, "max_depth": 6},
    ]

    best_f1 = -1.0
    best_model = None
    best_run = ""

    for cfg in configs:
        run_name = cfg["run_name"]
        params = {
            "model_type": "RandomForestClassifier",
            "n_estimators": cfg["n_estimators"],
            "max_depth": cfg["max_depth"],
            "test_size": 0.25,
        }

        with aiplatform.start_run(run=run_name):
            aiplatform.log_params(params)

            clf = RandomForestClassifier(
                n_estimators=cfg["n_estimators"],
                max_depth=cfg["max_depth"],
                random_state=42,
            )
            clf.fit(X_train, y_train)
            preds = clf.predict(X_test)

            acc = round(float(accuracy_score(y_test, preds)), 4)
            f1 = round(float(f1_score(y_test, preds)), 4)
            aiplatform.log_metrics({"accuracy": acc, "f1_score": f1})

            print(f"[OK] Logged run '{run_name}' -> accuracy={acc}, f1_score={f1}")

            if f1 > best_f1:
                best_f1 = f1
                best_model = clf
                best_run = run_name

    # Save the winning model locally (ready for Step 2: Model Registry)
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, os.path.join("models", "model.joblib"))
    print(f"\nSaved winning model ({best_run}, f1={best_f1}) to models/model.joblib")

    # 3. Fetch comparison table back from Vertex AI Experiments
    print("\n--- Vertex AI Experiments Comparison ---")
    df = aiplatform.get_experiment_df()
    cols = [
        c
        for c in df.columns
        if c.startswith(("experiment_name", "run_name", "param.", "metric."))
    ]
    print(df[cols].to_string(index=False))
    print(
        f"\nView in Console: https://console.cloud.google.com/vertex-ai/experiments/experiments?project={PROJECT_ID}"
    )


if __name__ == "__main__":
    main()
