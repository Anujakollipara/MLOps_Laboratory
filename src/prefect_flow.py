
from pathlib import Path
import subprocess

from prefect import flow, task


PROJECT_DIR = Path(r"C:\MLOps_Laboratory")
PYTHON = PROJECT_DIR / ".venv" / "Scripts" / "python.exe"


@task(name="Check Dataset")
def check_dataset():

    dataset = PROJECT_DIR / "data" / "raw" / "dataset.csv"

    if not dataset.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset}"
        )

    print("Dataset found:", dataset)
    return True


@task(name="Train and Evaluate Model")
def train_model():

    script = PROJECT_DIR / "src" / "training_pipeline.py"

    result = subprocess.run(
        [str(PYTHON), str(script)],
        cwd=str(PROJECT_DIR),
        capture_output=True,
        text=True
    )

    print(result.stdout)

    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError("Training pipeline failed.")

    print("Model training and evaluation completed.")


@task(name="Verify Pipeline Outputs")
def verify_outputs():

    model = PROJECT_DIR / "models" / "trained_pipeline.pkl"
    metrics = PROJECT_DIR / "reports" / "pipeline_metrics.json"

    if not model.exists():
        raise FileNotFoundError("Trained model was not created.")

    if not metrics.exists():
        raise FileNotFoundError("Metrics report was not created.")

    print("Trained model verified:", model)
    print("Metrics report verified:", metrics)


@flow(name="Ecommerce MLOps Workflow")
def ecommerce_mlops_flow():

    check_dataset()
    train_model()
    verify_outputs()

    print("\nPrefect workflow completed successfully.")


if __name__ == "__main__":
    ecommerce_mlops_flow()
