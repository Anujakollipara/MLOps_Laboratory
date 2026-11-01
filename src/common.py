
import yaml
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def load_config():
    config_path = ROOT / "config" / "config.yaml"

    with open(config_path, "r") as file:
        return yaml.safe_load(file)


def load_dataset():
    config = load_config()

    dataset_path = ROOT / config["dataset"]["path"]

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    df = pd.read_csv(dataset_path)

    target = config["dataset"]["target"]

    if target not in df.columns:
        raise ValueError(
            f"Target column '{target}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    return df, target
