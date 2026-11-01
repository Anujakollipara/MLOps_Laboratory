
import json
import unittest
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent


class TestMLPipeline(unittest.TestCase):

    def test_dataset_exists(self):
        dataset = ROOT / "data" / "raw" / "dataset.csv"
        self.assertTrue(dataset.exists())

    def test_config_exists(self):
        config = ROOT / "config" / "config.yaml"
        self.assertTrue(config.exists())

    def test_model_created(self):
        model = ROOT / "models" / "trained_pipeline.pkl"
        self.assertTrue(model.exists())

    def test_model_can_be_loaded(self):
        model = ROOT / "models" / "trained_pipeline.pkl"
        loaded_model = joblib.load(model)
        self.assertIsNotNone(loaded_model)

    def test_metrics_created(self):
        metrics = ROOT / "reports" / "pipeline_metrics.json"
        self.assertTrue(metrics.exists())

    def test_metrics_are_valid(self):
        metrics = ROOT / "reports" / "pipeline_metrics.json"

        with open(metrics, "r") as file:
            data = json.load(file)

        self.assertIn("metrics", data)
        self.assertTrue(len(data["metrics"]) > 0)


if __name__ == "__main__":
    unittest.main()
