"""Exercise Streamlit pages and predictions with the project's real dataset."""

import json
from pathlib import Path
import unittest

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.customers = pd.read_csv(DATASET, keep_default_na=False).head(3)
        cls.pipeline = joblib.load(ROOT / "models" / "adaboost_model.pkl")
        cls.report = json.loads((ROOT / "reports" / "evaluation.json").read_text(encoding="utf-8"))

    def setUp(self):
        self.app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assert_clean()

    def assert_clean(self):
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)

    def visit(self, page):
        self.app.sidebar.radio[0].set_value(page).run()
        self.assert_clean()

    def upload(self, content):
        self.app.file_uploader[0].upload("customers.csv", content, "text/csv").run()

    def test_overview_and_interactive_charts(self):
        metrics = {metric.label: metric.value for metric in self.app.metric}
        self.assertEqual(metrics["Accuracy"], f"{self.report['test_metrics']['accuracy']:.3f}")
        self.visit("Data analytics")
        self.assertEqual(len(self.app.get("plotly_chart")), 6)
        self.visit("Model performance")
        self.assertEqual(len(self.app.get("plotly_chart")), 3)
        self.assertIn("Tuned validation", self.app.dataframe[0].value.index)

    def test_customer_form_with_inactive_services_and_missing_total(self):
        self.visit("Customer prediction")
        for field in self.app.selectbox:
            if field.label in {"Phone service", "Internet service"}:
                field.set_value("No")
        self.app.button[0].click().run()
        self.assert_clean()
        metrics = {metric.label: metric.value for metric in self.app.metric}
        self.assertIn(metrics["Churn prediction"], ("Yes", "No"))
        self.assertGreaterEqual(float(metrics["Estimated churn probability"].rstrip("%")), 0)
        self.assertLessEqual(float(metrics["Estimated churn probability"].rstrip("%")), 100)

    def test_bulk_predictions_match_pipeline_and_offer_download(self):
        self.visit("Bulk prediction")
        customers = self.customers.copy()
        customers.loc[0, ["TotalCharges", "Contract"]] = ""
        customers.loc[1, "customerID"] = "=SUM(1,2)"
        self.upload(customers.to_csv(index=False).encode("utf-8"))
        self.assert_clean()

        output = self.app.dataframe[-1].value
        self.assertEqual(output["customer_row"].tolist(), [1, 2, 3])
        self.assertEqual(output["customerID"].iloc[1], "'=SUM(1,2)")
        self.assertIn("Download predictions", [button.label for button in self.app.get("download_button")])

        inputs = customers[list(self.pipeline.feature_names_in_)].copy()
        inputs["TotalCharges"] = pd.to_numeric(inputs["TotalCharges"], errors="coerce")
        inputs["Contract"] = inputs["Contract"].replace("", np.nan)
        probabilities = self.pipeline.predict_proba(inputs)[:, 1]
        np.testing.assert_allclose(output["estimated_churn_probability"], probabilities, atol=5e-7, rtol=0)
        self.assertEqual(
            output["churn_prediction"].tolist(),
            np.where(self.pipeline.predict(inputs) == 1, "Yes", "No").tolist(),
        )
        cutoffs = self.report["risk_thresholds"]
        expected_risk = np.select(
            [probabilities >= cutoffs["high_min"], probabilities >= cutoffs["medium_min"]],
            ["High", "Medium"],
            default="Low",
        )
        self.assertEqual(output["risk_level"].tolist(), expected_risk.tolist())

    def test_bulk_validation_errors(self):
        self.visit("Bulk prediction")
        empty_customer = pd.DataFrame([[""] * len(self.customers.columns)], columns=self.customers.columns)
        cases = [
            (b"", "unique, nonempty column names"),
            (b"tenure,tenure\n1,2\n", "unique, nonempty column names"),
            (b"tenure\n", "at least one customer"),
            (b"tenure\n1\n", "Missing required columns"),
            (b"a,b\n1,2,3\n", "Expected 2"),
            (b"\xff", "Could not process the CSV"),
            (empty_customer.to_csv(index=False).encode(), "must contain at least one value"),
            (self.customers.assign(tenure=-1).to_csv(index=False).encode(), "nonnegative"),
            (self.customers.assign(tenure=1.5).to_csv(index=False).encode(), "whole number"),
            (self.customers.assign(MonthlyCharges="inf").to_csv(index=False).encode(), "finite"),
            (self.customers.assign(Contract="Unknown").to_csv(index=False).encode(), "Contract must be one of"),
            (self.customers.assign(InternetService="No", TechSupport="Yes").to_csv(index=False).encode(), "conflicts"),
        ]
        for content, message in cases:
            with self.subTest(message=message):
                self.app.file_uploader[0].clear().run()
                self.upload(content)
                self.assertFalse(self.app.exception)
                self.assertTrue(any(message in error.value for error in self.app.error))
                self.assertNotIn(
                    "Download predictions", [button.label for button in self.app.get("download_button")]
                )
