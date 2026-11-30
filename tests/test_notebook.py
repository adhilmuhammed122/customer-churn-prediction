"""Run the notebook with the original dataset in an isolated project folder."""

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import joblib
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient
import nbformat
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "customer_churn.ipynb"
DATASET = ROOT / "dataset" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def execute(book, directory, kernel):
    return NotebookClient(
        book, kernel_name=kernel, timeout=600, resources={"metadata": {"path": str(directory)}}
    ).execute()


class NotebookTests(unittest.TestCase):
    def test_clean_run_saves_model_and_consistent_reports(self):
        book = nbformat.read(NOTEBOOK, as_version=4)
        nbformat.validate(book)
        kernel = book.metadata.kernelspec.name
        spec = KernelSpecManager().get_kernel_spec(kernel)
        self.assertEqual(Path(spec.argv[0]), Path(sys.executable))

        with tempfile.TemporaryDirectory(prefix="churnguard-test-", dir=ROOT) as temporary:
            project = Path(temporary)
            (project / "notebooks").mkdir()
            (project / "dataset").mkdir()
            shutil.copyfile(NOTEBOOK, project / "notebooks" / NOTEBOOK.name)
            shutil.copyfile(DATASET, project / "dataset" / DATASET.name)

            opening = nbformat.v4.new_notebook(cells=book.cells[:5])
            execute(opening, project, kernel)
            self.assertEqual([cell.execution_count for cell in opening.cells if cell.cell_type == "code"], [1, 2])

            for cell in book.cells:
                if cell.cell_type == "code":
                    cell.outputs = []
                    cell.execution_count = None
            execute(book, project / "notebooks", kernel)
            code_cells = [cell for cell in book.cells if cell.cell_type == "code"]
            self.assertEqual([cell.execution_count for cell in code_cells], list(range(1, 14)))
            self.assertFalse(any(output.output_type == "error" for cell in code_cells for output in cell.outputs))

            report_dir = project / "reports"
            report = json.loads((report_dir / "evaluation.json").read_text(encoding="utf-8"))
            published = json.loads((ROOT / "reports" / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual(report["confusion_matrix"], published["confusion_matrix"])
            for name, value in report["test_metrics"].items():
                self.assertAlmostEqual(value, published["test_metrics"][name], places=6)
            scored = pd.read_csv(report_dir / "holdout_scores.csv")
            self.assertEqual(report["training_rows"] + report["test_rows"], len(pd.read_csv(DATASET)))
            self.assertEqual(len(scored), report["test_rows"])
            self.assertEqual(sum(map(sum, report["confusion_matrix"])), len(scored))
            self.assertAlmostEqual(
                report["test_metrics"]["roc_auc"], roc_auc_score(scored["actual_churn"], scored["churn_probability"])
            )
            (_, false_positives), (false_negatives, true_positives) = report["confusion_matrix"]
            expected_f1 = 2 * true_positives / (2 * true_positives + false_positives + false_negatives)
            self.assertAlmostEqual(report["test_metrics"]["f1"], expected_f1)
            self.assertEqual(len(list((report_dir / "figures").glob("*.png"))), 7)

            pipeline = joblib.load(project / "models" / "adaboost_model.pkl")
            rows = pd.read_csv(DATASET, nrows=3)[list(pipeline.feature_names_in_)].copy()
            rows["TotalCharges"] = pd.to_numeric(rows["TotalCharges"], errors="coerce")
            rows.loc[0, "TotalCharges"] = np.nan
            rows.loc[0, "Contract"] = np.nan
            self.assertEqual(pipeline.predict(rows.iloc[[0]]).shape, (1,))
            probabilities = pipeline.predict_proba(rows)
            self.assertEqual(probabilities.shape, (3, 2))
            np.testing.assert_allclose(probabilities.sum(axis=1), 1)
