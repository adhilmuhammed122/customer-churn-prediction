# ChurnGuard AI

![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB) ![scikit-learn](https://img.shields.io/badge/scikit--learn-AdaBoost-F7931E) ![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B)

## Project overview

ChurnGuard AI uses AdaBoost to predict telecom customer churn. A Jupyter notebook trains and evaluates the model. A Streamlit dashboard lets users score individual customers, validate and score CSV uploads, explore churn patterns, and review model performance.

![ChurnGuard AI dashboard overview showing held-out performance](reports/screenshots/overview.png)

## Business problem and objectives

Retention teams have limited time for outreach. This project measures how well subscription and billing information identifies customers who may leave and groups accounts by model score to support prioritization.

## Key features

- Individual churn predictions with risk tiers and suggested follow-up.
- Batch CSV validation, scoring, and download.
- Interactive churn analytics, holdout metrics, and feature importance.

## Model evaluation

The model was trained on **5,634 customers** and evaluated on **1,409 held-out customers**. Grid search evaluated 48 configurations with three-fold stratified cross-validation. The chosen configuration used **100 depth-two trees** with a **1.0 learning rate**.

| Evaluation | Accuracy | Churn precision | Churn recall | Churn F1 | ROC-AUC | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline CV validation mean | 0.800 | 0.649 | 0.540 | 0.589 | 0.848 | 0.659 |
| Tuned CV validation mean | 0.797 | 0.624 | 0.602 | 0.612 | 0.842 | 0.652 |
| Selected model on the held-out test set | 0.794 | 0.617 | 0.594 | 0.605 | 0.841 | 0.643 |

The tuned model won on validation F1, the prespecified selection metric. On the holdout, it correctly flagged 222 of 374 churners and flagged 138 customers who stayed. An always-stay classifier would have achieved 73.5% holdout accuracy and missed every churner.

| Actual / predicted | Stayed | Churned |
| --- | ---: | ---: |
| Stayed | 897 | 138 |
| Churned | 152 | 222 |

[Evaluation report](reports/evaluation.json) · [Model comparison](reports/model_comparison.csv) · [Confusion matrix and curves](reports/figures/holdout_evaluation.png)

## Dataset

The IBM Telco Customer Churn sample contains **7,043 accounts and 21 columns** covering demographics, tenure, phone and internet subscriptions, contracts, billing, and charges. The target is `Churn`, with `Yes` mapped to 1 and `No` mapped to 0. Customer IDs identify source records and are removed from the features. [Kaggle data card](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

The CSV, row-level holdout scores, and trained Joblib pipeline are generated or stored locally. Redistribution permission for the source CSV could not be verified. Before sharing a rerun notebook, clear its outputs because some cells display source-derived account attributes.

## Exploratory data analysis

In the original data, 26.5% of accounts churned. Median tenure was 10 months for customers who churned and 38 months for those who stayed. The notebook compares churn by contract, service, and payment type and checks missing values, repeated IDs, and charge distributions. [Churn distribution](reports/figures/churn_distribution.png) · [Churn by category](reports/figures/category_churn_rates.png)

## Data preprocessing

The notebook checks customer IDs for uniqueness, removes them from model inputs, and converts blank total charges to missing values. The pipeline learns median imputation for numeric fields and most-frequent imputation plus one-hot encoding for categorical fields inside each training fold.

## Architecture

```mermaid
flowchart LR
    Data["IBM Telco CSV"] --> Notebook["Jupyter notebook"]
    Notebook --> Pipeline["Fitted preprocessing and AdaBoost pipeline"]
    Notebook --> Reports["Evaluation reports and risk thresholds"]
    Pipeline --> App["Streamlit dashboard"]
    Reports --> App
    Data --> App
```

## Project structure

| Path | Purpose |
| --- | --- |
| `dataset/` | Local copy of the original IBM Telco CSV |
| `notebooks/customer_churn.ipynb` | EDA, cleaning, training, tuning, evaluation, and model export |
| `models/adaboost_model.pkl` | Locally generated Joblib pipeline used for inference |
| `reports/` | Metrics, model comparison, holdout scores, charts, and screenshots |
| `app.py` | Streamlit dashboard |
| `tests/` | Notebook execution and Streamlit interaction tests |

## Technologies

Python runs the project. Pandas and NumPy handle data, Matplotlib and Seaborn produce notebook figures, scikit-learn trains and evaluates the model, and Joblib persists the pipeline. JupyterLab and IPykernel run the notebook. Streamlit and Plotly provide the dashboard and interactive charts.

## AdaBoost and model training

AdaBoost trains shallow decision trees in sequence and increases the weight of examples misclassified in earlier rounds. Its weak learners make it possible to compare a simple stump baseline with deeper trees while keeping the same preprocessing pipeline. The tuned AdaBoost configuration was selected for its higher validation F1.

1. Reserve a stratified 20% holdout using seed 42.
2. Fit the preprocessing pipeline within each training fold.
3. Evaluate a baseline with 50 decision stumps and a learning rate of 1.0.
4. Grid-search tree depth, number of estimators, and learning rate with stratified cross-validation. Select by mean validation F1 and use the held-out test split for final evaluation.
5. Derive outreach tiers from the median and 80th percentile of out-of-fold training scores. On this run the cutoffs were **0.4047** and **0.5141**. The observed churn rates in low, medium, and high validation tiers were **6.3%**, **33.8%**, and **66.1%**, respectively.
6. Save the preprocessing and classifier together, reload the pipeline to verify predictions, and export the metrics and figures used in the dashboard.

[Training notebook](notebooks/customer_churn.ipynb) · [Feature importance](reports/figures/feature_importance.png) · [Probability calibration](reports/figures/probability_calibration.png)

## Run locally

Tested on an Apple Silicon Mac with Python 3.13.2, pandas 2.3.3, scikit-learn 1.9.1, JupyterLab 4.6.6, and Streamlit 1.67.0.

### 1. Set up Python

Clone the repository, then create the environment and register its local kernel. On Windows, use `.venv\Scripts\python.exe` in place of `.venv/bin/python`.

```bash
git clone https://github.com/adhilmuhammed122/customer-churn-prediction.git
cd customer-churn-prediction
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ipykernel install --sys-prefix --name churnguard-ai --display-name "Python (ChurnGuard AI)"
```

<details>
<summary>Setup for a workspace path containing a colon, such as AI:ML</summary>

Python venv treats a colon as a PATH separator on macOS. For a fresh setup, create the environment temporarily, move it into the project before installing dependencies, and use its interpreter directly. If the project already has a working `.venv`, start with the dependency installation command above.

```bash
stage=$(mktemp -d /tmp/churnguard-venv.XXXXXX)
python3 -m venv --without-pip "$stage/.venv" &&
  mv "$stage/.venv" .venv &&
  rmdir "$stage" &&
  .venv/bin/python -m ensurepip
```

Then run the dependency installation and kernel registration commands above.

</details>

### 2. Download the data and train

1. Download the [original IBM Telco CSV from Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
2. Create `dataset/` if needed and extract `WA_Fn-UseC_-Telco-Customer-Churn.csv` into it.
3. Launch JupyterLab, open `notebooks/customer_churn.ipynb`, select **Python (ChurnGuard AI)**, and choose **Run All Cells**. In VS Code, the same notebook can use `.venv/bin/python` as its kernel.
4. Confirm that the last cell saves the Joblib pipeline and evaluation files. Use the same environment to train and serve the model. Only load a Joblib pipeline you generated or obtained from a trusted source.

```bash
.venv/bin/python -m jupyterlab
```

### 3. Start the dashboard

```bash
.venv/bin/python -m streamlit run app.py
```

Open the local URL printed in the terminal. For batch scoring, download the header template from **Bulk prediction**, populate one row per customer, and upload the UTF-8 CSV. Blank features use the fitted imputers, and uploads with invalid or inconsistent values show row-level errors.

### 4. Run the tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

The tests use the original local dataset and the registered kernel. They exercise all dashboard pages, verify single and bulk scoring, test invalid CSVs, and rerun the notebook in an isolated folder.

## Dashboard screenshots

The images were captured from the running app. The single-customer screenshot uses the form’s default example values and an actual prediction from the saved pipeline.

<details>
<summary>Customer prediction</summary>

![Single-customer Streamlit form and a prediction with a low-risk tier](reports/screenshots/customer-prediction.png)

</details>

<details>
<summary>Data analytics</summary>

![Interactive dashboard charts for churn, contracts, charges, tenure, internet service, and payment](reports/screenshots/data-analytics.png)

</details>

<details>
<summary>Model performance</summary>

![Held-out metrics, confusion matrix, ROC curve, validation comparison, and feature importance](reports/screenshots/model-performance.png)

</details>

<details>
<summary>Bulk prediction</summary>

![Bulk prediction CSV format and upload controls](reports/screenshots/bulk-prediction.png)

</details>

## Limitations and next steps

- **Generalization.** The data is a single telecom sample. Validate performance on later billing periods and other providers before operational use.
- **Calibration.** The mean held-out estimate was 40.1% while actual churn was 26.5%. Holdout Brier score was 0.175 versus 0.195 for a constant estimate. Validate calibrated probabilities on separate data before using them for churn forecasts or financial estimates.
- **Selection and thresholds.** The same cross-validation folds informed hyperparameter selection and the risk bands. Try nested validation or a separate validation set, then choose outreach cutoffs based on retention costs and team capacity.
- **Impact and fairness.** Feature importance reflects model usage. Check precision and recall across demographic groups and run a controlled outreach trial to measure whether the suggested interventions help retain customers.

## Author

Adhil Muhammed · [GitHub](https://github.com/adhilmuhammed122)
