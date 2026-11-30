"""Streamlit dashboard for the ChurnGuard AI notebook and trained pipeline."""

import csv
import io
import json
import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL = ROOT / "models" / "adaboost_model.pkl"
REPORTS = ROOT / "reports"

YES_NO = ("No", "Yes")
ADDONS = {
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
}
CATEGORIES = {
    "gender": ("Female", "Male"),
    "SeniorCitizen": ("0", "1"),
    "Partner": YES_NO,
    "Dependents": YES_NO,
    "PhoneService": YES_NO,
    "MultipleLines": (*YES_NO, "No phone service"),
    "InternetService": ("DSL", "Fiber optic", "No"),
    **{feature: (*YES_NO, "No internet service") for feature in ADDONS},
    "Contract": ("Month-to-month", "One year", "Two year"),
    "PaperlessBilling": YES_NO,
    "PaymentMethod": ("Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"),
}
NUMERIC = ("tenure", "MonthlyCharges", "TotalCharges")
METRICS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "roc_auc": "ROC-AUC",
    "average_precision": "Average precision",
}
BLUE = "#3869D4"
TEAL = "#16817A"
RISK_COLORS = {"Low": "green", "Medium": "orange", "High": "red"}


@st.cache_resource
def load_model(path, modified_ns):
    """Load the trusted local pipeline and refresh it after retraining."""
    return joblib.load(path)


def read_report():
    return json.loads((REPORTS / "evaluation.json").read_text(encoding="utf-8"))


def prediction_resources():
    return load_model(MODEL, MODEL.stat().st_mtime_ns), read_report()["risk_thresholds"]


def metric_cards(metrics, names):
    for column, name in zip(st.columns(len(names)), names):
        column.metric(METRICS[name], f"{metrics[name]:.3f}", border=True)


def chart(figure):
    figure.update_layout(margin=dict(l=8, r=12, t=36, b=12), legend_title_text="")
    st.plotly_chart(figure, width="stretch")


def overview():
    st.title("ChurnGuard AI")
    st.markdown(
        "Identify telecom customers at risk of leaving and prioritize retention outreach."
    )
    report = read_report()
    st.subheader("Held-out model performance")
    st.caption(f"{report['selected_model']} · {report['test_rows']:,} test customers")
    metric_cards(report["test_metrics"], ["accuracy", "recall", "f1", "roc_auc"])

    business, dataset = st.columns(2)
    with business:
        st.subheader("Retention planning")
        st.write(
            "When outreach capacity is limited, use the risk tiers to prioritize account reviews. "
            "Use contract and service details to tailor the follow-up."
        )
    with dataset:
        st.subheader("IBM Telco Customer Churn")
        customers = report["training_rows"] + report["test_rows"]
        st.write(
            f"The model was developed on {customers:,} telecom accounts using demographics, "
            "subscriptions, tenure and billing. The Churn label indicates whether a customer left."
        )
    st.subheader("How AdaBoost works")
    st.write(
        "AdaBoost trains shallow decision trees in sequence. Each round puts more weight on "
        "customers the previous trees misclassified. The final prediction combines the trees’ weighted votes."
    )


def row_error(mask, feature, problem):
    if mask.any():
        rows = ", ".join(str(position + 1) for position in np.flatnonzero(mask)[:5])
        raise ValueError(f"{feature} {problem}. Customer row(s) {rows}.")


def validate_features(frame, features):
    """Validate raw customer fields and match the fitted pipeline's input schema."""
    missing = [feature for feature in features if feature not in frame]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}.")
    inputs = frame[list(features)].copy()
    for feature in features:
        values = inputs[feature].astype("string").str.strip().replace("", pd.NA)
        if feature in NUMERIC:
            number = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
            invalid = values.notna().to_numpy() & (~np.isfinite(number) | (number < 0))
            row_error(invalid, feature, "must be a finite, nonnegative number")
            if feature == "tenure":
                row_error(np.isfinite(number) & (np.floor(number) != number), feature, "must be a whole number")
            inputs[feature] = number
        else:
            allowed = CATEGORIES[feature]
            row_error(values.notna() & ~values.isin(allowed), feature, f"must be one of {', '.join(allowed)}")
            if feature == "SeniorCitizen":
                inputs[feature] = values.map({"0": 0, "1": 1}).astype(float)
            else:
                inputs[feature] = values.astype(object).where(values.notna(), np.nan)

    row_error(inputs.isna().all(axis=1), "A customer profile", "must contain at least one value")
    for parent, children, unavailable in [
        ("PhoneService", ["MultipleLines"], "No phone service"),
        ("InternetService", ADDONS, "No internet service"),
    ]:
        for child in children:
            known = inputs[parent].notna() & inputs[child].notna()
            conflict = inputs[parent].eq("No").ne(inputs[child].eq(unavailable))
            row_error(known & conflict, child, f"conflicts with {parent}")
    return inputs


def predict(model, frame, thresholds):
    """Score validated profiles and assign tiers using unrounded probabilities."""
    inputs = validate_features(frame, model.feature_names_in_)
    probabilities = model.predict_proba(inputs)[:, list(model.classes_).index(1)]
    risk = np.select(
        [probabilities >= thresholds["high_min"], probabilities >= thresholds["medium_min"]],
        ["High", "Medium"],
        default="Low",
    )
    return pd.DataFrame({
        "churn_prediction": np.where(model.predict(inputs) == 1, "Yes", "No"),
        "estimated_churn_probability": probabilities.round(6),
        "risk_level": risk,
    })


def retention_suggestion(customer, risk):
    actions = {
        "High": "Reach out personally and ask about service or billing issues.",
        "Medium": "Send a targeted account check-in.",
        "Low": "Continue routine service and loyalty communications.",
    }
    if risk != "Low" and customer["Contract"] == "Month-to-month":
        return actions[risk] + " Offer a review of available contract terms."
    if risk != "Low" and customer["InternetService"] != "No" and customer["TechSupport"] == "No":
        return actions[risk] + " Offer help with setup or support options."
    return actions[risk]


def probability_note():
    st.caption(
        "AdaBoost’s estimated probability is a ranking score. On the holdout, "
        "the model overestimated churn on average. Risk tiers use validation-derived cutoffs."
    )


def customer_prediction():
    st.title("Customer churn prediction")
    model, thresholds = prediction_resources()
    with st.form("customer"):
        profile, services, billing = st.columns(3)
        with profile:
            st.subheader("Customer")
            gender = st.selectbox("Gender", CATEGORIES["gender"])
            senior = st.selectbox("Senior citizen", YES_NO)
            partner = st.selectbox("Partner", YES_NO)
            dependents = st.selectbox("Dependents", YES_NO)
            tenure = st.number_input("Tenure in months", min_value=0, value=12, step=1)
        with services:
            st.subheader("Services")
            phone = st.selectbox("Phone service", YES_NO, index=1)
            lines = st.selectbox("Multiple lines", YES_NO)
            internet = st.selectbox("Internet service", CATEGORIES["InternetService"])
            st.caption("Add-on choices apply when the matching service is active.")
            addons = {feature: st.selectbox(label, YES_NO) for feature, label in ADDONS.items()}
        with billing:
            st.subheader("Billing")
            contract = st.selectbox("Contract", CATEGORIES["Contract"])
            paperless = st.selectbox("Paperless billing", YES_NO)
            payment = st.selectbox("Payment method", CATEGORIES["PaymentMethod"])
            monthly = st.number_input("Monthly charges ($)", min_value=0.0, value=65.0, step=0.01)
            total = st.number_input("Total charges ($)", min_value=0.0, value=None, step=0.01,
                                    placeholder="Optional")
        submitted = st.form_submit_button("Predict churn", type="primary")

    if submitted:
        customer = {
            "gender": gender, "SeniorCitizen": str(int(senior == "Yes")),
            "Partner": partner, "Dependents": dependents, "tenure": tenure,
            "PhoneService": phone, "MultipleLines": lines if phone == "Yes" else "No phone service",
            "InternetService": internet, "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total,
            **{feature: value if internet != "No" else "No internet service"
               for feature, value in addons.items()},
        }
        result = predict(model, pd.DataFrame([customer]), thresholds).iloc[0]
        st.subheader("Prediction")
        classification, probability, tier = st.columns(3)
        classification.metric("Churn prediction", result["churn_prediction"], border=True)
        probability.metric("Estimated churn probability", f"{result['estimated_churn_probability']:.1%}", border=True)
        tier.badge(f"{result['risk_level']} risk", color=RISK_COLORS[result["risk_level"]])
        probability_note()
        st.write(retention_suggestion(customer, result["risk_level"]))


def data_analytics():
    st.title("Data analytics")
    data = pd.read_csv(DATASET)
    st.caption(f"Original IBM Telco dataset · {len(data):,} customer accounts")
    data["churned"] = data["Churn"].eq("Yes")

    counts = data["Churn"].value_counts().rename_axis("Churn").reset_index(name="Customers")
    left, right = st.columns(2)
    with left:
        chart(px.bar(counts, x="Churn", y="Customers", color="Churn", title="Customer churn",
                     color_discrete_map={"No": BLUE, "Yes": TEAL}))
    with right:
        category_chart(data, "Contract", "Contract type")

    left, right = st.columns(2)
    for column, feature, title, units in [
        (left, "MonthlyCharges", "Monthly charges", "Monthly charges ($)"),
        (right, "tenure", "Customer tenure", "Tenure in months"),
    ]:
        with column:
            chart(px.histogram(
                data, x=feature, color="Churn", nbins=24, barmode="overlay", opacity=0.65,
                title=title, labels={feature: units}, color_discrete_map={"No": BLUE, "Yes": TEAL},
            ))
    left, right = st.columns(2)
    with left:
        category_chart(data, "InternetService", "Internet service")
    with right:
        category_chart(data, "PaymentMethod", "Payment method")


def category_chart(data, feature, title):
    summary = (
        data.groupby(feature)["churned"].agg(Customers="size", Churn_rate="mean")
        .reset_index().sort_values("Churn_rate")
    )
    figure = px.bar(
        summary, x="Churn_rate", y=feature, orientation="h", hover_data=["Customers"],
        title=title, labels={feature: "", "Churn_rate": "Observed churn rate"},
        color_discrete_sequence=[BLUE],
    )
    figure.update_xaxes(tickformat=".0%", range=[0, 1])
    chart(figure)


def model_performance():
    st.title("Model performance")
    report = read_report()
    st.subheader("Held-out test results")
    st.caption(f"{report['selected_model']} · {report['test_rows']:,} customers")
    metric_cards(report["test_metrics"], ["accuracy", "precision", "recall"])
    metric_cards(report["test_metrics"], ["f1", "roc_auc", "average_precision"])

    labels = ["Stayed", "Churned"]
    scores = pd.read_csv(REPORTS / "holdout_scores.csv")
    fpr, tpr, _ = roc_curve(scores["actual_churn"], scores["churn_probability"])
    matrix, roc = st.columns(2)
    with matrix:
        chart(px.imshow(
            report["confusion_matrix"], x=labels, y=labels, text_auto=True,
            color_continuous_scale="Blues", title="Confusion matrix",
            labels={"x": "Predicted", "y": "Actual", "color": "Customers"}, aspect="auto",
        ))
    with roc:
        figure = go.Figure([
            go.Scatter(x=fpr, y=tpr, name=f"AdaBoost · AUC {report['test_metrics']['roc_auc']:.3f}",
                       mode="lines", line=dict(color=BLUE)),
            go.Scatter(x=[0, 1], y=[0, 1], name="Random ranking", mode="lines",
                       line=dict(color="#8492A6", dash="dash")),
        ])
        figure.update_layout(title="ROC curve", xaxis_title="False positive rate",
                             yaxis_title="True positive rate",
                             legend=dict(x=0.02, y=0.98, xanchor="left", yanchor="top"))
        chart(figure)

    st.subheader("Cross-validation comparison")
    st.caption(f"{report['cv_folds']} stratified folds on the training data. Model selection used validation F1.")
    comparison = pd.DataFrame({
        f"{name.title()} {label}": split[key]
        for name, split in report["cross_validation"].items()
        for key, label in [("train", "training"), ("test", "validation")]
    }).T.rename(columns=METRICS)
    st.dataframe(comparison.round(3), width="stretch")

    importance = pd.read_csv(REPORTS / "feature_importance.csv", names=["Feature", "Importance"], skiprows=1)
    importance["Feature"] = importance["Feature"].str.split("__", n=1).str[-1]
    chart(px.bar(
        importance.head(12).sort_values("Importance"), x="Importance", y="Feature",
        orientation="h", title="Top encoded features", color_discrete_sequence=[TEAL],
    ))
    st.caption("Impurity importance describes the model’s reliance on features. It does not establish causation.")


def read_uploaded_csv(content):
    reader = csv.reader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
    header = next(reader, [])
    header = [name.strip() for name in header]
    if not header or not all(header) or len(set(header)) != len(header):
        raise ValueError("The CSV needs a header with unique, nonempty column names.")
    rows = []
    for row in reader:
        if not row:
            continue
        if len(row) != len(header):
            raise ValueError(f"CSV line {reader.line_num} has {len(row)} fields. Expected {len(header)}.")
        rows.append(row)
    if not rows:
        raise ValueError("The CSV must contain at least one customer.")
    return pd.DataFrame(rows, columns=header)


def bulk_prediction():
    st.title("Bulk customer prediction")
    model, thresholds = prediction_resources()
    st.write("Upload a UTF-8 CSV with one customer per row. Use the model’s column names and category labels.")
    with st.expander("CSV format"):
        st.code(",".join(model.feature_names_in_), language="text")
        st.write("Blank cells use the pipeline’s imputation. Customer rows with no feature values are rejected.")
        st.write("SeniorCitizen uses 0 or 1. For inactive services, use No phone service or No internet service in the associated fields.")
        st.dataframe(pd.DataFrame(
            [(feature, ", ".join(options)) for feature, options in CATEGORIES.items()],
            columns=["Categorical column", "Allowed values"],
        ), hide_index=True, width="stretch")
        st.download_button("Download CSV header", ",".join(model.feature_names_in_) + "\n",
                           file_name="churnguard_template.csv", mime="text/csv")

    uploaded = st.file_uploader("Customer CSV", type="csv")
    if uploaded is None:
        return
    try:
        customers = read_uploaded_csv(uploaded.getvalue())
        results = predict(model, customers, thresholds)
    except (UnicodeError, csv.Error, ValueError) as error:
        st.error(f"Could not process the CSV. {error}")
        return
    results.insert(0, "customer_row", np.arange(1, len(results) + 1))
    if "customerID" in customers:
        ids = customers["customerID"]
        # Protect spreadsheet users from formula-like IDs supplied in an upload.
        safe_ids = ids.where(~ids.str.lstrip().str.startswith(("=", "+", "-", "@")), "'" + ids)
        results.insert(1, "customerID", safe_ids)

    st.subheader(f"{len(results):,} customer predictions")
    for column, (risk, color) in zip(st.columns(3), RISK_COLORS.items()):
        column.badge(f"{risk} risk · {results['risk_level'].eq(risk).sum():,}", color=color)
    probability_note()
    st.dataframe(results, hide_index=True, width="stretch")
    st.download_button("Download predictions", results.to_csv(index=False),
                       file_name="churnguard_predictions.csv", mime="text/csv", type="primary")


def main():
    st.set_page_config(page_title="ChurnGuard AI", page_icon="📊", layout="wide")
    pages = {
        "Overview": overview,
        "Customer prediction": customer_prediction,
        "Data analytics": data_analytics,
        "Model performance": model_performance,
        "Bulk prediction": bulk_prediction,
    }
    with st.sidebar:
        st.header("ChurnGuard AI")
        page = st.radio("Navigation", pages, label_visibility="collapsed")
    try:
        pages[page]()
    except FileNotFoundError as error:
        st.error(f"Required file is missing: {Path(error.filename).name}. "
                 "Place the IBM CSV in dataset/ and run the training notebook.")
    except (OSError, EOFError, pickle.UnpicklingError, KeyError, ValueError) as error:
        st.error(f"Could not display this page. {error}")


if __name__ == "__main__":
    main()
