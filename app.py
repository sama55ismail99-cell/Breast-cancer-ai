import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Breast Cancer Classifier", page_icon="🩺", layout="wide")

@st.cache_resource
def load_assets():
    model = joblib.load("model.joblib")
    feature_names = joblib.load("feature_names.joblib")
    stats = joblib.load("feature_stats.joblib")
    metrics = joblib.load("model_metrics.joblib")
    return model, feature_names, stats, metrics

try:
    model, feature_names, stats, metrics = load_assets()
except FileNotFoundError as exc:
    st.error(f"Required project file is missing: {exc}. Keep all .joblib files beside app.py.")
    st.stop()

st.title("Breast Cancer Classification")
st.write("Enter the 30 cell-measurement features to predict whether a sample is benign or malignant.")
st.caption("Educational machine-learning demonstration only. It is not a medical diagnosis.")

with st.sidebar:
    st.header("Patient sample features")
    inputs = {}
    for col in feature_names:
        col_stats = stats[col]
        default_val = float(col_stats["mean"])
        min_val = float(col_stats["min"])
        max_val = float(col_stats["max"])
        inputs[col] = st.number_input(
            col, min_value=min_val, max_value=max_val,
            value=min(max(default_val, min_val), max_val),
            step=max((max_val - min_val) / 100, 0.000001),
            format="%.6f"
        )

if st.button("Predict", type="primary"):
    input_df = pd.DataFrame([[inputs[c] for c in feature_names]], columns=feature_names)
    valid = np.isfinite(input_df.to_numpy()).all()
    if not valid:
        st.error("Please enter valid numeric values in every feature.")
    else:
        prediction = int(model.predict(input_df)[0])
        label = "Malignant" if prediction == 1 else "Benign"
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_df)[0]
            class_order = list(model.classes_)
            confidence = float(probabilities[class_order.index(prediction)]) * 100
            st.metric("Prediction", label, f"Confidence: {confidence:.2f}%")
        else:
            st.metric("Prediction", label)

st.subheader("Model comparison")
comparison = pd.DataFrame(metrics).sort_values("Accuracy", ascending=False)
comparison["Accuracy"] = comparison["Accuracy"].map(lambda x: f"{x:.2%}")
st.dataframe(comparison, hide_index=True, use_container_width=True)

st.subheader("Predict multiple samples from a CSV")
st.write("Upload a CSV containing the same 30 feature columns. The app will add a prediction and confidence column.")
uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
if uploaded is not None:
    try:
        batch = pd.read_csv(uploaded)
        missing = [c for c in feature_names if c not in batch.columns]
        if missing:
            st.error("CSV is missing these required columns: " + ", ".join(missing))
        else:
            X_batch = batch[feature_names].apply(pd.to_numeric, errors="coerce")
            if X_batch.isna().any().any() or not np.isfinite(X_batch.to_numpy()).all():
                st.error("The required feature columns must contain valid numbers with no empty cells.")
            else:
                preds = model.predict(X_batch)
                batch["Prediction"] = ["Malignant" if int(p) == 1 else "Benign" for p in preds]
                if hasattr(model, "predict_proba"):
                    batch["Confidence (%)"] = model.predict_proba(X_batch).max(axis=1) * 100
                st.dataframe(batch.head(20), use_container_width=True)
                st.download_button(
                    "Download predictions as CSV",
                    data=batch.to_csv(index=False).encode("utf-8"),
                    file_name="breast_cancer_predictions.csv",
                    mime="text/csv"
                )
    except Exception as exc:
        st.error(f"Could not read this CSV: {exc}")
