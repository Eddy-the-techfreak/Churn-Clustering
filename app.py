import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Churn Behavioral Clustering Demo", layout="wide")

st.title("Customer Churn Behavioral Clustering Dashboard")
st.markdown(
    """
This app lets you **test the unsupervised clustering model** built in the
notebook:

- Load the saved preprocessing + K-Means pipeline
- Explore cluster distributions and churn rates
- Score new synthetic or uploaded customer records
    """
)

# ---------------------------------------------------------------------------
# Locate artifacts
# ---------------------------------------------------------------------------
DEFAULT_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = st.text_input(
    "Base directory (where notebook outputs live)", DEFAULT_BASE_DIR
)
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

pipeline_path = os.path.join(OUTPUT_DIR, "churn_clustering_pipeline.joblib")
train_clustered_path = os.path.join(OUTPUT_DIR, "train_clustered.csv")
test_clustered_path = os.path.join(OUTPUT_DIR, "test_clustered.csv")

st.write("**Using output directory:**", OUTPUT_DIR)

if not os.path.exists(pipeline_path):
    st.error(
        f"Pipeline file not found at {pipeline_path}.\n"
        "Run the churn notebook through section 12 first to generate artifacts."
    )
    st.stop()

# Load artifacts
pipeline = joblib.load(pipeline_path)

train_df = (
    pd.read_csv(train_clustered_path) if os.path.exists(train_clustered_path) else None
)
test_df = (
    pd.read_csv(test_clustered_path) if os.path.exists(test_clustered_path) else None
)

# Detect feature columns from pipeline
preprocess = pipeline.named_steps.get("preprocess")
if preprocess is None:
    st.error("Could not find 'preprocess' step in pipeline.")
    st.stop()

numeric_features = preprocess.transformers_[0][2]
cat_features = preprocess.transformers_[1][2]

# ---------------------------------------------------------------------------
# Sidebar: mode selection
# ---------------------------------------------------------------------------
mode = st.sidebar.radio(
    "Select mode",
    ("Overview", "Score single customer", "Score uploaded CSV"),
)

# ---------------------------------------------------------------------------
# Overview mode
# ---------------------------------------------------------------------------
if mode == "Overview":
    st.header("Cluster Overview")

    if train_df is None or "cluster" not in train_df.columns:
        st.warning("Train clustered CSV not found or missing 'cluster' column.")
    else:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Train cluster counts")
            counts = train_df["cluster"].value_counts().sort_index()
            st.bar_chart(counts)

        with col2:
            st.subheader("Train cluster proportions")
            props = train_df["cluster"].value_counts(normalize=True).sort_index()
            st.bar_chart(props)

        # Optional churn if available
        if "Churn" in train_df.columns:
            st.subheader("Churn rate by cluster (train)")
            churn_numeric = (train_df["Churn"] == "Yes").astype(int)
            churn_by_cluster = (
                pd.DataFrame({"cluster": train_df["cluster"], "churn": churn_numeric})
                .groupby("cluster")["churn"]
                .mean()
            )
            st.bar_chart(churn_by_cluster)

    if test_df is not None and "cluster" in test_df.columns:
        st.subheader("Test cluster proportions")
        test_props = test_df["cluster"].value_counts(normalize=True).sort_index()
        st.bar_chart(test_props)

# ---------------------------------------------------------------------------
# Helper: score a DataFrame of raw behavior features
# ---------------------------------------------------------------------------


def score_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the fitted pipeline to a raw feature DataFrame and append cluster."""
    clusters = pipeline.predict(df)
    out = df.copy()
    out["cluster"] = clusters
    return out


# ---------------------------------------------------------------------------
# Score a single customer
# ---------------------------------------------------------------------------
if mode == "Score single customer":
    st.header("Score a Single Customer")

    with st.form("single_customer_form"):
        st.markdown("### Usage / Minutes")
        total_day_minutes = st.number_input(
            "Total day minutes", min_value=0.0, value=200.0
        )
        total_eve_minutes = st.number_input(
            "Total eve minutes", min_value=0.0, value=150.0
        )
        total_night_minutes = st.number_input(
            "Total night minutes", min_value=0.0, value=150.0
        )
        total_intl_minutes = st.number_input(
            "Total intl minutes", min_value=0.0, value=10.0
        )

        st.markdown("### Contract / Plan")
        international_plan = st.selectbox("International plan", ["no", "yes"])
        voice_mail_plan = st.selectbox("Voice mail plan", ["no", "yes"])
        account_length = st.number_input(
            "Account length (days)", min_value=1, value=100
        )
        customer_service_calls = st.number_input(
            "Customer service calls", min_value=0, max_value=20, value=1
        )

        submitted = st.form_submit_button("Score customer")

    if submitted:
        # Build base row with all raw behavioral features the model expects
        data = {
            "Total day minutes": [total_day_minutes],
            "Total eve minutes": [total_eve_minutes],
            "Total night minutes": [total_night_minutes],
            "Total intl minutes": [total_intl_minutes],
            "Account length": [account_length],
            "Customer service calls": [customer_service_calls],
        }

        # Add simple defaults for features not in the form but required by the model
        # You can later expose these in the UI if you want more control.
        data.setdefault("Number vmail messages", [0])
        data.setdefault("Total day calls", [100])
        data.setdefault(
            "Total day charge", [total_day_minutes * 0.17]
        )  # same rate as BigML schema
        data.setdefault("Total eve calls", [100])
        data.setdefault("Total eve charge", [total_eve_minutes * 0.085])
        data.setdefault("Total night calls", [100])
        data.setdefault("Total night charge", [total_night_minutes * 0.045])
        data.setdefault("Total intl calls", [10])
        data.setdefault("Total intl charge", [total_intl_minutes * 0.27])

        # Categorical / location defaults (or expose in UI if you prefer)
        data.setdefault("International plan", [international_plan])
        data.setdefault("Voice mail plan", [voice_mail_plan])
        data.setdefault("Area code", [415])  # example default
        data.setdefault("State", ["CA"])  # example default

        df_single = pd.DataFrame(data)

        # Recreate engineered features in the same way as the notebook
        df_single["total_minutes"] = (
            df_single["Total day minutes"]
            + df_single["Total eve minutes"]
            + df_single["Total night minutes"]
            + df_single["Total intl minutes"]
        )

        eps = 1e-6
        df_single["intl_ratio"] = df_single["Total intl minutes"] / (
            df_single["total_minutes"] + eps
        )

        # For flags, we don't have access to the train thresholds here, so we can
        # approximate or set to 0; the pipeline won't fail as long as columns exist.
        df_single["is_heavy_user"] = 0
        df_single["is_frequent_support_user"] = 0

        # Now score
        scored = score_dataframe(df_single)
        st.subheader("Predicted cluster")
        st.write(int(scored.loc[0, "cluster"]))
        st.json(scored.iloc[0].to_dict())

# ---------------------------------------------------------------------------
# Score an uploaded CSV
# ---------------------------------------------------------------------------
if mode == "Score uploaded CSV":
    st.header("Score an Uploaded CSV")

    st.markdown(
        """Upload a CSV with the same **behavioral columns** used in training
        (e.g. `Total day minutes`, `Total eve minutes`, `Total night minutes`,
        `Total intl minutes`, `Account length`, `International plan`,
        `Voice mail plan`, `Customer service calls`, etc.)."""
    )

    file = st.file_uploader("Upload CSV", type=["csv"])

    if file is not None:
        df_in = pd.read_csv(file)
        st.write("Input shape:", df_in.shape)
        st.dataframe(df_in.head())

        try:
            scored_df = score_dataframe(df_in)
        except Exception as e:
            st.error(f"Error scoring data: {e}")
        else:
            st.subheader("Scored data (preview)")
            st.dataframe(scored_df.head())

            csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download scored CSV",
                data=csv_bytes,
                file_name="scored_customers_with_clusters.csv",
                mime="text/csv",
            )
