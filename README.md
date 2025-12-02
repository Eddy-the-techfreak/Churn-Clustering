# Churn-Behavioural-Clustering
## Customer Churn Behavioral Clustering

This project performs **unsupervised behavioral clustering** on a telecom churn dataset (BigML churn 80/20 split) and exposes the results through a **Streamlit dashboard**.

You get:
- A Jupyter/Colab notebook to build and interpret customer segments.
- A saved preprocessing + KMeans pipeline.
- A Streamlit app to explore clusters and score new customers.

---

## 1. Project Structure

- `churn_behavioral_clustering.ipynb` – main analysis notebook (Colab‑ready).
- `churn-bigml-80.csv` – 80% training data.
- `churn-bigml-20.csv` – 20% test data.
- `outputs/` – generated artifacts (created by the notebook):
  - `train_clustered.csv`, `test_clustered.csv`
  - `train_engineered_with_clusters.csv`, `test_engineered_with_clusters.csv`
  - `churn_clustering_pipeline.joblib` (preprocess + KMeans pipeline)
- `app.py` (or `streamlit_app.py`) – Streamlit dashboard for testing the model.
- `requirements.txt` – Python dependencies.

---

## 2. Environment Setup

From the `Clustering/` folder, create and activate a virtual environment (optional but recommended), then install dependencies:

```bash
cd /home/temi/Documents/DSP/Clustering

python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

---

## 3. Running the Notebook Locally (VS Code / Jupyter)

1. Open `churn_behavioral_clustering.ipynb` in VS Code or Jupyter.
2. Make sure the working directory contains:
	- `churn-bigml-80.csv`
	- `churn-bigml-20.csv`
3. Run all cells from top to bottom (Sections 1–12).
4. After execution, the notebook will create the `outputs/` folder containing:
	- Clustered train/test CSVs.
	- Engineered feature CSVs.
	- `churn_clustering_pipeline.joblib` used by the Streamlit app.

These artifacts are required before you can use the dashboard.

---

## 4. Running the Notebook

1. Run all cells (Sections 1–12). The `outputs/` directory will be created inside `BASE_DIR` in your Drive.
---

## 5. Using the Streamlit Dashboard

The dashboard loads the saved pipeline and clustered data from `outputs/` and lets you:

- Inspect cluster counts and proportions.
- See churn rate by cluster (from the labeled data).
- Score a single customer via a form.
- Score a whole CSV of customers.

### 5.1 Start the app

From the `Clustering/` directory (after running the notebook so `outputs/` exists):

```bash
streamlit run app.py
# or, if you created streamlit_app.py instead:
# streamlit run streamlit_app.py
```

Streamlit will open a local URL (usually http://localhost:8501) in your browser.

### 5.2 Dashboard Modes

**Overview**
- Shows train cluster counts and proportions.
- If `Churn` is present, displays churn rate by cluster.
- Optionally shows test cluster proportions.

**Score single customer**
- Fill in usage (minutes), account length, plans, and customer‑service calls.
- The app builds a feature row, applies the same preprocessing as the notebook, and predicts a `cluster`.
- Use the cluster ID together with the notebook’s persona descriptions to interpret the customer.

**Score uploaded CSV**
- Upload a CSV with the same behavioral columns used to train the model.
- The app returns a preview with a `cluster` column and allows you to download the scored CSV.

---

## 6. Interpreting Clusters

Use the tables and plots from Sections 8–11 of the notebook plus the dashboard to map cluster IDs to business personas, for example:

- **Cluster 0** – High‑value stable customers: high total minutes, long account length, low churn rate.
- **Cluster 1** – Price‑sensitive customers: medium usage, higher churn, frequent customer‑service calls.
- **Cluster 2** – At‑risk heavy users: very high usage and support calls, high churn.
- **Cluster 3** – Low‑engagement casual users: low usage, short account length.

Exact interpretations may differ based on your metrics; always check the summary statistics and churn rates per cluster.

---
