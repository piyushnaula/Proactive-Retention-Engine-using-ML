# Proactive Retention Engine using ML

> Predict customer churn before it happens — with SHAP explanations and real business ROI simulation.

**Dataset:** [Telco Customer Churn – Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

---

## Project Structure

```
proactive-retention-engine/
│
├── evaluate.ipynb        # Full training pipeline
├── evaluate.py           # Helper functions used by app.py
│                         #   assign_risk_tier()  — High/Medium/Low risk
│                         #   top_churn_drivers() — SHAP feature table
├── business_impact.py    # ROI simulation logic used by app.py
│                         #   simulate_roi() — revenue saved vs campaign cost
├── app.py                # Streamlit Application (4 tabs)
├── requirements.txt
│
├── data/                 # Raw Dataset
├── models/               # Auto-created — holds .pkl + .keras files
└── plots/                # Auto-created — holds generated charts
```
---

## Models Trained

| Model | ROC-AUC | Notes |
|---|---|---|
| Logistic Regression | ~0.839 | Baseline, fast |
| Random Forest | ~0.823 | Ensemble of 200 trees |
| **XGBoost** ✅ | **~0.836** | Best performer — used in tabular data |
| TensorFlow MLP | ~0.831 | 256→128→64 with BatchNorm + Dropout |

---

## Key Techniques

| Technique | What it does |
|---|---|
| **SMOTE** | Generates synthetic churner samples to fix class imbalance (~26% churn) |
| **Threshold Tuning** | Finds optimal probability cutoff on precision-recall curve to maximise F1 |
| **SHAP** | Explains each prediction — which features push churn probability up or down |
| **Risk Tiers** | High (≥65%) / Medium (35–65%) / Low (<35%) — each with a retention action |
| **ROI Simulation** | CLV × recall × success rate − campaign cost = net savings |


**Tech Stack:** `Python · XGBoost · TensorFlow · SHAP · SMOTE · Scikit-learn · Pandas · NumPy · Streamlit · Plotly`