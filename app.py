import streamlit as st
import joblib
import numpy as np
import pandas as pd
import os
import plotly.graph_objects as go
from Evaluate import assign_risk_tier, top_churn_drivers
from business_impact import simulate_roi

st.set_page_config(
    page_title="Proactive Retention Engine",
    layout="wide",
    initial_sidebar_state="collapsed",
)

@st.cache_resource
def load_artefacts():
    model = joblib.load("models/xgb_churn_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    feature_names = joblib.load("models/feature_names.pkl")
    threshold = joblib.load("models/threshold.pkl")
    explainer = joblib.load("models/explainer.pkl")
    return model, scaler, feature_names, threshold, explainer

model, scaler, feature_names, threshold, explainer = load_artefacts()

st.title("Proactive Retention Engine")
st.caption("Powered by: XGBoost · SHAP Explainability · Business ROI Simulation")
st.divider()

tab1, tab2, tab3, tab4 = st.tabs(
    ["Overview", "Predict Customer", "Analytics", "ROI Simulator"]
)

with tab1:
    st.subheader("What is this project?")
    st.markdown("""
    This Application is for a **machine learning system** that identifies customers
    who are likely to cancel their subscription — *before they actually do*.

    **Techniques used:**
    * **SMOTE oversampling:** Balances churn data so the model learns both classes.
    * **XGBoost classifier:** Best accuracy/speed balance for tabular data.
    * **Threshold tuning:** Maximizes F1 score.
    * **SHAP explainability:** Shows *why* a prediction was made.
    * **Risk tiering:** Groups customers into High / Medium / Low risk.
    * **ROI simulation:** Translates model predictions into real dollar savings.
    """)

    st.divider()
    st.subheader("Dataset Details")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", "7,043")
    c2.metric("Features", "21")
    c3.metric("Churn Rate", "~26%")
    c4.metric("Best Model", "XGBoost")

with tab2:
    st.subheader("Enter Customer Details")
    st.markdown("Fill in the fields below and click **Predict** to get a churn risk score.")

    col1, col2, col3 = st.columns(3)

    with col1:
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        monthly_charges = st.number_input("Monthly Charges ($)", 18.0, 120.0, 65.0, step=1.0)
        total_charges = st.number_input("Total Charges ($)", 0.0, 9000.0, float(monthly_charges * tenure), step=10.0)
        senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])

    with col2:
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        internet_svc = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

    with col3:
        phone_svc = st.selectbox("Phone Service", ["Yes", "No"])
        tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])

    encode_map = {
        "No": 0, "Yes": 1,
        "Month-to-month": 0, "One year": 1, "Two year": 2,
        "DSL": 0, "Fiber optic": 1, "No internet service": 2,
        "Bank transfer (automatic)": 0, "Credit card (automatic)": 1,
        "Electronic check": 2, "Mailed check": 3,
    }

    def enc(val):
        return encode_map.get(val, 0)

    raw_vector = {
        "SeniorCitizen":      1 if senior_citizen == "Yes" else 0,
        "tenure":             tenure,
        "MonthlyCharges":     monthly_charges,
        "TotalCharges":       total_charges,
        "gender":             0,
        "Partner":            0,
        "Dependents":         enc(dependents),
        "PhoneService":       enc(phone_svc),
        "MultipleLines":      0,
        "InternetService":    enc(internet_svc),
        "OnlineSecurity":     enc(online_security),
        "OnlineBackup":       0,
        "DeviceProtection":   0,
        "TechSupport":        enc(tech_support),
        "StreamingTV":        0,
        "StreamingMovies":    0,
        "Contract":           enc(contract),
        "PaperlessBilling":   enc(paperless),
        "PaymentMethod":      enc(payment_method),
    }

    if st.button("Predict Churn Risk", type="primary"):
        vec = np.array([[raw_vector.get(f, 0) for f in feature_names]], dtype=float)
        vec_scaled = scaler.transform(vec)
        
        prob  = float(model.predict_proba(vec_scaled)[0, 1])
        tier  = assign_risk_tier(prob)

        st.divider()
        st.subheader("Prediction Result")

        col_a, col_b = st.columns([1, 2])
        with col_a:
            color = tier.get("color", "#ffffff")
            st.metric(label="Churn Probability", value=f"{prob*100:.1f}%")
            st.markdown(f"**Risk Level:** {tier.get('tier', 'Unknown')}")

        with col_b:
            st.markdown("#### Recommended Action")
            st.info(tier.get("action", "No action specified."))

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={"suffix": "%", "font": {"size": 36}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar":  {"color": color},
                    "steps": [
                        {"range": [0, 35],  "color": "#1e3a1e"},
                        {"range": [35, 65], "color": "#3a2e00"},
                        {"range": [65, 100],"color": "#3a0000"},
                    ],
                    "threshold": {"line": {"color": "white", "width": 3}, "thickness": 0.8, "value": prob * 100},
                },
                title={"text": "Churn Risk Gauge"}
            ))
            fig.update_layout(height=280)
            st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.subheader("Global Model Analytics")
    
    plots = [
        ("plots/global_importance.png", "Mean |SHAP| Feature Importance"),
        ("plots/beeswarm.png", "SHAP Beeswarm - Feature Impact Direction"),
        ("plots/risk_distribution.png", "Customer Risk Distribution")
    ]
    
    for path, caption in plots:
        if os.path.exists(path):
            st.image(path, caption=caption)
        else:
            st.info(f"Plot '{caption}' not found at {path}.")

with tab4:
    st.subheader("Business ROI Simulator")
    st.markdown("Adjust the business parameters to see how much money the model saves.")

    col1, col2 = st.columns(2)
    with col1:
        avg_rev  = st.slider("Avg Monthly Revenue per Customer ($)", 20, 150, 65)
        avg_life = st.slider("Avg Customer Lifetime (months)", 6, 60, 24)
    with col2:
        ret_cost    = st.slider("Retention Campaign Cost per Customer ($)", 5, 100, 20)
        ret_success = st.slider("Retention Success Rate (%)", 5, 70, 40) / 100.0

    n_test = 1409
    churn_rate = 0.265
    n_churners = int(n_test * churn_rate)

    np.random.seed(42)
    y_true_sim = np.array([1]*n_churners + [0]*(n_test - n_churners))
    probs_sim  = np.where(y_true_sim == 1, np.random.beta(8, 2, n_test), np.random.beta(2, 8, n_test))
    preds_sim  = (probs_sim >= 0.42).astype(int)

    impact = simulate_roi(y_true_sim, preds_sim, probs_sim, avg_rev, avg_life, ret_cost, ret_success)

    c1, c2, c3 = st.columns(3)
    c1.metric("Revenue Saved",  f"${impact.get('revenue_saved', 0):,.0f}")
    c2.metric("Campaign Cost",  f"${impact.get('campaign_cost', 0):,.0f}")
    c3.metric("Net Savings",    f"${impact.get('net_savings', 0):,.0f}", delta=f"ROI: {impact.get('roi_percent', 0):.0f}%")

    fig = go.Figure(data=[
        go.Bar(name="No Model (Lost Revenue)", x=["Scenario"], y=[impact.get("revenue_lost_baseline", 0)], marker_color="#e74c3c"),
        go.Bar(name="Revenue Saved by Model", x=["Scenario"], y=[impact.get("revenue_saved", 0)], marker_color="#2ecc71"),
        go.Bar(name="Campaign Cost", x=["Scenario"], y=[impact.get("campaign_cost", 0)], marker_color="#f39c12"),
    ])
    fig.update_layout(barmode="group", title="Revenue Impact Comparison", height=380)
    st.plotly_chart(fig, use_container_width=True)