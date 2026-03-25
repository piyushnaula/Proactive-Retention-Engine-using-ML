"""
evaluate.py
- assign_risk_tier(prob) → dict with tier, color, action
- top_churn_drivers(shap_vals, feature_names, top_n) → DataFrame
"""

import numpy as np
import pandas as pd

# High   : prob >= 0.65
# Medium : prob >= 0.35 and < 0.65
# Low    : prob <  0.35

RISK_TIERS = [
    {
        "tier"   : "High",
        "min"    : 0.65,
        "max"    : 1.01,
        "color"  : "#e74c3c",
        "action" : (
            "High churn risk detected."
            "Call this customer immediately with a personalised discount offer."
            "Assign to a retention specialist within 24 hours."
        ),
    },
    {
        "tier"   : "Medium",
        "min"    : 0.35,
        "max"    : 0.65,
        "color"  : "#f39c12",
        "action" : (
            "Moderate churn risk."
            "Send a loyalty reward email within 48 hours. "
            "Consider offering a plan upgrade or added benefit."
        ),
    },
    {
        "tier"   : "Low",
        "min"    : 0.0,
        "max"    : 0.35,
        "color"  : "#27ae60",
        "action" : (
            "Low churn risk."
            "Include in standard monthly newsletter."
            "Monitor for sudden behaviour changes."
        ),
    },
]


def assign_risk_tier(prob):
    for tier_info in RISK_TIERS:
        if tier_info["min"] <= prob < tier_info["max"]:
            return tier_info
    return RISK_TIERS[2]

def top_churn_drivers(shap_values,feature_names,top_n= 8,):
    pairs = list(zip(feature_names, shap_values))
    pairs.sort(key=lambda x: abs(x[1]), reverse=True)
    top = pairs[:top_n]

    df = pd.DataFrame(top, columns=["Feature", "SHAP Value"])
    df["SHAP Value"] = df["SHAP Value"].round(4)
    return df