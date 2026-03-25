"""
evaluate.py
────────────
Helper functions used by app.py (Streamlit dashboard).

These are extracted from evaluate.ipynb so that app.py
can import them cleanly without running the full notebook.

Functions exported:
  - assign_risk_tier(prob)           → dict with tier, color, action
  - top_churn_drivers(shap_vals, feature_names, top_n) → DataFrame
"""

import numpy as np
import pandas as pd


# ── Risk tier thresholds (must match evaluate.ipynb Cell 52) ───────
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
            "🚨 High churn risk detected. "
            "Call this customer immediately with a personalised discount offer. "
            "Assign to a retention specialist within 24 hours."
        ),
    },
    {
        "tier"   : "Medium",
        "min"    : 0.35,
        "max"    : 0.65,
        "color"  : "#f39c12",
        "action" : (
            "⚠️ Moderate churn risk. "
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
            "✅ Low churn risk. "
            "Include in standard monthly newsletter. "
            "Monitor for sudden behaviour changes."
        ),
    },
]


def assign_risk_tier(prob: float) -> dict:
    """
    Given a churn probability (0.0 → 1.0), return the matching
    risk tier dict:  { tier, color, action }

    Thresholds match evaluate.ipynb Cell 52.

    Example:
        t = assign_risk_tier(0.72)
        print(t["tier"])    # "High"
        print(t["color"])   # "#e74c3c"
        print(t["action"])  # "Call immediately …"
    """
    for tier_info in RISK_TIERS:
        if tier_info["min"] <= prob < tier_info["max"]:
            return tier_info
    # Fallback — should never happen but keeps app safe
    return RISK_TIERS[2]


def top_churn_drivers(
    shap_values: np.ndarray,
    feature_names: list,
    top_n: int = 8,
) -> pd.DataFrame:
    """
    Return a DataFrame of the top N features driving this prediction.

    Matches the logic in evaluate.ipynb Cell 50.

    Args:
        shap_values   : 1-D array of SHAP values for one customer
        feature_names : list of feature name strings (same order as model)
        top_n         : how many top features to return (default 8)

    Returns:
        DataFrame with columns:  Feature | SHAP Value
        Sorted by |SHAP Value| descending (biggest impact first).
    """
    pairs = list(zip(feature_names, shap_values))
    pairs.sort(key=lambda x: abs(x[1]), reverse=True)
    top = pairs[:top_n]

    df = pd.DataFrame(top, columns=["Feature", "SHAP Value"])
    df["SHAP Value"] = df["SHAP Value"].round(4)
    return df