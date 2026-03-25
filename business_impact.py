"""
ROI simulation logic

CLV = avg_monthly_revenue × avg_lifetime_months
Revenue saved = TP × CLV × retention_success_rate
Campaign cost = (TP + FP) × retention_cost_per_customer
Net savings = revenue_saved − campaign_cost
ROI % = (net_savings / campaign_cost) × 100
"""

import numpy as np

def simulate_roi(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    avg_monthly_revenue: float,
    avg_lifetime_months: int,
    retention_cost: float,
    retention_success_rate: float,
) -> dict:
    """
    Simulate the business ROI of the churn model.

    Args:
        y_true                : Actual churn labels (0 or 1)
        y_pred                : Model predictions (0 or 1)
        y_proba               : Churn probabilities (0.0 → 1.0)
        avg_monthly_revenue   : Average monthly revenue per customer ($)
        avg_lifetime_months   : Average customer lifetime in months
        retention_cost        : Cost to contact one customer in a campaign ($)
        retention_success_rate: Fraction of contacted churners who stay (0.0 → 1.0)

    Returns:
        dict with keys:
            clv                   - Customer Lifetime Value ($)
            tp                    - True Positives (churners caught)
            fp                    - False Positives (non-churners contacted)
            fn                    - False Negatives (churners missed)
            revenue_lost_baseline - Revenue lost if no model is used ($)
            revenue_saved         - Revenue saved by using the model ($)
            campaign_cost         - Total campaign spend ($)
            net_savings           - Net benefit after campaign cost ($)
            roi_percent           - ROI as a percentage
            precision             - Model precision on this simulation
            recall                - Model recall on this simulation
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Confusion matrix counts
    tp = int(((y_pred == 1) & (y_true == 1)).sum())   # caught churners
    fp = int(((y_pred == 1) & (y_true == 0)).sum())   # false alarms
    fn = int(((y_pred == 0) & (y_true == 1)).sum())   # missed churners
    tn = int(((y_pred == 0) & (y_true == 0)).sum())   # correct non-churners

    # Customer Lifetime Value
    clv = avg_monthly_revenue * avg_lifetime_months

    # Without the model — every churner is lost
    total_churners = int(y_true.sum())
    revenue_lost_baseline = total_churners * clv

    # With the model — we save a fraction of caught churners
    revenue_saved = tp * clv * retention_success_rate

    # Campaign cost — we contact everyone the model flagged (TP + FP)
    contacts = tp + fp
    campaign_cost = contacts * retention_cost

    # Net benefit
    net_savings = revenue_saved - campaign_cost

    # ROI — avoid division by zero if campaign cost is somehow 0
    roi_percent = (net_savings / campaign_cost * 100) if campaign_cost > 0 else 0.0

    # Model quality metrics
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return {
        "clv"                  : round(clv, 2),
        "tp"                   : tp,
        "fp"                   : fp,
        "fn"                   : fn,
        "tn"                   : tn,
        "total_churners"       : total_churners,
        "contacts"             : contacts,
        "revenue_lost_baseline": round(revenue_lost_baseline, 2),
        "revenue_saved"        : round(revenue_saved, 2),
        "campaign_cost"        : round(campaign_cost, 2),
        "net_savings"          : round(net_savings, 2),
        "roi_percent"          : round(roi_percent, 1),
        "precision"            : round(precision, 4),
        "recall"               : round(recall, 4),
    }