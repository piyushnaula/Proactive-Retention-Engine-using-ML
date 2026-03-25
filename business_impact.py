"""
ROI simulation logic

CLV = avg_monthly_revenue × avg_lifetime_months
Revenue saved = TP × CLV × retention_success_rate
Campaign cost = (TP + FP) × retention_cost_per_customer
Net savings = revenue_saved − campaign_cost
ROI % = (net_savings / campaign_cost) × 100
"""

import numpy as np

def simulate_roi(y_true: np.ndarray,y_pred: np.ndarray,y_proba: np.ndarray,avg_monthly_revenue: float,avg_lifetime_months: int,retention_cost: float,retention_success_rate):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())   
    fp = int(((y_pred == 1) & (y_true == 0)).sum())   
    fn = int(((y_pred == 0) & (y_true == 1)).sum())   
    tn = int(((y_pred == 0) & (y_true == 0)).sum())  

    clv = avg_monthly_revenue * avg_lifetime_months
    total_churners = int(y_true.sum())
    revenue_lost_baseline = total_churners * clv
    revenue_saved = tp * clv * retention_success_rate
    contacts = tp + fp
    campaign_cost = contacts * retention_cost
    net_savings = revenue_saved - campaign_cost
    roi_percent = (net_savings / campaign_cost * 100) if campaign_cost > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return {"clv": round(clv, 2),"tp": tp,"fp": fp,"fn": fn,"tn": tn,"total_churners": total_churners,"contacts": contacts,"revenue_lost_baseline": round(revenue_lost_baseline, 2),"revenue_saved": round(revenue_saved, 2),"campaign_cost": round(campaign_cost, 2),"net_savings": round(net_savings, 2),"roi_percent": round(roi_percent, 1),"precision": round(precision, 4),"recall": round(recall, 4),}