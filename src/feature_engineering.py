import numpy as np
import pandas as pd

def engineer_features(df):
    """
    Creates new financial features to enhance credit risk modeling.
    """
    df_feat = df.copy()
    
    # 1. Credit Utilization Percentage
    df_feat["Credit_Utilization_Percentage"] = df_feat["Credit_Card_Utilization"] * 100
    
    # 2. Debt Income Ratio
    df_feat["Debt_Income_Ratio"] = df_feat["Debt"] / (df_feat["Annual_Income"] + 1e-5)
    
    # 3. Monthly Savings
    df_feat["Monthly_Savings"] = df_feat["Savings"] / 12.0
    
    # 4. Total Monthly Liability
    # Assume 3% of existing debt is paid monthly as minimum, plus monthly payment of the proposed loan
    df_feat["Total_Monthly_Liability"] = (df_feat["Debt"] * 0.03) + (df_feat["Loan_Amount"] / df_feat["Loan_Term"])
    
    # 5. Disposable Income
    df_feat["Disposable_Income"] = df_feat["Monthly_Income"] - df_feat["Monthly_Expenses"] - df_feat["Total_Monthly_Liability"]
    
    # 6. Financial Stability Score (0 to 100 scale)
    # Higher score = more stable
    # Components: Age (20%), Savings-to-Income ratio (40%), Credit history length (40%)
    savings_ratio = df_feat["Savings"] / (df_feat["Annual_Income"] + 1000)
    stability_raw = (
        (df_feat["Age"] / 75.0) * 20 + 
        np.clip(savings_ratio * 2.0, 0, 1) * 40 + 
        np.clip(df_feat["Credit_History_Length"] / 30.0, 0, 1) * 40
    )
    df_feat["Financial_Stability_Score"] = np.clip(stability_raw, 0, 100)
    
    # 7. Payment Reliability Index (0 to 100 scale)
    # Higher score = more reliable
    # Deducts heavily for defaults and late payments
    reliability = (
        (df_feat["Payment_History_Score"] - 300) / 550.0 * 100 -
        (df_feat["Previous_Defaults"] * 30) -
        (df_feat["Late_Payments"] * 5)
    )
    df_feat["Payment_Reliability_Index"] = np.clip(reliability, 0, 100)
    
    # 8. Credit Risk Score (0 to 100 scale)
    # Higher score = riskier customer
    # Components: Credit utilization (30%), Debt-to-income (30%), Defaults (25%), Late payments (15%)
    risk_score = (
        df_feat["Credit_Card_Utilization"] * 30 +
        np.clip(df_feat["Debt_to_Income_Ratio"] * 2.0, 0, 1) * 30 +
        np.clip(df_feat["Previous_Defaults"] / 3.0, 0, 1) * 25 +
        np.clip(df_feat["Late_Payments"] / 12.0, 0, 1) * 15
    )
    df_feat["Credit_Risk_Score"] = np.clip(risk_score * 100 / 100, 0, 100)
    
    # 9. Loan Burden
    df_feat["Loan_Burden"] = df_feat["Loan_Amount"] / (df_feat["Annual_Income"] + 1e-5)
    
    return df_feat
