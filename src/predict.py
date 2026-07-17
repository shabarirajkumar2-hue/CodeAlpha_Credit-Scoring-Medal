import os
import joblib
import pandas as pd
import numpy as np
import shap

from preprocessing import preprocess_pipeline
from feature_engineering import engineer_features
from utils import load_pickle

def load_prediction_pipeline():
    """
    Loads the trained best model and the preprocessing configuration.
    """
    try:
        best_model = load_pickle("models/best_model.pkl")
        preprocessor_config = load_pickle("models/preprocessor_config.pkl")
        return best_model, preprocessor_config
    except Exception as e:
        print(f"Error loading pipeline: {e}")
        return None, None

def get_risk_level(prob_good):
    """
    Categorizes the risk level based on the probability of 'Good Credit'.
    """
    if prob_good >= 0.85:
        return "Low Risk"
    elif prob_good >= 0.50:
        return "Medium Risk"
    else:
        return "High Risk"

def get_recommended_action(risk_level):
    """
    Returns underwriting recommendations based on the risk level.
    """
    if risk_level == "Low Risk":
        return "Approve instantly. Premium interest rate terms eligible."
    elif risk_level == "Medium Risk":
        return "Approve with conditions. Require collateral, co-signer, or manual review of bank statements."
    else:
        return "Decline application. High risk of default based on profile."

def predict_single(input_data, model, preprocessor_config):
    """
    Runs prediction for a single customer profile dict.
    Returns prediction details including confidence, risk levels, and SHAP analysis.
    """
    # 1. Convert input dictionary to DataFrame
    df_raw = pd.DataFrame([input_data])
    
    # 2. Engineer features
    df_engineered = engineer_features(df_raw)
    
    # 3. Extract columns from configuration
    scaler = preprocessor_config["scaler"]
    encoder = preprocessor_config["encoder"]
    num_imputer = preprocessor_config["num_imputer"]
    cat_imputer = preprocessor_config["cat_imputer"]
    outlier_bounds = preprocessor_config["outlier_bounds"]
    
    # 4. Transform data
    X_processed, _, _, _, _, _, _, _, _ = preprocess_pipeline(
        df_engineered,
        is_training=False,
        scaler=scaler,
        encoder=encoder,
        num_imputer=num_imputer,
        cat_imputer=cat_imputer,
        outlier_bounds=outlier_bounds
    )
    
    # 5. Predict probabilities
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_processed)[0]
        prob_good = probs[1]
        confidence = prob_good if prob_good >= 0.5 else (1.0 - prob_good)
    else:
        # Fallback if model doesn't have predict_proba
        pred = model.predict(X_processed)[0]
        prob_good = 1.0 if pred == 1 else 0.0
        confidence = 1.0
        
    pred_class = "Good Credit" if prob_good >= 0.5 else "Bad Credit"
    risk_lvl = get_risk_level(prob_good)
    recommendation = get_recommended_action(risk_lvl)
    
    # 6. SHAP local explainability
    shap_explanation = {}
    try:
        # Load a small background dataset for SHAP if available
        background_path = "data/processed/X_train.csv"
        if os.path.exists(background_path):
            X_train = pd.read_csv(background_path)
            # Use a subset of training data as background
            bg_data = X_train.sample(n=min(100, len(X_train)), random_state=42)
        else:
            bg_data = X_processed # fallback to single point
            
        # Initialize Explainer
        explainer = shap.Explainer(model, bg_data)
        shap_values = explainer(X_processed)
        
        # Extract SHAP contributions for the single row
        row_shap = shap_values.values[0]
        feature_names = X_processed.columns.tolist()
        
        # Pair feature names with their SHAP values
        contributions = list(zip(feature_names, row_shap))
        
        # Sort contributions: positive SHAP means pushing towards "Good Credit" (Class 1)
        # Negative SHAP means pushing towards "Bad Credit" (Class 0)
        contributions = sorted(contributions, key=lambda x: x[1], reverse=True)
        
        # Translate encoded feature names back to readable descriptions where possible
        def make_readable(feat_name):
            # E.g. "Gender_Female" -> "Gender: Female"
            # E.g. "Age" -> "Age"
            for col in preprocessor_config["categorical_cols"]:
                if feat_name.startswith(col + "_"):
                    val = feat_name.split(col + "_")[1]
                    return f"{col.replace('_', ' ')} is {val}"
            return feat_name.replace("_", " ")

        positive_drivers = [make_readable(f) for f, val in contributions if val > 0.01][:4]
        negative_drivers = [make_readable(f) for f, val in contributions if val < -0.01][-4:]
        negative_drivers.reverse() # Sort worst contributors first
        
        shap_explanation = {
            "positive_drivers": positive_drivers if len(positive_drivers) > 0 else ["Stable income and low debt load"],
            "negative_drivers": negative_drivers if len(negative_drivers) > 0 else ["None detected"]
        }
    except Exception as e:
        print(f"SHAP explanation skipped: {e}")
        # Rule-based fallback explanations if SHAP fails or isn't installed
        pos = []
        neg = []
        if input_data.get("Payment_History_Score", 600) > 720:
            pos.append("Excellent payment history score")
        if input_data.get("Previous_Defaults", 0) == 0:
            pos.append("Zero previous defaults")
        if input_data.get("Debt_to_Income_Ratio", 0.5) < 0.35:
            pos.append("Low debt-to-income ratio")
        if input_data.get("Savings", 0) > 20000:
            pos.append("Solid savings reserve")
            
        if input_data.get("Previous_Defaults", 0) > 0:
            neg.append("Has historical defaults")
        if input_data.get("Late_Payments", 0) > 2:
            neg.append("Frequent late payments")
        if input_data.get("Credit_Card_Utilization", 0.5) > 0.75:
            neg.append("Very high credit card utilization")
        if input_data.get("Debt_to_Income_Ratio", 0.5) > 0.6:
            neg.append("High debt relative to income")
            
        shap_explanation = {
            "positive_drivers": pos if pos else ["Average profile parameters"],
            "negative_drivers": neg if neg else ["None detected"]
        }
        
    return {
        "prediction": pred_class,
        "probability_good": float(prob_good),
        "confidence": float(confidence),
        "risk_level": risk_lvl,
        "recommendation": recommendation,
        "reasons": shap_explanation
    }

def predict_batch(df_raw, model, preprocessor_config):
    """
    Predicts creditworthiness for a batch dataframe.
    Returns the dataframe with prediction, confidence, and risk level appended.
    """
    df_out = df_raw.copy()
    
    # Preprocess
    df_engineered = engineer_features(df_out)
    
    scaler = preprocessor_config["scaler"]
    encoder = preprocessor_config["encoder"]
    num_imputer = preprocessor_config["num_imputer"]
    cat_imputer = preprocessor_config["cat_imputer"]
    outlier_bounds = preprocessor_config["outlier_bounds"]
    
    X_processed, _, _, _, _, _, _, _, _ = preprocess_pipeline(
        df_engineered,
        is_training=False,
        scaler=scaler,
        encoder=encoder,
        num_imputer=num_imputer,
        cat_imputer=cat_imputer,
        outlier_bounds=outlier_bounds
    )
    
    # Predict probabilities
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_processed)
        prob_good = probs[:, 1]
    else:
        preds = model.predict(X_processed)
        prob_good = np.where(preds == 1, 1.0, 0.0)
        
    predictions = np.where(prob_good >= 0.5, "Good Credit", "Bad Credit")
    confidences = np.where(prob_good >= 0.5, prob_good, 1.0 - prob_good)
    
    risk_levels = []
    for p in prob_good:
        risk_levels.append(get_risk_level(p))
        
    df_out["Creditworthy_Prediction"] = predictions
    df_out["Confidence"] = np.round(confidences * 100, 2)
    df_out["Risk_Level"] = risk_levels
    
    return df_out
