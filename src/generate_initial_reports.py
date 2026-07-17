import os
import sys
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report

# Align path
sys.path.append("src")
from predict import load_prediction_pipeline
from evaluate import (
    compute_metrics, plot_confusion_matrix_sns, plot_roc_curve_sns,
    plot_precision_recall_curve_sns, plot_feature_importance_sns, generate_pdf_report
)
from utils import load_pickle

def main():
    print("Generating initial performance reports and charts...")
    best_model, preprocessor_config = load_prediction_pipeline()
    if best_model is None or preprocessor_config is None:
        print("Error: Pretrained model files not found. Ensure training successfully completed.")
        return
        
    # Read processed test set
    X_test = pd.read_csv("data/processed/X_test.csv")
    y_test = pd.read_csv("data/processed/y_test.csv")["Creditworthy"].values
    
    # Predictions
    probs = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, "predict_proba") else np.zeros(len(y_test))
    preds = best_model.predict(X_test)
    
    best_model_name = best_model.__class__.__name__
    best_model_metrics = compute_metrics(y_test, preds, probs)
    class_rep = classification_report(y_test, preds, target_names=["Bad Credit", "Good Credit"])
    
    # Save visualizations
    os.makedirs("models", exist_ok=True)
    plot_confusion_matrix_sns(y_test, preds, "models/confusion_matrix.png")
    plot_roc_curve_sns(y_test, probs, "models/roc_curve.png")
    plot_precision_recall_curve_sns(y_test, probs, "models/pr_curve.png")
    
    # Feature Importance plotting
    feature_names = X_test.columns.tolist()
    plot_feature_importance_sns(best_model, feature_names, "models/feature_importance.png")
    
    # Load manifest comparison
    manifest = load_pickle("models/model_comparison_manifest.pkl")
    
    # Export PDF Report
    generate_pdf_report(
        manifest, 
        best_model_name, 
        best_model_metrics, 
        class_rep, 
        "models/confusion_matrix.png", 
        "models/feature_importance.png", 
        "models/evaluation_report.pdf"
    )
    
    print("Evaluation report PDF and visual assets generated successfully in models/")

if __name__ == "__main__":
    main()
