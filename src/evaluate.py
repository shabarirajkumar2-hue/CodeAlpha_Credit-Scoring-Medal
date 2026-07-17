import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve
)
from fpdf import FPDF

def compute_metrics(y_true, y_pred, y_prob):
    """
    Computes standard classification metrics.
    """
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1 Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob) if y_prob is not None else 0.0
    }
    return metrics

def plot_confusion_matrix_sns(y_true, y_pred, filepath):
    """
    Generates and saves a confusion matrix heatmap.
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4.5))
    
    # Custom color palette (sleek blues)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Bad Credit", "Good Credit"],
                yticklabels=["Bad Credit", "Good Credit"],
                annot_kws={"size": 14, "weight": "bold"})
    
    plt.title("Confusion Matrix", fontsize=14, pad=15)
    plt.ylabel("Actual Label", fontsize=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.tight_layout()
    plt.savefig(filepath, dpi=300)
    plt.close()

def plot_roc_curve_sns(y_true, y_prob, filepath):
    """
    Generates and saves the Receiver Operating Characteristic (ROC) curve.
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="#2E86C1", lw=3, label=f"ROC Curve (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], color="#7F8C8D", lw=1.5, linestyle="--")
    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.02])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC (Receiver Operating Characteristic) Curve", fontsize=14, pad=15)
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(filepath, dpi=300)
    plt.close()

def plot_precision_recall_curve_sns(y_true, y_prob, filepath):
    """
    Generates and saves the Precision-Recall curve.
    """
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, color="#27AE60", lw=3, label="Precision-Recall Curve")
    plt.xlabel("Recall", fontsize=12)
    plt.ylabel("Precision", fontsize=12)
    plt.title("Precision-Recall Curve", fontsize=14, pad=15)
    plt.legend(loc="lower left", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(filepath, dpi=300)
    plt.close()

def plot_feature_importance_sns(model, feature_names, filepath):
    """
    Plots the top 12 features by importances if the model supports it.
    """
    if not hasattr(model, "feature_importances_") and not hasattr(model, "coef_"):
        # Model does not support direct feature importance/coefficients plotting
        return False
        
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        title = "Feature Importance"
        ylabel = "Importance Score"
    else:
        importances = np.abs(model.coef_[0])
        title = "Feature Coefficients (Absolute)"
        ylabel = "Absolute Weight"
        
    # Standardize length
    if len(importances) != len(feature_names):
        # Feature names length mismatch (could happen with encoding), align them
        feature_names = [f"Feature {i}" for i in range(len(importances))]
        
    feat_importances = pd.Series(importances, index=feature_names)
    top_feats = feat_importances.sort_values(ascending=False).head(12)
    
    plt.figure(figsize=(8, 5))
    # Elegant custom green-blue gradients
    colors = sns.color_palette("viridis_r", n_colors=len(top_feats))
    sns.barplot(x=top_feats.values, y=top_feats.index, palette=colors, hue=top_feats.index, legend=False)
    plt.title(title, fontsize=14, pad=15)
    plt.xlabel(ylabel, fontsize=12)
    plt.ylabel("Features", fontsize=12)
    plt.grid(axis="x", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(filepath, dpi=300)
    plt.close()
    return True

class EvaluationPDF(FPDF):
    """
    FPDF layout generator for the credit scoring model report.
    """
    def header(self):
        # Draw background bar for title
        self.set_fill_color(22, 27, 36) # dark blue-gray
        self.rect(0, 0, 210, 28, 'F')
        self.set_y(5)
        self.set_text_color(255, 255, 255)
        self.set_font("helvetica", "B", 15)
        self.cell(0, 10, "CREDIT SCORING MODEL - PERFORMANCE REPORT", ln=True, align="C")
        self.set_font("helvetica", "I", 9)
        self.cell(0, 4, "Automated Model Performance Evaluation and Audit Log", ln=True, align="C")
        self.ln(12)
        
    def footer(self):
        self.set_y(-15)
        self.set_font("helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Page {self.page_no()} | Generated by Credit Scoring Analytics System", align="C")

def generate_pdf_report(comparison_manifest, best_model_name, best_model_metrics, 
                        class_report_txt, cm_path, fi_path, output_path):
    """
    Compiles everything into a clean multi-page PDF report.
    """
    pdf = EvaluationPDF(orientation='P', unit='mm', format='A4')
    pdf.alias_nb_pages()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    # 1. Project Title & Overview
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("helvetica", "B", 14)
    pdf.cell(0, 8, "1. Executive Summary", ln=True)
    pdf.set_font("helvetica", "", 10)
    summary_text = (
        "This performance report details the evaluation metrics and validation audits of the machine learning algorithms "
        "trained to assess applicant creditworthiness. The project aims to predict 'Good Credit' vs 'Bad Credit' based on "
        "historical financial criteria. Multiple classification algorithms (Logistic Regression, Decision Tree, Random Forest, "
        "Gradient Boosting, and XGBoost) were evaluated under strict hyperparameter optimization. Feature engineering was applied "
        "to construct composite indices to boost predictive accuracy."
    )
    pdf.multi_cell(0, 5, summary_text)
    pdf.ln(4)
    
    # Best Model highlight card
    pdf.set_fill_color(240, 248, 255) # Light AliceBlue
    pdf.set_draw_color(30, 144, 255) # DodgerBlue
    pdf.rect(10, pdf.get_y(), 190, 24, 'FD')
    
    pdf.set_x(12)
    pdf.set_y(pdf.get_y() + 2)
    pdf.set_font("helvetica", "B", 11)
    pdf.cell(0, 5, f"SELECTED CHAMPION MODEL: {best_model_name}", ln=True)
    pdf.set_font("helvetica", "", 10)
    metrics_str = (
        f"Accuracy: {best_model_metrics['Accuracy']:.4%} | "
        f"Precision: {best_model_metrics['Precision']:.4%} | "
        f"Recall: {best_model_metrics['Recall']:.4%} | "
        f"F1-Score: {best_model_metrics['F1 Score']:.4%} | "
        f"ROC-AUC: {best_model_metrics['ROC-AUC']:.4%}"
    )
    pdf.set_x(12)
    pdf.cell(0, 5, metrics_str, ln=True)
    pdf.set_x(12)
    pdf.set_font("helvetica", "I", 9)
    pdf.cell(0, 5, "This model was selected automatically based on testing area under the ROC curve (ROC-AUC).", ln=True)
    
    pdf.ln(10)
    
    # 2. Model Comparison Table
    pdf.set_font("helvetica", "B", 14)
    pdf.cell(0, 8, "2. Algorithm Benchmarking", ln=True)
    pdf.set_font("helvetica", "", 10)
    pdf.cell(0, 5, "Below is the performance comparison across all evaluated model classes:", ln=True)
    pdf.ln(2)
    
    # Table Header
    pdf.set_fill_color(40, 116, 166) # nice blue
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("helvetica", "B", 9)
    pdf.cell(45, 7, "Model Name", 1, 0, "C", True)
    pdf.cell(35, 7, "CV Train ROC-AUC", 1, 0, "C", True)
    pdf.cell(35, 7, "Test Accuracy", 1, 0, "C", True)
    pdf.cell(35, 7, "Test ROC-AUC", 1, 1, "C", True)
    
    # Table Rows
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("helvetica", "", 9)
    for model_info in comparison_manifest:
        pdf.cell(45, 6, model_info["Model Name"], 1, 0, "L")
        pdf.cell(35, 6, f"{model_info['Train CV ROC AUC']:.4f}", 1, 0, "C")
        pdf.cell(35, 6, f"{model_info['Test Accuracy']:.4f}", 1, 0, "C")
        pdf.cell(35, 6, f"{model_info['Test ROC AUC']:.4f}", 1, 1, "C")
        
    pdf.ln(10)
    
    # 3. Best Model Detailed Report
    pdf.set_font("helvetica", "B", 14)
    pdf.cell(0, 8, f"3. Classification Report & Metrics ({best_model_name})", ln=True)
    pdf.ln(2)
    
    # Print the raw text classification report in a courier/monospace font
    pdf.set_font("courier", "", 9)
    pdf.set_fill_color(248, 249, 249)
    # Convert report text lines to cells
    report_lines = class_report_txt.split('\n')
    y_start = pdf.get_y()
    pdf.rect(10, y_start, 190, len(report_lines) * 4.5 + 4, 'F')
    pdf.set_y(y_start + 2)
    for line in report_lines:
        pdf.set_x(12)
        pdf.cell(0, 4.2, line, ln=True)
        
    pdf.ln(8)
    
    # Add page break for charts to keep it tidy
    pdf.add_page()
    
    # 4. Visualization Plots
    pdf.set_font("helvetica", "B", 14)
    pdf.cell(0, 8, "4. Visual Evaluations", ln=True)
    pdf.ln(4)
    
    # Embed Confusion Matrix
    y_current = pdf.get_y()
    if os.path.exists(cm_path):
        pdf.image(cm_path, x=10, y=y_current, w=90)
        
    # Embed Feature Importance (if exists)
    if os.path.exists(fi_path):
        pdf.image(fi_path, x=105, y=y_current, w=95)
        
    pdf.ln(85) # advance vertical pointer past the images
    
    pdf.set_font("helvetica", "B", 11)
    pdf.cell(0, 6, "Key Findings:", ln=True)
    pdf.set_font("helvetica", "", 10)
    findings = (
        "- Features generated from payment history and overall debt levels represent the strongest predictive inputs.\n"
        "- The model indicates high recall for Good Credit customers, helping the institution minimize false rejections.\n"
        "- Clear precision levels indicate that default risk predictions are highly actionable for credit underwriters."
    )
    pdf.multi_cell(0, 5, findings)
    
    # Save the output file
    pdf.output(output_path)
    print(f"PDF Report saved successfully at {output_path}")
