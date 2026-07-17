import os
import io
import json
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import plotly.express as px
from sklearn.metrics import classification_report

# Import custom pipelines and visualizations
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))
from preprocessing import preprocess_pipeline
from feature_engineering import engineer_features
from train import train_and_tune_models
from predict import load_prediction_pipeline, predict_single, predict_batch
from evaluate import (
    compute_metrics, plot_confusion_matrix_sns, plot_roc_curve_sns,
    plot_precision_recall_curve_sns, plot_feature_importance_sns, generate_pdf_report
)
from visualization import (
    plot_class_distribution, plot_income_distribution, plot_debt_distribution,
    plot_correlation_heatmap, plot_loan_amount_histogram, plot_payment_history_distribution,
    plot_probability_gauge, COLOR_GOOD, COLOR_BAD
)
from utils import load_dataset, load_pickle

# Session state initialization for secure access
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "login_mode" not in st.session_state:
    st.session_state.login_mode = "login"
if "current_user" not in st.session_state:
    st.session_state.current_user = None

# Helper to manage user database
USERS_FILE = "models/users.json"

def load_users():
    if not os.path.exists(USERS_FILE):
        os.makedirs(os.path.dirname(USERS_FILE), exist_ok=True)
        default_users = {"admin": "admin123"}
        with open(USERS_FILE, "w") as f:
            json.dump(default_users, f)
        return default_users
    try:
        with open(USERS_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return {"admin": "admin123"}

def save_user(username, password):
    users = load_users()
    users[username] = password
    with open(USERS_FILE, "w") as f:
        json.dump(users, f)

# Page configuration
st.set_page_config(
    page_title="Credit Scoring System",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Function to render secure login page with registration mode
def show_secure_login():
    users = load_users()
    _, col_center, _ = st.columns([1, 1.2, 1])
    
    with col_center:
        st.write("")
        st.write("")
        
        # Display different layout based on mode
        if st.session_state.login_mode == "login":
            st.markdown("""
            <div style="background-color: #1E293B; border-radius: 12px; padding: 30px; border: 1px solid #3B82F6; box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3); text-align: center; margin-bottom: 20px;">
                <h1 style="color: #60A5FA; margin-top: 0; margin-bottom: 5px; font-size: 26px;">💳 Credit Risk Portal</h1>
                <p style="color: #94A3B8; margin-bottom: 0; font-size: 14px;">Institutional Underwriting Management System</p>
            </div>
            """, unsafe_allow_html=True)
            
            with st.form("secure_login_form"):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submit_btn = st.form_submit_button("🔑 Login In")
                
                if submit_btn:
                    if not username or not password:
                        st.error("Please enter both username and password.")
                    elif username in users and users[username] == password:
                        st.session_state.logged_in = True
                        st.session_state.current_user = username
                        st.success("Authentication successful! Loading dashboard...")
                        st.rerun()
                    else:
                        st.error("Access Denied: Invalid credentials.")
            
            # Button to toggle to Registration
            col_l, col_r = st.columns([1.5, 1])
            with col_l:
                st.markdown("<span style='font-size:14px; color:#94A3B8;'>Don't have an account?</span>", unsafe_allow_html=True)
            with col_r:
                if st.button("🆕 Create Account", key="toggle_to_register"):
                    st.session_state.login_mode = "register"
                    st.rerun()
            
            st.markdown("""
            <div style="background-color: #1E293B; border-radius: 8px; padding: 12px; border: 1px dashed #3B82F6; text-align: center; margin-top: 15px;">
                <span style="color: #60A5FA; font-size: 13px;">
                    Demo Admin Credentials:<br>Username: <b>admin</b> | Password: <b>admin123</b>
                </span>
            </div>
            """, unsafe_allow_html=True)
            
        else: # register mode
            st.markdown("""
            <div style="background-color: #1E293B; border-radius: 12px; padding: 30px; border: 1px solid #10B981; box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3); text-align: center; margin-bottom: 20px;">
                <h1 style="color: #10B981; margin-top: 0; margin-bottom: 5px; font-size: 26px;">🆕 Create Account</h1>
                <p style="color: #94A3B8; margin-bottom: 0; font-size: 14px;">Register underwriter credentials</p>
            </div>
            """, unsafe_allow_html=True)
            
            with st.form("registration_form"):
                new_username = st.text_input("Choose Username")
                new_password = st.text_input("Choose Password", type="password")
                confirm_password = st.text_input("Confirm Password", type="password")
                register_btn = st.form_submit_button("✍️ Register Credentials")
                
                if register_btn:
                    if not new_username or not new_password:
                        st.error("Fields cannot be empty.")
                    elif new_username in users:
                        st.error("Username already registered.")
                    elif len(new_password) < 6:
                        st.error("Password must be at least 6 characters long.")
                    elif new_password != confirm_password:
                        st.error("Passwords do not match.")
                    else:
                        save_user(new_username, new_password)
                        st.success("Account registered successfully! Please Login In.")
                        st.session_state.login_mode = "login"
                        st.rerun()
                        
            # Button to toggle to Login
            col_l, col_r = st.columns([1.5, 1])
            with col_l:
                st.markdown("<span style='font-size:14px; color:#94A3B8;'>Already have an account?</span>", unsafe_allow_html=True)
            with col_r:
                if st.button("🔑 Login In", key="toggle_to_login"):
                    st.session_state.login_mode = "login"
                    st.rerun()

# Run login screen if not authenticated
if not st.session_state.logged_in:
    show_secure_login()
    st.stop()


# Custom CSS for modern styling, cards, dark theme, and color gradients
st.markdown("""
<style>
    /* Main layout style */
    .stApp {
        background-color: #0E1117;
        color: #E5E7EB;
    }
    
    /* Header card with gradient border */
    .header-card {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 25px;
        border-left: 5px solid #3B82F6;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
    .header-title {
        font-size: 32px;
        font-weight: 700;
        background: linear-gradient(90deg, #60A5FA 0%, #34D399 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 8px;
    }
    
    /* Metric Cards styling */
    .metric-container {
        display: flex;
        gap: 15px;
        margin-bottom: 20px;
    }
    .metric-card {
        background-color: #1E293B;
        border-radius: 8px;
        padding: 16px;
        flex: 1;
        border: 1px solid #334155;
        text-align: center;
        box-shadow: 0 2px 4px 0 rgba(0,0,0,0.1);
    }
    .metric-value {
        font-size: 24px;
        font-weight: 700;
        color: #60A5FA;
        margin-top: 4px;
    }
    .metric-label {
        font-size: 13px;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Custom buttons */
    .stButton>button {
        background: linear-gradient(90deg, #2563EB 0%, #1D4ED8 100%);
        color: white;
        border: none;
        padding: 8px 20px;
        border-radius: 6px;
        font-weight: 600;
        transition: all 0.2s ease-in-out;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #3B82F6 0%, #2563EB 100%);
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# Helper function to check if models are trained and loadable
@st.cache_resource
def check_and_load_models():
    # Attempt to load, if fails return None
    model, config = load_prediction_pipeline()
    return model, config

model, preprocessor_config = check_and_load_models()

# Sidebar Navigation
st.sidebar.markdown("<h2 style='text-align: center; color: #60A5FA;'>💳 Credit Scoring System</h2>", unsafe_allow_html=True)
st.sidebar.markdown("---")

# User Session Banner
current_user_name = st.session_state.get("current_user", "admin")
st.sidebar.markdown(f"""
<div style='background-color: #1E293B; padding: 12px; border-radius: 6px; border: 1px solid #334155; margin-bottom: 15px; text-align: center;'>
    <span style='color: #E5E7EB; font-size: 13px;'>Session Status: 🟢 <b>Authenticated</b><br>User: <b>{current_user_name}</b></span>
</div>
""", unsafe_allow_html=True)

page = st.sidebar.radio(
    "Navigation Menu",
    ["🏠 Dashboard", "📊 Dataset Overview", "📈 Visualizations", "⚙️ Model Training", "🔮 Prediction Dashboard", "💡 Model Explainability (SHAP)", "ℹ️ About"]
)

st.sidebar.markdown("---")
if st.sidebar.button("🚪 Sign Out"):
    st.session_state.logged_in = False
    st.cache_resource.clear()
    st.cache_data.clear()
    st.rerun()

# Shared Data Loader
@st.cache_data
def get_raw_data():
    try:
        return load_dataset("sample_credit_data.csv")
    except Exception:
        # If not present in root, try data/raw/
        try:
            return load_dataset("data/raw/sample_credit_data.csv")
        except Exception:
            return None

df_raw = get_raw_data()

# ----------------- HOME PAGE (DASHBOARD) -----------------
if page == "🏠 Dashboard":
    st.markdown('<div class="header-card"><h1 class="header-title">Credit Scoring System</h1><p style="margin:0; font-size:16px; color:#94A3B8;">An end-to-end Machine Learning intelligence suite that evaluates applicant creditworthiness and defaults risk using state-of-the-art predictive algorithms.</p></div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Project Highlights & Objectives")
        st.markdown("""
        The goal of this system is to accurately analyze an applicant's financial attributes (such as Income, Expenses, Savings, Debt, and past credit history) and predict if they are likely to display **Good Credit** or **Bad Credit** profiles.
        
        This dashboard supports:
        - **Data Exploration**: Review demographic and financial distribution markers.
        - **Algorithmic Benchmarking**: Retrain models and compare metrics across 5 algorithms.
        - **Explainable Predictions**: Analyze predictions via interactive SHAP importance values.
        - **Risk Auditing**: Download structured performance PDF reports, confusion matrix images, and prediction lists.
        """)
        
        # Summary metrics
        if df_raw is not None:
            size_mb = os.path.getsize("sample_credit_data.csv") / (1024 * 1024) if os.path.exists("sample_credit_data.csv") else 0.5
            st.markdown(f"""
            <div class="metric-container">
                <div class="metric-card">
                    <div class="metric-label">Dataset Size</div>
                    <div class="metric-value">{len(df_raw):,} records</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Total Features</div>
                    <div class="metric-value">{df_raw.shape[1] - 2} features</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Data Footprint</div>
                    <div class="metric-value">{size_mb:.2f} MB</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.warning("⚠️ Synthetic credit dataset is missing. Please head to **Model Training** page to run initial training and generate the data.")
            
    with col2:
        st.subheader("Champion Model Status")
        if model is not None:
            model_class = model.__class__.__name__
            manifest = None
            try:
                manifest = load_pickle("models/model_comparison_manifest.pkl")
            except Exception:
                pass
                
            accuracy_str = "N/A"
            auc_str = "N/A"
            if manifest:
                # Find matching accuracy
                for item in manifest:
                    # check class name or clean model name matching
                    clean_name = item["Model Name"].lower().replace(" ", "_")
                    if clean_name in model_class.lower() or model_class.lower() in clean_name or "xgb" in model_class.lower() and "xgb" in clean_name:
                        accuracy_str = f"{item['Test Accuracy']:.2%}"
                        auc_str = f"{item['Test ROC AUC']:.4f}"
                        break
                if accuracy_str == "N/A":
                    # Fallback to first row
                    accuracy_str = f"{manifest[0]['Test Accuracy']:.2%}"
                    auc_str = f"{manifest[0]['Test ROC AUC']:.4f}"
            
            st.markdown(f"""
            <div style="background-color: #1E293B; border-radius: 8px; padding: 20px; border: 1px solid #10B981; box-shadow: 0 4px 6px rgba(16, 185, 129, 0.1);">
                <h4 style="color:#10B981; margin-top:0;">💳 Champion Model Online</h4>
                <p style="margin-bottom:8px;"><b>Selected Classifier:</b><br><code style="color:#60A5FA; font-size: 14px;">{model_class}</code></p>
                <p style="margin-bottom:8px;"><b>Overall Accuracy:</b> {accuracy_str}</p>
                <p style="margin-bottom:8px;"><b>Test ROC-AUC Score:</b> {auc_str}</p>
                <p style="margin-bottom:0; font-size:12px; color:#94A3B8; font-style:italic;">Model is saved in models/best_model.pkl and active for runtime evaluations.</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Export Best Model
            st.write("")
            with open("models/best_model.pkl", "rb") as f:
                st.download_button(
                    label="📥 Download Champion Model File (.pkl)",
                    data=f.read(),
                    file_name="best_model.pkl",
                    mime="application/octet-stream"
                )
        else:
            st.error("❌ No champion model detected. Go to **Model Training** page to run initial training.")

# ----------------- DATASET OVERVIEW -----------------
elif page == "📊 Dataset Overview":
    st.markdown('<div class="header-card"><h1 class="header-title">Dataset Explorer</h1><p style="margin:0; font-size:16px; color:#94A3B8;">Review base feature metadata summaries, categorical properties, and raw records from the database.</p></div>', unsafe_allow_html=True)
    
    if df_raw is not None:
        st.subheader("Raw Customer Profiles Preview")
        st.dataframe(df_raw.head(20), use_container_width=True)
        
        st.subheader("Statistical Summary (Numerical Fields)")
        st.dataframe(df_raw.describe().T, use_container_width=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Categorical Features Balance")
            cat_col = st.selectbox("Select Categorical Feature:", ["Gender", "Marital_Status", "Employment_Status", "Occupation", "Education", "Residence_Type"])
            counts = df_raw[cat_col].value_counts().reset_index()
            counts.columns = [cat_col, "Count"]
            st.dataframe(counts)
            
        with col2:
            st.subheader("Feature Field Glossary")
            st.markdown("""
            - **Payment_History_Score**: Score estimating financial behavior patterns (equivalent to FICO 300-850).
            - **Credit_Card_Utilization / Credit_Utilization_Ratio**: Ratio of total credit used to limit (0.0 to 1.0).
            - **Debt_to_Income_Ratio**: Total debt divided by annual income.
            - **Previous_Defaults**: Count of historic loan default events.
            - **Late_Payments**: Count of late payment incidents over the past 2 years.
            """)
    else:
        st.warning("⚠️ No dataset detected. Please run model training first.")

# ----------------- VISUALIZATIONS -----------------
elif page == "📈 Visualizations":
    st.markdown('<div class="header-card"><h1 class="header-title">Interactive Visualizations</h1><p style="margin:0; font-size:16px; color:#94A3B8;">Visualize distributions, correlations, and relationships within the dataset using Plotly graphs.</p></div>', unsafe_allow_html=True)
    
    if df_raw is not None:
        tab1, tab2, tab3 = st.tabs(["🎯 Creditworthiness & Distributions", "💸 Financial Ratios", "🔗 Feature Correlations & Heatmap"])
        
        with tab1:
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(plot_class_distribution(df_raw), use_container_width=True)
            with col2:
                st.plotly_chart(plot_income_distribution(df_raw), use_container_width=True)
                
            col3, col4 = st.columns(2)
            with col3:
                st.plotly_chart(plot_loan_amount_histogram(df_raw), use_container_width=True)
            with col4:
                st.plotly_chart(plot_payment_history_distribution(df_raw), use_container_width=True)
                
        with tab2:
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(plot_debt_distribution(df_raw), use_container_width=True)
            with col2:
                # Custom Scatter plot
                st.subheader("Custom Relationship Explorer")
                x_axis = st.selectbox("X-Axis Feature", ["Age", "Annual_Income", "Savings", "Debt", "Loan_Amount", "Payment_History_Score"])
                y_axis = st.selectbox("Y-Axis Feature", ["Monthly_Expenses", "Credit_Card_Utilization", "Credit_History_Length", "Savings", "Annual_Income"])
                fig_scatter = px.scatter(
                    df_raw.sample(min(1500, len(df_raw)), random_state=42),
                    x=x_axis,
                    y=y_axis,
                    color="Creditworthy",
                    color_discrete_map={"Good Credit": COLOR_GOOD, "Bad Credit": COLOR_BAD},
                    opacity=0.6,
                    title=f"{x_axis} vs {y_axis}"
                )
                fig_scatter.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#E5E7EB")
                )
                st.plotly_chart(fig_scatter, use_container_width=True)
                
        with tab3:
            st.plotly_chart(plot_correlation_heatmap(df_raw), use_container_width=True)
    else:
        st.warning("⚠️ No dataset detected. Please run model training first.")

# ----------------- MODEL TRAINING -----------------
elif page == "⚙️ Model Training":
    st.markdown('<div class="header-card"><h1 class="header-title">Model Tuning & Training Control</h1><p style="margin:0; font-size:16px; color:#94A3B8;">Configure train-test configurations, balance features using SMOTE, run hyperparameter GridSearchCV, and compile evaluation reports.</p></div>', unsafe_allow_html=True)
    
    st.subheader("Training Configurations")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        test_size_val = st.slider("Test Split Size (%):", min_value=10, max_value=40, value=20, step=5)
    with col2:
        apply_smote_toggle = st.checkbox("Balance classes with SMOTE", value=False, help="Balances the dataset by over-sampling the minority class before fitting classifiers.")
    with col3:
        tuning_metric = st.selectbox("Optimization Selection Metric:", ["ROC-AUC", "F1 Score"])
        
    if st.button("🚀 Execute Pipeline Training & Tuning"):
        with st.spinner("Executing model tuning (GridSearchCV)... This might take 30-60 seconds..."):
            try:
                # We can call the train script directly
                # If sample data is missing, the generator script runs first
                if not os.path.exists("sample_credit_data.csv") and not os.path.exists("data/raw/sample_credit_data.csv"):
                    from data_generation import generate_synthetic_data
                    df_gen = generate_synthetic_data(num_records=11000)
                    os.makedirs("data/raw", exist_ok=True)
                    df_gen.to_csv("data/raw/sample_credit_data.csv", index=False)
                    df_gen.to_csv("sample_credit_data.csv", index=False)
                    st.info("Generated new synthetic credit dataset (11,000 records).")
                
                # Run train and tune
                manifest = train_and_tune_models(apply_smote_flag=apply_smote_toggle)
                
                # Trigger a cache clear so the app loads the new model
                st.cache_resource.clear()
                st.cache_data.clear()
                
                st.success("🎉 All models trained and best model updated successfully!")
                
                # Reread manifest and trigger plot saves for evaluation
                best_model, preprocessor_config = load_prediction_pipeline()
                
                # Generate Evaluation plots to disk
                X_test = pd.read_csv("data/processed/X_test.csv")
                y_test = pd.read_csv("data/processed/y_test.csv")["Creditworthy"].values
                
                # Best model probabilities
                probs = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, "predict_proba") else np.zeros(len(y_test))
                preds = best_model.predict(X_test)
                
                # Get best model name
                best_model_name = best_model.__class__.__name__
                best_model_metrics = compute_metrics(y_test, preds, probs)
                
                class_rep = classification_report(y_test, preds, target_names=["Bad Credit", "Good Credit"])
                
                os.makedirs("models", exist_ok=True)
                plot_confusion_matrix_sns(y_test, preds, "models/confusion_matrix.png")
                plot_roc_curve_sns(y_test, probs, "models/roc_curve.png")
                plot_precision_recall_curve_sns(y_test, probs, "models/pr_curve.png")
                
                # Get feature names from config
                feature_names = X_test.columns.tolist()
                plot_feature_importance_sns(best_model, feature_names, "models/feature_importance.png")
                
                # Generate PDF
                generate_pdf_report(
                    manifest, 
                    best_model_name, 
                    best_model_metrics, 
                    class_rep, 
                    "models/confusion_matrix.png", 
                    "models/feature_importance.png", 
                    "models/evaluation_report.pdf"
                )
                
                st.rerun()
                
            except Exception as e:
                st.error(f"Error during execution: {e}")
                
    st.markdown("---")
    st.subheader("Model Evaluation Audit")
    
    manifest_loaded = None
    try:
        manifest_loaded = load_pickle("models/model_comparison_manifest.pkl")
    except Exception:
        pass
        
    if manifest_loaded:
        df_comparison = pd.DataFrame(manifest_loaded)
        st.dataframe(df_comparison, use_container_width=True)
        
        # Display comparison plots if files exist
        st.subheader("Selected Best Classifier Audits")
        
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            if os.path.exists("models/confusion_matrix.png"):
                st.image("models/confusion_matrix.png", caption="Confusion Matrix Heatmap", use_container_width=True)
                with open("models/confusion_matrix.png", "rb") as file:
                    st.download_button(
                        label="🖼️ Download Confusion Matrix Image",
                        data=file.read(),
                        file_name="confusion_matrix.png",
                        mime="image/png"
                    )
            else:
                st.info("Confusion matrix image is not generated yet. Trigger model training first.")
                
        with col_c2:
            if os.path.exists("models/feature_importance.png"):
                st.image("models/feature_importance.png", caption="Feature Importance / Weight Coefficients Chart", use_container_width=True)
                with open("models/feature_importance.png", "rb") as file:
                    st.download_button(
                        label="🖼️ Download Feature Importance Image",
                        data=file.read(),
                        file_name="feature_importance.png",
                        mime="image/png"
                    )
            else:
                st.info("Feature importance chart is not generated yet. Trigger model training first.")
                
        # Download report
        if os.path.exists("models/evaluation_report.pdf"):
            st.markdown("---")
            with open("models/evaluation_report.pdf", "rb") as file:
                st.download_button(
                    label="📄 Download Full Evaluation Report PDF",
                    data=file.read(),
                    file_name="evaluation_report.pdf",
                    mime="application/pdf"
                )
    else:
        st.info("Model benchmarking results not found. Please click 'Execute Pipeline Training & Tuning' to train your models.")

# ----------------- PREDICTION DASHBOARD -----------------
elif page == "🔮 Prediction Dashboard":
    st.markdown('<div class="header-card"><h1 class="header-title">Evaluate Applicant Profiles</h1><p style="margin:0; font-size:16px; color:#94A3B8;">Evaluate risk profiles via Manual Form submission or Batch Process uploaded CSV sheets.</p></div>', unsafe_allow_html=True)
    
    if model is None or preprocessor_config is None:
        st.error("❌ Models are offline. Please navigate to the **Model Training** page and train the models first.")
    else:
        pred_tab1, pred_tab2 = st.tabs(["👤 Single Profile Evaluation", "📂 Batch CSV Evaluation"])
        
        with pred_tab1:
            st.subheader("Applicant Information Input Form")
            
            with st.form("single_prediction_form"):
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    age_in = st.number_input("Age (Years)", min_value=18, max_value=100, value=35)
                    gender_in = st.selectbox("Gender", ["Male", "Female", "Other"])
                    marital_in = st.selectbox("Marital Status", ["Single", "Married", "Divorced", "Widowed"])
                    education_in = st.selectbox("Education Level", ["High School", "Associate", "Bachelor", "Master", "PhD"])
                    residence_in = st.selectbox("Residence Ownership", ["Own", "Mortgage", "Rent", "Other"])
                    
                with col2:
                    emp_in = st.selectbox("Employment Status", ["Employed", "Self-Employed", "Unemployed", "Student", "Retired"])
                    occ_in = st.selectbox("Occupation Category", [
                        "Professional", "Manager", "Clerk", "Skilled Manual", "Unskilled", 
                        "Business Owner", "Freelancer", "Consultant", "Student", "Retired", "Unemployed"
                    ])
                    annual_inc_in = st.number_input("Annual Income ($)", min_value=0.0, value=55000.0, step=1000.0)
                    monthly_inc_in = st.number_input("Monthly Income ($)", min_value=0.0, value=float(annual_inc_in/12.0), step=100.0)
                    monthly_exp_in = st.number_input("Monthly Expenses ($)", min_value=0.0, value=2500.0, step=100.0)
                    
                with col3:
                    savings_in = st.number_input("Savings Cushion ($)", min_value=0.0, value=12000.0, step=500.0)
                    debt_in = st.number_input("Existing Total Debt ($)", min_value=0.0, value=8000.0, step=500.0)
                    loan_amount_in = st.number_input("Requested Loan Amount ($)", min_value=1000.0, value=15000.0, step=500.0)
                    loan_term_in = st.selectbox("Requested Loan Term (Months)", [12, 24, 36, 60, 120, 180, 240, 360], index=3)
                    
                st.markdown("##### Credit Behavior Metrics")
                col4, col5, col6 = st.columns(3)
                with col4:
                    exist_loans_in = st.number_input("Number of Existing Loans", min_value=0, max_value=10, value=1)
                    cred_hist_in = st.number_input("Credit History Length (Years)", min_value=0, max_value=60, value=8)
                with col5:
                    prev_def_in = st.number_input("Previous Default Incidents", min_value=0, max_value=10, value=0)
                    late_pay_in = st.number_input("Late Payments (Last 2 Yrs)", min_value=0, max_value=24, value=0)
                with col6:
                    cc_util_in = st.slider("Credit Card Utilization Ratio", min_value=0.0, max_value=1.0, value=0.35, step=0.01)
                    num_cards_in = st.number_input("Number of Active Credit Cards", min_value=0, max_value=20, value=3)
                    dependents_in = st.number_input("Number of Dependents", min_value=0, max_value=15, value=1)
                    
                submitted = st.form_submit_button("🔍 Evaluate Profile Risk")
                
            if submitted:
                # Combine input into dict
                cust_profile = {
                    "Customer_ID": "INFERENCE-TEMP",
                    "Age": age_in,
                    "Gender": gender_in,
                    "Marital_Status": marital_in,
                    "Employment_Status": emp_in,
                    "Occupation": occ_in,
                    "Annual_Income": annual_inc_in,
                    "Monthly_Income": monthly_inc_in,
                    "Monthly_Expenses": monthly_exp_in,
                    "Savings": savings_in,
                    "Debt": debt_in,
                    "Loan_Amount": loan_amount_in,
                    "Loan_Term": loan_term_in,
                    "Existing_Loans": exist_loans_in,
                    "Credit_History_Length": cred_hist_in,
                    "Previous_Defaults": prev_def_in,
                    "Late_Payments": late_pay_in,
                    "Credit_Card_Utilization": cc_util_in,
                    "Number_of_Credit_Cards": num_cards_in,
                    "Number_of_Dependents": dependents_in,
                    "Education": education_in,
                    "Residence_Type": residence_in,
                    # Recalculate payment history score base
                    "Payment_History_Score": int(np.clip(800 - prev_def_in * 120 - late_pay_in * 20 - cc_util_in * 80, 300, 850)),
                    "Debt_to_Income_Ratio": round(debt_in / (annual_inc_in + 1e-5), 4),
                    "Credit_Utilization_Ratio": cc_util_in
                }
                
                with st.spinner("Processing underwriting metrics..."):
                    res = predict_single(cust_profile, model, preprocessor_config)
                    
                    st.markdown("---")
                    st.subheader("Application Evaluation Results")
                    
                    col_res1, col_res2 = st.columns([1, 1])
                    
                    with col_res1:
                        # Color coded banner
                        color = COLOR_GOOD if res["prediction"] == "Good Credit" else COLOR_BAD
                        st.markdown(f"""
                        <div style="background-color: #1E293B; padding: 20px; border-radius: 8px; border-left: 6px solid {color};">
                            <h3 style="color: {color}; margin-top:0; font-size: 28px;">{res['prediction'].upper()}</h3>
                            <p style="font-size:16px; margin-bottom:8px;"><b>Confidence Percentage:</b> {res['confidence']:.2%}</p>
                            <p style="font-size:16px; margin-bottom:8px;"><b>Assessed Risk Category:</b> <span style="color: {color}; font-weight:bold;">{res['risk_level']}</span></p>
                            <p style="font-size:14px; margin-bottom:0; font-style:italic; color:#94A3B8;"><b>Underwriter Recommendation:</b><br>{res['recommendation']}</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                    with col_res2:
                        st.plotly_chart(plot_probability_gauge(res["probability_good"]), use_container_width=True)
                        
                    # Explanation of Reasons
                    st.write("")
                    col_rec1, col_rec2 = st.columns(2)
                    with col_rec1:
                        st.markdown("🟢 **Top Positive Factors Supporting Creditworthiness:**")
                        for idx, item in enumerate(res["reasons"]["positive_drivers"], 1):
                            st.write(f"{idx}. {item}")
                    with col_rec2:
                        st.markdown("🔴 **Top Negative Factors Increasing Default Risk:**")
                        for idx, item in enumerate(res["reasons"]["negative_drivers"], 1):
                            st.write(f"{idx}. {item}")
                            
        with pred_tab2:
            st.subheader("Process Batch Records via CSV Upload")
            st.write("Upload a CSV file containing credit applications. The file should match the base dataset feature headers (excluding Customer_ID and target columns).")
            
            uploaded_file = st.file_uploader("Upload Application CSV", type=["csv"])
            
            if uploaded_file is not None:
                df_batch = pd.read_csv(uploaded_file)
                st.write("Preview of Uploaded Data:")
                st.dataframe(df_batch.head(5), use_container_width=True)
                
                if st.button("🚀 Process Batch Evaluations"):
                    with st.spinner("Processing predictions for batch..."):
                        try:
                            res_df = predict_batch(df_batch, model, preprocessor_config)
                            
                            st.success("Batch completed successfully!")
                            st.dataframe(res_df, use_container_width=True)
                            
                            # Download link
                            csv_data = res_df.to_csv(index=False).encode('utf-8')
                            st.download_button(
                                label="📥 Download Evaluation Predictions CSV",
                                data=csv_data,
                                file_name="credit_predictions_batch.csv",
                                mime="text/csv"
                            )
                        except Exception as e:
                            st.error(f"Failed to process CSV file. Ensure columns match the expected headers. Detail: {e}")

# ----------------- MODEL EXPLAINABILITY (SHAP) -----------------
elif page == "💡 Model Explainability (SHAP)":
    st.markdown('<div class="header-card"><h1 class="header-title">Model Explainability & Auditing</h1><p style="margin:0; font-size:16px; color:#94A3B8;">Analyze how features shape the champion model decisions using SHAP (SHapley Additive exPlanations) values.</p></div>', unsafe_allow_html=True)
    
    if model is None or preprocessor_config is None:
        st.error("❌ Models are offline. Please navigate to the **Model Training** page and train the models first.")
    else:
        st.subheader("Global Feature Contribution Summary (SHAP)")
        st.write("SHAP values provide local and global insights by estimating how much each feature pushes the model prediction away from the base expected outcome.")
        
        # Load sample validation features
        try:
            X_test_path = "data/processed/X_test.csv"
            if os.path.exists(X_test_path):
                X_test = pd.read_csv(X_test_path)
                
                col1, col2 = st.columns([1, 2])
                with col1:
                    st.markdown("""
                    ##### Interpretation Key:
                    - **Horizontal Position**: Shows if the feature value led to a higher (right) or lower (left) probability of creditworthiness.
                    - **Coloring**: High feature values are shown in magenta/red, and low feature values in blue.
                    - **Vertical Order**: Features are ordered vertically by global importance, with the most dominant feature at the top.
                    """)
                    
                with col2:
                    # Let's generate a quick summary plot using SHAP explainer on a small subset
                    with st.spinner("Calculating SHAP values for summary plot... (using 100 samples)"):
                        # Use a small background dataset and 100 test samples to keep it snappy
                        bg_data = X_test.sample(n=min(100, len(X_test)), random_state=42)
                        explainer = shap.Explainer(model, bg_data)
                        
                        # Generate SHAP values
                        eval_data = X_test.sample(n=min(100, len(X_test)), random_state=42)
                        shap_values = explainer(eval_data)
                        
                        # Plot summary using matplotlib
                        plt.figure(figsize=(8, 6))
                        shap.summary_plot(shap_values, eval_data, show=False)
                        plt.tight_layout()
                        
                        # Save plot to buffer
                        buf = io.BytesIO()
                        plt.savefig(buf, format="png", dpi=200, bbox_inches="tight")
                        buf.seek(0)
                        plt.close()
                        
                        st.image(buf, caption="Global SHAP Summary Beeswarm Plot", use_container_width=True)
                        
                        # Provide download button for the beeswarm chart
                        st.download_button(
                            label="📥 Download beeswarm chart",
                            data=buf.getvalue(),
                            file_name="shap_beeswarm_summary.png",
                            mime="image/png"
                        )
            else:
                st.warning("⚠️ Training features cache is missing. Re-trigger model training on the Training page.")
        except Exception as e:
            st.error(f"Could not compute SHAP summary plot: {e}")

# ----------------- ABOUT PAGE -----------------
elif page == "ℹ️ About":
    st.markdown('<div class="header-card"><h1 class="header-title">About the Project</h1><p style="margin:0; font-size:16px; color:#94A3B8;">Details on technical implementation, algorithms, and application specs.</p></div>', unsafe_allow_html=True)
    
    st.subheader("System Architecture")
    st.markdown("""
    This project is designed as a modular, end-to-end Machine Learning pipeline matching institutional credit assessment workflows.
    
    ### Tech Stack Components:
    - **Frontend UI**: [Streamlit](https://streamlit.io/) (Finance Dashboard Theme)
    - **Data Wrangling**: Pandas, NumPy
    - **Model Engine**: Scikit-Learn (Logistic Regression, Decision Trees, Random Forests, Gradient Boosting) and XGBoost
    - **Model Interpretability**: SHAP (SHapley Additive exPlanations)
    - **Imbalance Handling**: SMOTE (via Imbalanced-Learn)
    - **PDF Exports**: FPDF2
    
    ### Underwriting Workflow:
    1. **Data Ingestion**: Gathers demographics and financial statistics.
    2. **Feature Engineering**: Computes key indicators (e.g. debt load, disposable income, financial stability indices).
    3. **Preprocessing**: Cleans outliers, imputes missing values, scales numerical fields, and encodes categorical columns.
    4. **Model Selection**: Optimizes multiple algorithms via GridSearchCV and selects the model with the highest test ROC-AUC.
    5. **Explainability Analysis**: Extracts contributions using SHAP to justify underwriting decisions in detail.
    """)
