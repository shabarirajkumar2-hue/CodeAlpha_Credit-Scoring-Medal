# Credit Scoring Model - End-to-End Machine Learning Project

This project builds a professional, end-to-end Machine Learning web application designed to predict customer creditworthiness ("Good Credit" vs. "Bad Credit") based on historical demographic and financial parameters. The system is packaged as an interactive finance dashboard suitable for credit risk assessment.

---

## 🌟 Features

- **Synthetic Data Engine**: Generates a realistic credit scoring dataset of 11,000+ applicants featuring demographic and credit risk indicators.
- **Custom Feature Engineering**: Computes financial risk factors including:
  - *Debt Income Ratio*
  - *Monthly Savings*
  - *Disposable Income*
  - *Financial Stability Score*
  - *Payment Reliability Index*
  - *Credit Risk Score*
  - *Loan Burden*
  - *Total Monthly Liability*
  - *Credit Utilization Percentage*
- **Algorithmic Grid Search**: Trains and optimizes five classification algorithms using cross-validated GridSearchCV:
  1. Logistic Regression
  2. Decision Tree Classifier
  3. Random Forest Classifier
  4. Gradient Boosting Classifier
  5. XGBoost Classifier
- **Explainable Predictions (SHAP)**: Employs SHAP (SHapley Additive exPlanations) to trace local underwriting predictions, highlighting exactly which positive or negative factors determined the decision.
- **Finance Dashboard Layout**: Modern dark theme dashboard utilizing Streamlit and interactive Plotly visualization charts.
- **Batch Processing**: Allows users to upload an application sheet CSV and perform batch credit underwriting, with download export.
- **Performance Audit Exports**: Enables downloading prediction lists, model pickle files, confusion matrix charts, feature importance charts, and detailed evaluation PDF reports.

---

## 📂 Project Structure

```
Credit-Scoring-Model/
│
├── data/
│   ├── raw/                      # Raw generated datasets
│   └── processed/                # Preprocessed train/test data splits
│
├── models/
│   ├── random_forest.pkl         # Best Random Forest model
│   ├── logistic.pkl              # Best Logistic Regression model
│   ├── best_model.pkl            # Selected champion model
│   ├── scaler.pkl                # Pre-trained StandardScaler
│   ├── preprocessor_config.pkl   # Fitted transformers, imputers, outlier percentiles, and categoricals
│   ├── confusion_matrix.png      # Exported CM chart
│   ├── feature_importance.png    # Exported feature importance chart
│   └── evaluation_report.pdf     # Exported audit log PDF report
│
├── src/
│   ├── preprocessing.py          # Missing values, duplicates, outliers, scaling, encoding, SMOTE
│   ├── feature_engineering.py    # Custom financial ratios and indicators
│   ├── train.py                  # GridSearch hyperparameter tuning & model selection
│   ├── evaluate.py               # Visual plots and PDF reporting engine
│   ├── predict.py                # Local predictions & SHAP explanations
│   ├── utils.py                  # Directory and IO helpers
│   └── visualization.py          # Interactive Plotly chart builders
│
├── app.py                        # Streamlit web app dashboard
├── requirements.txt              # Project packages list
├── README.md                     # Documentation
└── sample_credit_data.csv        # Synthetic database file
```

---

## 🚀 Installation & Local Deployment

### 1. Clone or Move to Workspace
Open your terminal in the `Credit-Scoring-Model/` workspace folder.

### 2. Set Up a Virtual Environment (Optional but Recommended)
For Windows:
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Dashboard
```bash
streamlit run app.py
```
The application will spin up a development web server, typically accessible at `http://localhost:8501`.

---

## 📊 Dataset Profile

The dataset contains the following core features:
- **Demographics**: `Customer_ID`, `Age`, `Gender`, `Marital_Status`, `Education`, `Residence_Type`, `Number_of_Dependents`
- **Finances**: `Annual_Income`, `Monthly_Income`, `Monthly_Expenses`, `Savings`, `Debt`
- **Loan Details**: `Loan_Amount`, `Loan_Term`
- **Credit Profile**: `Existing_Loans`, `Credit_History_Length`, `Previous_Defaults`, `Late_Payments`, `Credit_Card_Utilization`, `Number_of_Credit_Cards`, `Payment_History_Score`, `Debt_to_Income_Ratio`, `Credit_Utilization_Ratio`
- **Target Label**: `Creditworthy` ("Good Credit", "Bad Credit")

---

## 🛠️ Machine Learning Workflow

1. **Synthetic Generation**: Synthesizes records representing distributions, correlations, and loan repayment risks.
2. **Preprocessing**:
   - Removes duplicate records.
   - Imputes missing numerical fields (median) and categorical fields (mode).
   - Clips outliers between the 1st and 99th percentiles.
   - Implements One-Hot Encoding for multi-class columns.
   - Fits standard scaling on numerical dimensions.
   - Generates train-test partitions.
3. **Training & Hyperparameter Tuning**: Optimizes hyperparameters for Logistic Regression, Decision Trees, Random Forests, Gradient Boosting, and XGBoost using a Grid Search.
4. **Performance Evaluation**: Ranks estimators on test ROC-AUC. Automatically selects the highest-scoring model as the champion.
5. **Prediction & Audit Logs**: Calculates risk scores, compiles localized reasons using SHAP values, and outputs downloadable visual graphs and PDF reports.

---

## 📈 Evaluation Metrics

The system monitors and logs:
- **Accuracy**: General classification success.
- **Precision**: Capability to avoid false positive credit approvals.
- **Recall**: Capacity to detect all potential good credit applicants.
- **F1 Score**: Balanced harmonic average of precision and recall.
- **ROC-AUC**: Evaluates the model's discriminative ability across decision boundaries.

---

## 💡 Future Enhancements

- **Real-time API Endpoints**: Wrap the prediction model in a FastAPI server.
- **Database Integration**: Link the Streamlit frontend with a SQL backend to capture new applications dynamically.
- **Drift Monitoring**: Implement automated validation checks to flag data and concept drift.
- **Advanced Interpretability**: Add local SHAP Force Plots and Waterfall visual representations using Streamlit components.

---

## 🌍 Deployment Guide

To deploy this project to production:
1. **Streamlit Sharing**: Push to GitHub and deploy instantly via [Streamlit Community Cloud](https://share.streamlit.io/).
2. **Dockerization**: Create a `Dockerfile`:
   ```dockerfile
   FROM python:3.11-slim
   EXPOSE 8501
   WORKDIR /app
   COPY . .
   RUN pip install -r requirements.txt
   ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
   ```
3. **Cloud Run / AWS App Runner**: Deploy the Docker container on cloud container services.
