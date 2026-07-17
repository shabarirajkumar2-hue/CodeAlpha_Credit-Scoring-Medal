import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier

from preprocessing import preprocess_pipeline, split_dataset
from feature_engineering import engineer_features
from utils import save_pickle, load_dataset

def get_model_grids():
    """
    Returns the dictionaries of models and hyperparameter grids for tuning.
    """
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "XGBoost": XGBClassifier(random_state=42, use_label_encoder=False, eval_metric="logloss")
    }
    
    # Concise grids to ensure GridSearch runs in a reasonable time
    param_grids = {
        "Logistic Regression": {
            "C": [0.1, 1.0, 10.0],
            "solver": ["liblinear", "lbfgs"]
        },
        "Decision Tree": {
            "max_depth": [5, 10, 15],
            "min_samples_split": [2, 10]
        },
        "Random Forest": {
            "n_estimators": [50, 100],
            "max_depth": [6, 12, None],
            "min_samples_split": [2, 5]
        },
        "Gradient Boosting": {
            "n_estimators": [50, 100],
            "learning_rate": [0.05, 0.1, 0.2]
        },
        "XGBoost": {
            "n_estimators": [50, 100],
            "learning_rate": [0.05, 0.1],
            "max_depth": [3, 6]
        }
    }
    
    return models, param_grids

def train_and_tune_models(data_path="data/raw/sample_credit_data.csv", apply_smote_flag=False):
    """
    Main function to preprocess, engineer features, run GridSearchCV,
    and save the best model.
    """
    print(f"Loading data from {data_path}...")
    df = load_dataset(data_path)
    
    print("Engineering features...")
    df_engineered = engineer_features(df)
    
    # Run preprocessing pipeline (fit transformers)
    print("Preprocessing data...")
    (X_processed, y_processed, scaler, encoder, num_imputer, cat_imputer, 
     outlier_bounds, num_cols, cat_cols) = preprocess_pipeline(
         df_engineered, 
         is_training=True, 
         apply_smote_flag=apply_smote_flag
     )
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = split_dataset(X_processed, y_processed)
    print(f"Train set shape: {X_train.shape}, Test set shape: {X_test.shape}")
    
    # Save the scaler, encoder, and preprocessor configurations
    save_pickle(scaler, "models/scaler.pkl")
    
    preprocessor_config = {
        "scaler": scaler,
        "encoder": encoder,
        "num_imputer": num_imputer,
        "cat_imputer": cat_imputer,
        "outlier_bounds": outlier_bounds,
        "numerical_cols": num_cols,
        "categorical_cols": cat_cols
    }
    save_pickle(preprocessor_config, "models/preprocessor_config.pkl")
    
    # Get models and parameter grids
    models, param_grids = get_model_grids()
    
    best_estimators = {}
    model_results = []
    
    # Run tuning for each model
    for name, model in models.items():
        print(f"\n--- Tuning {name} ---")
        grid = GridSearchCV(
            estimator=model,
            param_grid=param_grids[name],
            cv=3,
            scoring="roc_auc",
            n_jobs=-1,
            verbose=1
        )
        grid.fit(X_train, y_train)
        
        best_estimator = grid.best_estimator_
        best_score = grid.best_score_
        
        # Test performance
        test_accuracy = best_estimator.score(X_test, y_test)
        
        # Predict probabilities
        if hasattr(best_estimator, "predict_proba"):
            test_probs = best_estimator.predict_proba(X_test)[:, 1]
            # Compute test ROC AUC
            from sklearn.metrics import roc_auc_score
            test_auc = roc_auc_score(y_test, test_probs)
        else:
            test_auc = 0.0
            
        print(f"Best Params: {grid.best_params_}")
        print(f"Train CV ROC AUC: {best_score:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Test ROC AUC: {test_auc:.4f}")
        
        best_estimators[name] = best_estimator
        model_results.append({
            "Model Name": name,
            "Best Params": str(grid.best_params_),
            "Train CV ROC AUC": best_score,
            "Test Accuracy": test_accuracy,
            "Test ROC AUC": test_auc,
            "estimator": best_estimator
        })
        
        # Save key individual models
        if name == "Random Forest":
            save_pickle(best_estimator, "models/random_forest.pkl")
        elif name == "Logistic Regression":
            save_pickle(best_estimator, "models/logistic.pkl")
            
    # Save the other models in the models directory as well
    for name, estimator in best_estimators.items():
        filename = name.lower().replace(" ", "_") + ".pkl"
        save_pickle(estimator, f"models/{filename}")
        
    # Select the overall best model based on Test ROC AUC
    results_df = pd.DataFrame(model_results)
    best_row = results_df.sort_values(by="Test ROC AUC", ascending=False).iloc[0]
    best_model_name = best_row["Model Name"]
    best_estimator_obj = best_row["estimator"]
    
    print(f"\n=======================================================")
    print(f"BEST PERFORMING MODEL: {best_model_name} (Test AUC: {best_row['Test ROC AUC']:.4f})")
    print(f"=======================================================")
    
    # Save the best model
    save_pickle(best_estimator_obj, "models/best_model.pkl")
    
    # Save a manifest of the models and their test scores
    manifest = results_df.drop(columns=["estimator"]).to_dict(orient="records")
    save_pickle(manifest, "models/model_comparison_manifest.pkl")
    
    # Save preprocessed train and test data for evaluation scripts
    os.makedirs("data/processed", exist_ok=True)
    pd.DataFrame(X_train).to_csv("data/processed/X_train.csv", index=False)
    pd.DataFrame(X_test).to_csv("data/processed/X_test.csv", index=False)
    pd.Series(y_train).to_csv("data/processed/y_train.csv", index=False, header=["Creditworthy"])
    pd.Series(y_test).to_csv("data/processed/y_test.csv", index=False, header=["Creditworthy"])
    print("Saved processed splits to data/processed/")
    
    return manifest

if __name__ == "__main__":
    train_and_tune_models()
