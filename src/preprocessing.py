import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE

# List of column groupings
NUMERICAL_COLS = [
    "Age", "Annual_Income", "Monthly_Income", "Monthly_Expenses", 
    "Savings", "Debt", "Loan_Amount", "Loan_Term", "Existing_Loans", 
    "Credit_History_Length", "Previous_Defaults", "Late_Payments", 
    "Credit_Card_Utilization", "Number_of_Credit_Cards", 
    "Number_of_Dependents", "Payment_History_Score", 
    "Debt_to_Income_Ratio", "Credit_Utilization_Ratio"
]

CATEGORICAL_COLS = [
    "Gender", "Marital_Status", "Employment_Status", 
    "Occupation", "Education", "Residence_Type"
]

def clean_data(df):
    """
    Removes duplicate records from the dataframe.
    """
    df_clean = df.copy()
    initial_len = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    final_len = len(df_clean)
    if initial_len - final_len > 0:
        print(f"Removed {initial_len - final_len} duplicate records.")
    return df_clean

def impute_missing_values(df, num_imputer=None, cat_imputer=None):
    """
    Imputes missing values in numerical and categorical columns.
    If imputers are not provided, fits new ones.
    """
    df_imputed = df.copy()
    
    # Separate numeric and categorical
    num_cols_in_df = [c for c in NUMERICAL_COLS if c in df_imputed.columns]
    cat_cols_in_df = [c for c in CATEGORICAL_COLS if c in df_imputed.columns]
    
    # Impute Numerical
    if len(num_cols_in_df) > 0:
        if num_imputer is None:
            num_imputer = SimpleImputer(strategy="median")
            df_imputed[num_cols_in_df] = num_imputer.fit_transform(df_imputed[num_cols_in_df])
        else:
            df_imputed[num_cols_in_df] = num_imputer.transform(df_imputed[num_cols_in_df])
            
    # Impute Categorical
    if len(cat_cols_in_df) > 0:
        if cat_imputer is None:
            cat_imputer = SimpleImputer(strategy="most_frequent")
            df_imputed[cat_cols_in_df] = cat_imputer.fit_transform(df_imputed[cat_cols_in_df])
        else:
            df_imputed[cat_cols_in_df] = cat_imputer.transform(df_imputed[cat_cols_in_df])
            
    return df_imputed, num_imputer, cat_imputer

def handle_outliers(df, outlier_bounds=None):
    """
    Clips numerical features between the 1st and 99th percentiles.
    If outlier_bounds is not provided, calculates and returns them.
    """
    df_clipped = df.copy()
    num_cols_in_df = [c for c in NUMERICAL_COLS if c in df_clipped.columns]
    
    if outlier_bounds is None:
        outlier_bounds = {}
        for col in num_cols_in_df:
            lower = df_clipped[col].quantile(0.01)
            upper = df_clipped[col].quantile(0.99)
            outlier_bounds[col] = (lower, upper)
            df_clipped[col] = np.clip(df_clipped[col], lower, upper)
    else:
        for col in num_cols_in_df:
            if col in outlier_bounds:
                lower, upper = outlier_bounds[col]
                df_clipped[col] = np.clip(df_clipped[col], lower, upper)
                
    return df_clipped, outlier_bounds

def fit_encoders_and_scalers(df, numerical_cols, categorical_cols):
    """
    Fits StandardScaler on numerical features and OneHotEncoder on categorical features.
    """
    scaler = StandardScaler()
    scaler.fit(df[numerical_cols])
    
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoder.fit(df[categorical_cols])
    
    return scaler, encoder

def transform_features(df, scaler, encoder, numerical_cols, categorical_cols):
    """
    Transforms dataframe using pre-fitted scaler and encoder.
    Returns a numpy array or dataframe of processed features.
    """
    df_res = df.copy()
    
    # Scale numerical
    scaled_nums = scaler.transform(df_res[numerical_cols])
    scaled_df = pd.DataFrame(scaled_nums, columns=numerical_cols, index=df_res.index)
    
    # Encode categorical
    encoded_cats = encoder.transform(df_res[categorical_cols])
    cat_names = encoder.get_feature_names_out(categorical_cols)
    encoded_df = pd.DataFrame(encoded_cats, columns=cat_names, index=df_res.index)
    
    # Concatenate scaled numeric and encoded categorical
    processed_df = pd.concat([scaled_df, encoded_df], axis=1)
    
    return processed_df

def apply_smote(X, y):
    """
    Applies SMOTE to handle class imbalance.
    """
    print("Applying SMOTE to balance classes...")
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X, y)
    print(f"Resampled dataset shape: X: {X_res.shape}, y: {y_res.shape}")
    return X_res, y_res

def preprocess_pipeline(df, is_training=True, scaler=None, encoder=None, 
                        num_imputer=None, cat_imputer=None, outlier_bounds=None, 
                        apply_smote_flag=False):
    """
    Full pipeline to clean, impute, handle outliers, and transform data.
    If is_training is True, fits transformers and saves them.
    If is_training is False, uses provided transformers.
    """
    df_clean = clean_data(df)
    
    # We will compute the engineered features BEFORE standard scale/one-hot encoding
    # (Feature engineering will be called from the run scripts)
    
    # Handle missing values
    df_imputed, num_imputer, cat_imputer = impute_missing_values(df_clean, num_imputer, cat_imputer)
    
    # Outliers
    df_no_outliers, outlier_bounds = handle_outliers(df_imputed, outlier_bounds)
    
    # Find numerical and categorical columns present
    # We will adjust list if custom engineered features are added
    # Custom engineered features will be numerical
    current_numerical = [c for c in df_no_outliers.columns if c not in CATEGORICAL_COLS and c != "Creditworthy" and c != "Customer_ID"]
    current_categorical = [c for c in CATEGORICAL_COLS if c in df_no_outliers.columns]
    
    if is_training:
        scaler, encoder = fit_encoders_and_scalers(df_no_outliers, current_numerical, current_categorical)
        
    X_transformed = transform_features(df_no_outliers, scaler, encoder, current_numerical, current_categorical)
    
    # Extract target variable if training
    y = None
    if "Creditworthy" in df_no_outliers.columns:
        # Map target Good Credit -> 1, Bad Credit -> 0
        y = df_no_outliers["Creditworthy"].map({"Good Credit": 1, "Bad Credit": 0}).values
        
    if is_training and apply_smote_flag and y is not None:
        X_res, y_res = apply_smote(X_transformed, y)
        return X_res, y_res, scaler, encoder, num_imputer, cat_imputer, outlier_bounds, current_numerical, current_categorical
        
    return X_transformed, y, scaler, encoder, num_imputer, cat_imputer, outlier_bounds, current_numerical, current_categorical

def split_dataset(X, y, test_size=0.2, random_state=42):
    """
    Splits features and target into train and test sets.
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
