import os
import joblib
import pandas as pd

def ensure_dirs(dirs):
    """
    Ensures that a list of directory paths exist.
    """
    for d in dirs:
        if not os.path.exists(d):
            os.makedirs(d)
            print(f"Created directory: {d}")

def save_pickle(obj, filepath):
    """
    Saves an object to a file using joblib.
    """
    ensure_dirs([os.path.dirname(filepath)])
    joblib.dump(obj, filepath)
    print(f"Successfully saved object to {filepath}")

def load_pickle(filepath):
    """
    Loads an object from a joblib pickle file.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    obj = joblib.load(filepath)
    return obj

def load_dataset(filepath):
    """
    Loads a dataset from CSV.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file not found: {filepath}")
    return pd.read_csv(filepath)
