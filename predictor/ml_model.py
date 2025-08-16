import joblib
import pandas as pd
import numpy as np
import re
import os
from django.conf import settings

# Path to ML models inside predictor app
MODEL_DIR = os.path.join(settings.BASE_DIR, "predictor", "ml_model_files")

training_columns = joblib.load(os.path.join(MODEL_DIR, "one_hot_columns.pkl"))
scaler1 = joblib.load(os.path.join(MODEL_DIR, "scaler1"))
scaler2 = joblib.load(os.path.join(MODEL_DIR, "scaler2"))
data = np.load(os.path.join(MODEL_DIR, "model_param.npz"))

w_final = data["w"]
b_final = data["b"]

def clean_input(data: dict) -> pd.DataFrame:
    """Cleans and prepares raw input data for prediction"""
    df = pd.DataFrame([data])

    # Extract numeric Engine_CC and Mileage
    if "Engine_CC" in df:
        df["Engine_CC"] = df["Engine_CC"].astype(str).str.extract(r"(\d+)").astype("Int64")
    if "Mileage" in df:
        df["Mileage"] = df["Mileage"].astype(str).str.replace(",", "").str.extract(r"(\d+)").astype("Int64")

    # Drop invalid rows
    df.dropna(subset=["Mileage", "Engine_CC"], inplace=True)
    return df


def preprocess(df: pd.DataFrame) -> np.ndarray:
    """One-hot encode, normalize, and scale input dataframe"""

    # One-hot encoding
    X_encoded = pd.get_dummies(df, 
                               columns=["Brand", "Model", "Variant", "Transmission", "City"], 
                               drop_first=True)
    X_encoded = X_encoded.reindex(columns=training_columns, fill_value=0)

    # Normalize numeric columns
    X_encoded[["Year", "Engine_CC", "Mileage"]] = scaler1.transform(
        X_encoded[["Year", "Engine_CC", "Mileage"]]
    )

    # Apply final scaling
    X_array = np.array(X_encoded)
    X_scaled = scaler2.transform(X_array)

    return X_scaled


def predict_price(data: dict) -> float:
    """Full pipeline: clean → preprocess → predict"""
    df = clean_input(data)

    if df.empty:
        raise ValueError("Invalid input data (missing Mileage or Engine_CC)")

    X_prepared = preprocess(df)

    # Prediction
    price = np.dot(X_prepared, w_final) + b_final
    return float(price[0])  # return as float