"""
preprocessing.py
----------------
Handles all data-cleaning, feature engineering, and train/test splitting
for the EHR predictive pipeline.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from typing import Tuple

RANDOM_STATE = 42
TARGET_COL   = "disease_risk"


# ── Feature groups ────────────────────────────────────────────────────────────

NUMERIC_FEATURES = [
    "age", "bmi",
    "systolic_bp", "diastolic_bp", "heart_rate", "temperature",
    "glucose", "hba1c", "cholesterol", "ldl", "hdl", "triglycerides",
    "creatinine", "wbc",
    "physical_activity_days", "alcohol_units_per_week",
]

CATEGORICAL_FEATURES = [
    "gender",           # already encoded 0/1
    "smoking_status",   # already encoded 0/1/2
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# ── Engineered features ───────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add clinically meaningful derived features."""
    df = df.copy()

    # Pulse pressure (cardiovascular risk indicator)
    df["pulse_pressure"] = df["systolic_bp"] - df["diastolic_bp"]

    # Cholesterol ratio (LDL/HDL)
    df["chol_ratio"] = df["ldl"] / df["hdl"].replace(0, np.nan)

    # Obesity flag (BMI ≥ 30)
    df["is_obese"] = (df["bmi"] >= 30).astype(int)

    # Hypertension stage  (0=normal, 1=elevated, 2=stage1, 3=stage2)
    df["htn_stage"] = pd.cut(
        df["systolic_bp"],
        bins=[0, 120, 130, 140, 999],
        labels=[0, 1, 2, 3],
    ).astype(int)

    # Diabetes risk proxy (fasting glucose ≥ 126 or HbA1c ≥ 6.5)
    df["diabetes_proxy"] = (
        (df["glucose"] >= 126) | (df["hba1c"] >= 6.5)
    ).astype(int)

    # Sedentary flag
    df["is_sedentary"] = (df["physical_activity_days"] <= 1).astype(int)

    return df


# ── Main preprocessing pipeline ───────────────────────────────────────────────

def preprocess(
    df: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.1,
) -> dict:
    """
    Full preprocessing pipeline.

    Returns a dict with keys:
        X_train, X_val, X_test  – scaled numpy arrays
        y_train, y_val, y_test  – 1-D numpy arrays
        feature_names           – list[str]
        scaler                  – fitted StandardScaler (for inference)
    """

    # 1. Feature engineering
    df = engineer_features(df)

    engineered = [
        "pulse_pressure", "chol_ratio", "is_obese",
        "htn_stage", "diabetes_proxy", "is_sedentary",
    ]
    feature_names = ALL_FEATURES + engineered

    X = df[feature_names].copy()
    y = df[TARGET_COL].values

    # 2. Impute missing values (mean for numeric, most_frequent for cat)
    imputer = SimpleImputer(strategy="mean")
    X = pd.DataFrame(imputer.fit_transform(X), columns=feature_names)

    # 3. Train / val / test split  (70 / 10 / 20)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )
    val_relative = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_relative, random_state=RANDOM_STATE, stratify=y_temp
    )

    # 4. Scale numeric features only
    scaler = StandardScaler()
    X_train[NUMERIC_FEATURES + ["pulse_pressure", "chol_ratio"]] = scaler.fit_transform(
        X_train[NUMERIC_FEATURES + ["pulse_pressure", "chol_ratio"]]
    )
    X_val[NUMERIC_FEATURES + ["pulse_pressure", "chol_ratio"]] = scaler.transform(
        X_val[NUMERIC_FEATURES + ["pulse_pressure", "chol_ratio"]]
    )
    X_test[NUMERIC_FEATURES + ["pulse_pressure", "chol_ratio"]] = scaler.transform(
        X_test[NUMERIC_FEATURES + ["pulse_pressure", "chol_ratio"]]
    )

    print(f"✔ Preprocessing complete")
    print(f"  Train : {X_train.shape[0]} samples")
    print(f"  Val   : {X_val.shape[0]} samples")
    print(f"  Test  : {X_test.shape[0]} samples")
    print(f"  Features: {len(feature_names)}")

    return {
        "X_train": X_train.values, "y_train": y_train,
        "X_val":   X_val.values,   "y_val":   y_val,
        "X_test":  X_test.values,  "y_test":  y_test,
        "feature_names": feature_names,
        "scaler": scaler,
        "imputer": imputer,
    }
