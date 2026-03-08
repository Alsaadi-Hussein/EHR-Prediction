"""
predictor.py
------------
Loads a trained model and generates risk predictions for new patients.
Provides a human-readable risk report with confidence scores and the
top contributing risk factors (explainability via feature importance).
"""

import numpy as np
import pandas as pd
import pickle
import os
from typing import Optional


RISK_LABELS = {0: "LOW RISK", 1: "HIGH RISK"}
RISK_COLORS = {0: "🟢", 1: "🔴"}


# ── Model persistence ─────────────────────────────────────────────────────────

def save_pipeline(pipeline_data: dict, path: str = "trained_pipeline.pkl") -> None:
    """Persist trained models + preprocessing objects to disk."""
    with open(path, "wb") as f:
        pickle.dump(pipeline_data, f)
    print(f"  💾 Pipeline saved → {path}")


def load_pipeline(path: str = "trained_pipeline.pkl") -> dict:
    """Load a previously saved pipeline."""
    with open(path, "rb") as f:
        return pickle.load(f)


# ── Prediction ────────────────────────────────────────────────────────────────

def predict_patient(
    patient_data: dict,
    pipeline_data: dict,
    model_name: str = "Random Forest",
) -> dict:
    """
    Predict disease risk for a single patient.

    Args:
        patient_data  : dict of raw feature values (same as EHR dataset columns)
        pipeline_data : dict returned by train pipeline (contains models, scaler, etc.)
        model_name    : which trained model to use

    Returns:
        dict with prediction, probability, and top risk factors
    """
    from preprocessing import engineer_features, NUMERIC_FEATURES

    model     = pipeline_data["trained_models"][model_name].best_estimator_
    scaler    = pipeline_data["scaler"]
    imputer   = pipeline_data["imputer"]
    feat_names = pipeline_data["feature_names"]

    # Build a single-row DataFrame
    df = pd.DataFrame([patient_data])

    # Engineer features
    df = engineer_features(df)
    df = df.reindex(columns=feat_names)

    # Impute + scale
    df_imp = pd.DataFrame(imputer.transform(df), columns=feat_names)
    scale_cols = [c for c in NUMERIC_FEATURES + ["pulse_pressure", "chol_ratio"]
                  if c in feat_names]
    df_imp[scale_cols] = scaler.transform(df_imp[scale_cols])

    X = df_imp.values
    pred  = model.predict(X)[0]
    proba = model.predict_proba(X)[0]

    # Feature importances (RF only)
    top_factors = []
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        top_idx = np.argsort(importances)[::-1][:5]
        top_factors = [
            (feat_names[i], float(importances[i]))
            for i in top_idx
        ]

    return {
        "prediction":     int(pred),
        "label":          RISK_LABELS[pred],
        "icon":           RISK_COLORS[pred],
        "prob_low_risk":  float(proba[0]),
        "prob_high_risk": float(proba[1]),
        "model_used":     model_name,
        "top_risk_factors": top_factors,
    }


def print_risk_report(result: dict, patient_id: str = "P001") -> None:
    """Print a formatted risk report for a patient."""
    print("\n" + "═" * 55)
    print(f"  PATIENT RISK REPORT  |  ID: {patient_id}")
    print("═" * 55)
    print(f"  Prediction   : {result['icon']}  {result['label']}")
    print(f"  Confidence   : {max(result['prob_low_risk'], result['prob_high_risk']):.1%}")
    print(f"  High-risk prob : {result['prob_high_risk']:.1%}")
    print(f"  Low-risk  prob : {result['prob_low_risk']:.1%}")
    print(f"  Model used   : {result['model_used']}")

    if result["top_risk_factors"]:
        print("\n  Top Contributing Factors:")
        for feat, imp in result["top_risk_factors"]:
            bar = "▓" * int(imp * 200)
            print(f"    {feat:<28} {imp:.4f}  {bar}")
    print("═" * 55 + "\n")


# ── Batch prediction ──────────────────────────────────────────────────────────

def predict_batch(
    df_patients: pd.DataFrame,
    pipeline_data: dict,
    model_name: str = "Random Forest",
) -> pd.DataFrame:
    """
    Run predictions on a batch of patients.

    Returns the input DataFrame with added columns:
        prediction, label, prob_high_risk
    """
    results = []
    for _, row in df_patients.iterrows():
        res = predict_patient(row.to_dict(), pipeline_data, model_name)
        results.append({
            "prediction":     res["prediction"],
            "label":          res["label"],
            "prob_high_risk": res["prob_high_risk"],
        })

    out = df_patients.copy().reset_index(drop=True)
    out = pd.concat([out, pd.DataFrame(results)], axis=1)
    return out
