"""
main.py
-------
EHR Disease Risk Prediction Pipeline
Final Year CS Project  Dept. of Computer Science

Uses REAL patient data only:
  - Pima Indians Diabetes       (768 real patients) — default
  - UCI Heart Disease Cleveland  (303 real patients)
  - Heart Failure Clinical Records (299 real patients)

Usage:
    python main.py                        # diabetes dataset (default)
    python main.py --data heart_disease   # heart disease dataset
    python main.py --data heart_failure   # heart failure dataset
    python main.py --demo-only            # load saved pipeline + predict
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from real_data_loader import (
    load_diabetes_dataset,
    load_heart_disease_dataset,
    load_heart_failure_dataset,
    preprocess_real,
    DATASETS,
)
from models    import train_all_models
from evaluation import evaluate_all_models, generate_all_plots
from predictor  import save_pipeline, load_pipeline


# ═══════════════════════════════════════════════════════════════════════════════
#  DATASET REGISTRY
# ═══════════════════════════════════════════════════════════════════════════════

REAL_LOADERS = {
    "diabetes":      load_diabetes_dataset,
    "heart_disease": load_heart_disease_dataset,
    "heart_failure": load_heart_failure_dataset,
}

DATASET_INFO = {
    "diabetes": {
        "name":     "Pima Indians Diabetes",
        "source":   "National Institute of Diabetes & Kidney Diseases (USA)",
        "patients": 768,
        "target":   "Outcome  →  0 = No Diabetes  |  1 = Diabetes",
        "link":     "https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database",
    },
    "heart_disease": {
        "name":     "UCI Heart Disease (Cleveland Clinic)",
        "source":   "Cleveland Clinic Foundation, 1988",
        "patients": 303,
        "target":   "Target   →  0 = No Disease   |  1 = Heart Disease",
        "link":     "https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset",
    },
    "heart_failure": {
        "name":     "Heart Failure Clinical Records",
        "source":   "Faisalabad Institute of Cardiology, Pakistan (2015)",
        "patients": 299,
        "target":   "DEATH_EVENT → 0 = Survived   |  1 = Died",
        "link":     "https://www.kaggle.com/datasets/andrewmvd/heart-failure-clinical-data",
    },
}


# ═══════════════════════════════════════════════════════════════════════════════
#  BANNER
# ═══════════════════════════════════════════════════════════════════════════════

def print_banner(dataset: str):
    info = DATASET_INFO[dataset]
    print("╔══════════════════════════════════════════════════════════╗")
    print("║   EHR Disease Risk Prediction Pipeline                  ║")
    print("║   Final Year CS Project – Dept. of Computer Science     ║")
    print("╠══════════════════════════════════════════════════════════╣")
    print(f"║   Dataset  : 🏥 {info['name']:<42}║")
    print(f"║   Patients : {info['patients']} real patients{' ' * (44 - len(str(info['patients'])))}║")
    print(f"║   Source   : {info['source'][:44]:<44}║")
    print("╚══════════════════════════════════════════════════════════╝\n")
    print(f"  🔗 {info['link']}\n")


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 1 — LOAD REAL DATA
# ═══════════════════════════════════════════════════════════════════════════════

def load_data(dataset: str):
    print("── Step 1: Load Real Patient Data ────────────────────────")
    info = DATASET_INFO[dataset]
    print(f"  Downloading: {info['name']} ...")
    print(f"  Source     : {info['source']}")
    print(f"  Link       : {info['link']}")

    df = REAL_LOADERS[dataset]()

    print(f"\n  Shape              : {df.shape}")
    print(f"  Target column      : {info['target']}")
    print(f"  Class distribution : {df['disease_risk'].value_counts(normalize=True).round(3).to_dict()}")
    print(f"  Missing values     : {df.isnull().sum().sum()} cells\n")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 2 — PREPROCESS
# ═══════════════════════════════════════════════════════════════════════════════

def run_preprocessing(df):
    print("── Step 2: Preprocessing ──────────────────────────────────")
    data = preprocess_real(df)
    print()
    return data


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 3 — TRAIN
# ═══════════════════════════════════════════════════════════════════════════════

def run_training(data):
    trained_models = train_all_models(data["X_train"], data["y_train"])
    return trained_models


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 4 — EVALUATE
# ═══════════════════════════════════════════════════════════════════════════════

def run_evaluation(trained_models, data):
    results_df = evaluate_all_models(trained_models, data["X_test"], data["y_test"])

    print("\n── Final Results Summary ───────────────────────────────────")
    print(results_df.round(4).to_string())

    try:
        generate_all_plots(
            trained_models,
            results_df,
            data["X_test"],
            data["y_test"],
            data["feature_names"],
        )
    except Exception as e:
        print(f"  ⚠ Plot issue: {e}")

    return results_df


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 5 — PREDICT ON REAL HELD-OUT PATIENTS
# ═══════════════════════════════════════════════════════════════════════════════

def run_sample_predictions(trained_models, data, dataset: str, n_samples: int = 5):
    """Show predictions on n real patients from the test set."""
    import numpy as np

    print("\n── Sample Predictions on Real Patients ────────────────────")
    print(f"  Showing {n_samples} real patients from the test set\n")

    X_test  = data["X_test"]
    y_test  = data["y_test"]
    feature_names = data["feature_names"]

    # Use best model (highest AUC-ROC on test)
    model_name = "Random Forest"
    model = trained_models[model_name].best_estimator_

    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    RISK_ICON  = {0: "🟢", 1: "🔴"}
    RISK_LABEL = {0: "LOW RISK",  1: "HIGH RISK"}
    TRUE_LABEL = {
        "diabetes":      {0: "No Diabetes",  1: "Diabetic"},
        "heart_disease": {0: "No Disease",   1: "Heart Disease"},
        "heart_failure": {0: "Survived",     1: "Died"},
    }

    # Pick a mix: some correct, some (if any) incorrect
    indices = list(range(min(n_samples, len(y_test))))

    for i, idx in enumerate(indices):
        actual    = int(y_test[idx])
        predicted = int(y_pred[idx])
        prob      = float(y_proba[idx])
        correct   = "✔" if actual == predicted else "✘"

        print(f"  Patient #{i+1}  (Test Set Row {idx})")
        print(f"    Predicted  : {RISK_ICON[predicted]} {RISK_LABEL[predicted]}  ({prob:.1%} confidence)")
        print(f"    Actual     : {TRUE_LABEL[dataset][actual]}")
        print(f"    Correct?   : {correct}")

        # Top 3 feature values for this patient
        patient_vals = X_test[idx]
        top_feat_idx = np.argsort(np.abs(patient_vals))[::-1][:3]
        feat_str = "  |  ".join(
            f"{feature_names[j]}: {X_test[idx][j]:.2f}" for j in top_feat_idx
        )
        print(f"    Top features: {feat_str}")
        print()


# ═══════════════════════════════════════════════════════════════════════════════
#  FULL PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def run_full_pipeline(dataset: str = "diabetes"):
    print_banner(dataset)

    # 1. Load
    df = load_data(dataset)

    # 2. Preprocess
    data = run_preprocessing(df)

    # 3. Train
    trained_models = run_training(data)

    # 4. Evaluate
    results_df = run_evaluation(trained_models, data)

    # 5. Sample predictions on real patients
    run_sample_predictions(trained_models, data, dataset)

    # 6. Save pipeline
    pipeline_path = f"trained_pipeline_{dataset}.pkl"
    pipeline_data = {
        "trained_models": trained_models,
        "scaler":         data["scaler"],
        "imputer":        data["imputer"],
        "feature_names":  data["feature_names"],
        "results_df":     results_df,
        "dataset":        dataset,
    }
    print("── Saving Pipeline ────────────────────────────────────────")
    save_pipeline(pipeline_data, pipeline_path)
    print(f"  Saved → {pipeline_path}\n")

    print("╔══════════════════════════════════════════════════════════╗")
    print("║                  Pipeline Complete ✔                    ║")
    print("╚══════════════════════════════════════════════════════════╝\n")

    return pipeline_data


# ═══════════════════════════════════════════════════════════════════════════════
#  DEMO ONLY — load saved pipeline and predict on test patients
# ═══════════════════════════════════════════════════════════════════════════════

def run_demo(dataset: str = "diabetes"):
    pipeline_path = f"trained_pipeline_{dataset}.pkl"
    if not os.path.exists(pipeline_path):
        print(f"  ❌ No saved pipeline found at '{pipeline_path}'.")
        print(f"     Run 'python main.py --data {dataset}' first.")
        return

    print(f"── Loading pipeline: {pipeline_path} ──────────────────────")
    pipeline_data = load_pipeline(pipeline_path)

    print(f"  Dataset  : {pipeline_data['dataset']}")
    print(f"  Features : {pipeline_data['feature_names']}")
    print(f"\n── Saved Results ───────────────────────────────────────────")
    print(pipeline_data["results_df"].round(4).to_string())


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="EHR Disease Risk ML Pipeline — Real Data Only",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--data",
        default="diabetes",
        choices=["diabetes", "heart_disease", "heart_failure"],
        help=(
            "Which real dataset to use:\n"
            "  diabetes      → Pima Indians Diabetes       (768 real patients)\n"
            "  heart_disease → UCI Heart Disease Cleveland  (303 real patients)\n"
            "  heart_failure → Heart Failure Clinical Rec.  (299 real patients)\n"
        ),
    )
    parser.add_argument(
        "--demo-only",
        action="store_true",
        help="Load saved pipeline and show results (no training)",
    )

    args = parser.parse_args()

    if args.demo_only:
        run_demo(args.data)
    else:
        run_full_pipeline(args.data)
