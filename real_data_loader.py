"""
real_data_loader.py
--------------------
Downloads and prepares 3 real patient datasets from the internet:

  1. Pima Indians Diabetes Dataset
     → 768 real female patients, National Institute of Diabetes & Kidney Diseases
     → Link: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database

  2. UCI Heart Disease Dataset (Cleveland)
     → 303 real patients, Cleveland Clinic Foundation
     → Link: https://archive.ics.uci.edu/dataset/45/heart+disease

  3. Heart Failure Clinical Records
     → 299 real patients, Faisalabad Institute of Cardiology (Pakistan)
     → Link: https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records

All 3 datasets are:
  - Publicly available and free
  - Licensed under Creative Commons (CC BY 4.0)
  - Widely used in medical ML research

Usage:
    python real_data_loader.py
"""

import pandas as pd
import numpy as np
import os

# ── Download URLs (direct CSV links, no login needed) ─────────────────────────

DATASETS = {
    "diabetes": {
        "url": "https://raw.githubusercontent.com/npradaschnor/Pima-Indians-Diabetes-Dataset/master/diabetes.csv",
        "description": "Pima Indians Diabetes — 768 real patients (National Institute of Diabetes)",
        "kaggle_link": "https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database",
        "uci_link":    "https://archive.ics.uci.edu/dataset/34/diabetes",
    },
    "heart_disease": {
        "url": "https://raw.githubusercontent.com/dsrscientist/dataset1/master/heart_disease.csv",
        "description": "UCI Heart Disease Cleveland — 303 real patients (Cleveland Clinic Foundation)",
        "kaggle_link": "https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset",
        "uci_link":    "https://archive.ics.uci.edu/dataset/45/heart+disease",
    },
    "heart_failure": {
        "url": "https://raw.githubusercontent.com/dsrscientist/dataset1/master/heart_failure_clinical_records_dataset.csv",
        "description": "Heart Failure Clinical Records — 299 real patients (Faisalabad, Pakistan)",
        "kaggle_link": "https://www.kaggle.com/datasets/andrewmvd/heart-failure-clinical-data",
        "uci_link":    "https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records",
    },
}


# ── Loaders ───────────────────────────────────────────────────────────────────

def load_diabetes_dataset() -> pd.DataFrame:
    """
    Pima Indians Diabetes Dataset
    ─────────────────────────────
    768 female patients aged 21+, Pima Indian heritage
    Originally from: National Institute of Diabetes and Digestive and Kidney Diseases

    Features:
        Pregnancies      - number of times pregnant
        Glucose          - plasma glucose concentration (mg/dL)
        BloodPressure    - diastolic blood pressure (mm Hg)
        SkinThickness    - triceps skin fold thickness (mm)
        Insulin          - 2-hour serum insulin (mu U/ml)
        BMI              - body mass index
        DiabetesPedigreeFunction - diabetes hereditary likelihood
        Age              - age in years
        Outcome          - 0=no diabetes, 1=diabetes  ← TARGET
    """
    url = DATASETS["diabetes"]["url"]
    print(f"  📥 Downloading: Pima Indians Diabetes Dataset...")
    print(f"     Source: {DATASETS['diabetes']['kaggle_link']}")

    df = pd.read_csv(url)

    # Replace biologically impossible zeros with NaN (will be imputed later)
    zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    df[zero_cols] = df[zero_cols].replace(0, np.nan)

    # Standardise column names to match our pipeline
    df = df.rename(columns={
        "Pregnancies":               "pregnancies",
        "Glucose":                   "glucose",
        "BloodPressure":             "diastolic_bp",
        "SkinThickness":             "skin_thickness",
        "Insulin":                   "insulin",
        "BMI":                       "bmi",
        "DiabetesPedigreeFunction":  "diabetes_pedigree",
        "Age":                       "age",
        "Outcome":                   "disease_risk",
    })

    print(f"  ✔ Loaded {len(df)} patients | {df['disease_risk'].sum()} diabetic ({df['disease_risk'].mean():.1%})")
    return df


def load_heart_disease_dataset() -> pd.DataFrame:
    """
    UCI Heart Disease Dataset (Cleveland Clinic)
    ─────────────────────────────────────────────
    303 patients, Cleveland Clinic Foundation, 1988
    Most widely used heart disease dataset in ML research

    Features (14 key ones used):
        age        - age in years
        sex        - 1=male, 0=female
        cp         - chest pain type (0-3)
        trestbps   - resting blood pressure (mm Hg)
        chol       - serum cholesterol (mg/dl)
        fbs        - fasting blood sugar > 120 mg/dl (1=true)
        restecg    - resting ECG results (0-2)
        thalach    - maximum heart rate achieved
        exang      - exercise induced angina (1=yes)
        oldpeak    - ST depression induced by exercise
        slope      - slope of peak exercise ST segment
        ca         - number of major vessels coloured by fluoroscopy
        thal       - thalassemia type
        target     - 0=no disease, 1=disease  ← TARGET
    """
    url = DATASETS["heart_disease"]["url"]
    print(f"\n  📥 Downloading: UCI Heart Disease Dataset (Cleveland)...")
    print(f"     Source: {DATASETS['heart_disease']['kaggle_link']}")

    df = pd.read_csv(url)

    # Standardise target column name
    if "target" in df.columns:
        df = df.rename(columns={"target": "disease_risk"})
    elif "condition" in df.columns:
        df = df.rename(columns={"condition": "disease_risk"})

    # Binarise (original has 0-4, we want 0 vs 1+)
    df["disease_risk"] = (df["disease_risk"] > 0).astype(int)

    # Rename key columns to our standard names
    rename_map = {
        "sex":      "gender",
        "trestbps": "systolic_bp",
        "chol":     "cholesterol",
        "thalach":  "max_heart_rate",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    print(f"  ✔ Loaded {len(df)} patients | {df['disease_risk'].sum()} with heart disease ({df['disease_risk'].mean():.1%})")
    return df


def load_heart_failure_dataset() -> pd.DataFrame:
    """
    Heart Failure Clinical Records
    ───────────────────────────────
    299 patients with heart failure, Faisalabad Institute of Cardiology, Pakistan (2015)
    Published: Chicco & Jurman, BMC Medical Informatics and Decision Making, 2020

    Features:
        age                      - age in years
        anaemia                  - decrease of red blood cells (boolean)
        creatinine_phosphokinase - CPK enzyme level (mcg/L)
        diabetes                 - has diabetes (boolean)
        ejection_fraction        - % blood leaving heart per contraction
        high_blood_pressure      - has hypertension (boolean)
        platelets                - platelets in blood (kiloplatelets/mL)
        serum_creatinine         - creatinine in blood (mg/dL)
        serum_sodium             - sodium in blood (mEq/L)
        sex                      - 1=male, 0=female
        smoking                  - smokes (boolean)
        time                     - follow-up period (days)
        DEATH_EVENT              - 0=survived, 1=died  ← TARGET
    """
    url = DATASETS["heart_failure"]["url"]
    print(f"\n  📥 Downloading: Heart Failure Clinical Records...")
    print(f"     Source: {DATASETS['heart_failure']['kaggle_link']}")

    df = pd.read_csv(url)

    df = df.rename(columns={
        "DEATH_EVENT":            "disease_risk",
        "sex":                    "gender",
        "serum_creatinine":       "creatinine",
        "high_blood_pressure":    "hypertension",
        "ejection_fraction":      "ejection_fraction",
        "creatinine_phosphokinase": "cpk_enzyme",
    })

    print(f"  ✔ Loaded {len(df)} patients | {df['disease_risk'].sum()} deaths ({df['disease_risk'].mean():.1%})")
    return df


# ── Combined loader ───────────────────────────────────────────────────────────

def load_all_real_datasets() -> dict:
    """Download and return all 3 real datasets."""
    print("\n══════════════════════════════════════════════════════════")
    print("   Loading Real Patient Datasets from Public Repositories")
    print("══════════════════════════════════════════════════════════")

    datasets = {}
    loaders = {
        "diabetes":     load_diabetes_dataset,
        "heart_disease": load_heart_disease_dataset,
        "heart_failure": load_heart_failure_dataset,
    }

    for name, loader_fn in loaders.items():
        try:
            datasets[name] = loader_fn()
        except Exception as e:
            print(f"  ❌ Failed to load {name}: {e}")
            print(f"     Please download manually from the link above.")

    print("\n── Summary ────────────────────────────────────────────────")
    total = sum(len(df) for df in datasets.values())
    for name, df in datasets.items():
        print(f"  {name:<20} {len(df):>4} patients | {len(df.columns):>2} features")
    print(f"  {'TOTAL':<20} {total:>4} real patients")
    print("────────────────────────────────────────────────────────────\n")

    return datasets


# ── Train pipeline on real data ───────────────────────────────────────────────

def run_pipeline_on_real_data(dataset_name: str = "diabetes"):
    """
    Run the full ML pipeline on a real dataset.

    Args:
        dataset_name: one of 'diabetes', 'heart_disease', 'heart_failure'
    """
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))

    from preprocessing  import preprocess
    from models         import train_all_models
    from evaluation     import evaluate_all_models, generate_all_plots
    from predictor      import save_pipeline

    loaders = {
        "diabetes":      load_diabetes_dataset,
        "heart_disease": load_heart_disease_dataset,
        "heart_failure": load_heart_failure_dataset,
    }

    if dataset_name not in loaders:
        raise ValueError(f"Unknown dataset: {dataset_name}. Choose from {list(loaders.keys())}")

    print(f"\n╔══════════════════════════════════════════════════════════╗")
    print(f"║  Running ML Pipeline on REAL DATA: {dataset_name:<22}║")
    print(f"╚══════════════════════════════════════════════════════════╝")

    # 1. Load real data
    df = loaders[dataset_name]()

    # 2. Preprocess (handles missing columns gracefully)
    data = preprocess_real(df)

    # 3. Train
    trained_models = train_all_models(data["X_train"], data["y_train"])

    # 4. Evaluate
    results_df = evaluate_all_models(trained_models, data["X_test"], data["y_test"])

    print("\n── Final Results ──────────────────────────────────────────")
    print(results_df.round(4).to_string())

    # 5. Save
    pipeline_data = {
        "trained_models": trained_models,
        "scaler":         data["scaler"],
        "imputer":        data["imputer"],
        "feature_names":  data["feature_names"],
        "results_df":     results_df,
        "dataset":        dataset_name,
    }
    save_pipeline(pipeline_data, f"pipeline_{dataset_name}.pkl")

    return pipeline_data


def preprocess_real(df: pd.DataFrame) -> dict:
    """
    Flexible preprocessor for real datasets.
    Works with whatever columns are available.
    """
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing   import StandardScaler
    from sklearn.impute           import SimpleImputer

    RANDOM_STATE = 42

    # Separate features and target
    y = df["disease_risk"].values
    X = df.drop(columns=["disease_risk"])
    feature_names = X.columns.tolist()

    # Impute missing values
    imputer = SimpleImputer(strategy="mean")
    X_imp = pd.DataFrame(imputer.fit_transform(X), columns=feature_names)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_imp, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Scale
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    print(f"✔ Preprocessing complete")
    print(f"  Train: {len(X_train)} | Test: {len(X_test)} | Features: {len(feature_names)}")

    return {
        "X_train": X_train_s, "y_train": y_train,
        "X_test":  X_test_s,  "y_test":  y_test,
        "feature_names": feature_names,
        "scaler":  scaler,
        "imputer": imputer,
    }


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Real Patient Data Loader")
    parser.add_argument("--dataset", default="diabetes",
                        choices=["diabetes", "heart_disease", "heart_failure", "all"],
                        help="Which real dataset to use")
    parser.add_argument("--info-only", action="store_true",
                        help="Just show dataset info without training")
    args = parser.parse_args()

    if args.info_only or args.dataset == "all":
        load_all_real_datasets()
    else:
        run_pipeline_on_real_data(args.dataset)
