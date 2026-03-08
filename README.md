# EHR Disease Risk Prediction Pipeline
### Final Year CS Project – Dept. of Computer Science

> **"Enhancing Electronic Health Records with Machine Learning for Predictive Healthcare"**

---

## Overview

A complete, production-ready Python ML pipeline that predicts disease risk
(diabetes, heart disease, hypertension) from Electronic Health Record (EHR)
features using three classifiers:

| Model | Tuning | Target AUC |
|---|---|---|
| Logistic Regression | GridSearchCV (C, penalty) | ≥ 0.85 |
| Support Vector Machine | GridSearchCV (C, kernel, gamma) | ≥ 0.85 |
| Random Forest | GridSearchCV (n_estimators, depth, features) | ≥ 0.85 |

---

## Project Structure

```
ehr_ml_pipeline/
├── main.py              # Entry point – run this
├── data_generator.py    # Synthetic EHR dataset (replace with real data)
├── preprocessing.py     # Cleaning, feature engineering, train/val/test split
├── models.py            # Model definitions + hyperparameter grids
├── evaluation.py        # Metrics + all plots
├── predictor.py         # Inference on new patients + risk reports
├── requirements.txt
└── plots/               # Auto-generated visualisations
    ├── roc_curves.png
    ├── confusion_matrices.png
    ├── metrics_comparison.png
    └── feature_importance.png
```

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run full pipeline (train + evaluate + demo)
python main.py

# Run demo predictions only (uses saved pipeline)
python main.py --demo-only
```

---

## Features Used

**Demographics:** age, gender, BMI  
**Vitals:** systolic/diastolic BP, heart rate, temperature  
**Lab Results:** glucose, HbA1c, cholesterol, LDL, HDL, triglycerides, creatinine, WBC  
**Lifestyle:** smoking status, physical activity, alcohol units  
**Engineered:** pulse pressure, cholesterol ratio, obesity flag, HTN stage, diabetes proxy, sedentary flag

---

## Evaluation Metrics

- **Accuracy** – overall correctness  
- **Precision** – of predicted high-risk, how many truly are  
- **Recall** – of actual high-risk patients, how many were caught  
- **F1-Score** – harmonic mean of precision and recall  
- **AUC-ROC** – area under the ROC curve (primary metric)

---

## Using Real Data

Replace `data_generator.py` with your actual data loader.
Your DataFrame must include the columns listed in `preprocessing.py`
under `NUMERIC_FEATURES` and `CATEGORICAL_FEATURES`,
plus a `disease_risk` target column (0 = low, 1 = high).

```python
import pandas as pd
from preprocessing import preprocess

df = pd.read_csv("your_ehr_data.csv")
data = preprocess(df)
```

---

## Predicting a New Patient

```python
from predictor import load_pipeline, predict_patient, print_risk_report

pipeline = load_pipeline("trained_pipeline.pkl")

patient = {
    "age": 58, "gender": 1, "bmi": 31.4,
    "systolic_bp": 148, "diastolic_bp": 94, "heart_rate": 82,
    "temperature": 98.8, "glucose": 138, "hba1c": 7.1,
    "cholesterol": 245, "ldl": 165, "hdl": 38,
    "triglycerides": 220, "creatinine": 1.3, "wbc": 8.5,
    "smoking_status": 2, "physical_activity_days": 1,
    "alcohol_units_per_week": 12,
}

result = predict_patient(patient, pipeline, model_name="Random Forest")
print_risk_report(result, patient_id="PT-001")
```
# EHR-Prediction
