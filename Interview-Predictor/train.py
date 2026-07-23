"""
train.py
--------
Trains and compares several classifiers for interview-selection prediction:
    - Logistic Regression
    - Decision Tree
    - Random Forest
    - Gradient Boosting (sklearn) -- used as a drop-in stand-in for XGBoost
    - XGBoost (used automatically if the `xgboost` package is installed)

For each model we compute Accuracy, Precision, Recall, F1, a Confusion
Matrix, and ROC data. The best model (by F1-score) is saved to
model/best_model.pkl along with the scaler, feature list, feature
importances, and a metrics.json report the frontend dashboard reads from.

Run:
    python train.py
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
    auc,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "interview_data.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)

FEATURES = [
    "CGPA", "Tenth_Percentage", "Twelfth_Percentage",
    "DSA_Score", "Programming_Score", "Aptitude_Score", "Communication_Score",
    "Projects_Completed", "Internships_Completed", "Certifications",
    "Hackathons_Participated", "Coding_Contest_Rating", "Mock_Interview_Score",
    "Confidence_Level", "Teamwork_Score", "Leadership_Score",
    "Resume_Score", "LinkedIn_Score", "GitHub_Score",
]
TARGET = "Selected"


def load_data():
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def build_models():
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.08, random_state=42
        ),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.08,
            subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
            random_state=42, use_label_encoder=False,
        )
    return models


def evaluate(model, X_test_scaled, y_test):
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    cm = confusion_matrix(y_test, y_pred).tolist()
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)

    # Downsample ROC points for compact JSON (frontend chart doesn't need thousands)
    idx = np.linspace(0, len(fpr) - 1, min(60, len(fpr))).astype(int)

    return {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "confusion_matrix": cm,
        "roc_auc": round(float(roc_auc), 4),
        "roc_curve": {
            "fpr": [round(float(fpr[i]), 4) for i in idx],
            "tpr": [round(float(tpr[i]), 4) for i in idx],
        },
    }


def main():
    X_train, X_test, y_train, y_test = load_data()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = build_models()
    results = {}
    fitted = {}

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        fitted[name] = model
        results[name] = evaluate(model, X_test_scaled, y_test)
        print(f"{name:20s}  Acc={results[name]['accuracy']:.3f}  "
              f"F1={results[name]['f1']:.3f}  AUC={results[name]['roc_auc']:.3f}")

    best_name = max(results, key=lambda n: results[n]["f1"])
    best_model = fitted[best_name]
    print(f"\nBest model (by F1): {best_name}")

    # ---- Feature importance for the best model ----
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
    elif hasattr(best_model, "coef_"):
        importances = np.abs(best_model.coef_[0])
    else:
        importances = np.zeros(len(FEATURES))

    importances = importances / importances.sum()
    feature_importance = sorted(
        [{"feature": f, "importance": round(float(i), 4)}
         for f, i in zip(FEATURES, importances)],
        key=lambda d: -d["importance"],
    )

    # ---- Save artifacts ----
    with open(MODEL_DIR / "best_model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    with open(MODEL_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(MODEL_DIR / "features.json", "w") as f:
        json.dump(FEATURES, f)

    metrics_report = {
        "best_model": best_name,
        "xgboost_available": HAS_XGB,
        "results": results,
        "feature_importance": feature_importance,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }
    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump(metrics_report, f, indent=2)

    # ---- Reference set of selected candidates (for "compare with selected" feature) ----
    selected_df = pd.concat([X_train, y_train], axis=1)
    selected_df = selected_df[selected_df[TARGET] == 1][FEATURES]
    selected_df.mean().round(2).to_json(MODEL_DIR / "selected_profile_avg.json")

    print(f"\nSaved model + scaler + metrics to {MODEL_DIR}/")


if __name__ == "__main__":
    main()
