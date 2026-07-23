"""
predict.py
----------
Loads the trained model/scaler and turns a raw candidate profile (dict)
into:
    - Selection probability
    - Prediction (Likely Selected / Likely Not Selected)
    - Top strengths
    - Areas to improve
    - "What-if" re-scoring when one feature is changed

Can be run standalone for a quick CLI check, or imported by app.py.
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

with open(MODEL_DIR / "best_model.pkl", "rb") as f:
    MODEL = pickle.load(f)
with open(MODEL_DIR / "scaler.pkl", "rb") as f:
    SCALER = pickle.load(f)
with open(MODEL_DIR / "features.json") as f:
    FEATURES = json.load(f)
with open(MODEL_DIR / "metrics.json") as f:
    METRICS = json.load(f)
with open(MODEL_DIR / "selected_profile_avg.json") as f:
    SELECTED_AVG = json.load(f)

# Benchmarks used to decide "strength" vs "needs improvement" per feature.
# (good_threshold on a 0-100-ish scale, or absolute for count-like features)
FEATURE_BENCHMARKS = {
    "CGPA": {"good": 8.0, "label": "CGPA", "unit": ""},
    "Tenth_Percentage": {"good": 80, "label": "10th percentage", "unit": "%"},
    "Twelfth_Percentage": {"good": 80, "label": "12th percentage", "unit": "%"},
    "DSA_Score": {"good": 70, "label": "DSA skills", "unit": ""},
    "Programming_Score": {"good": 70, "label": "Programming skills", "unit": ""},
    "Aptitude_Score": {"good": 65, "label": "Aptitude", "unit": ""},
    "Communication_Score": {"good": 65, "label": "Communication", "unit": ""},
    "Projects_Completed": {"good": 3, "label": "Project portfolio", "unit": ""},
    "Internships_Completed": {"good": 1, "label": "Internship experience", "unit": ""},
    "Certifications": {"good": 2, "label": "Certifications", "unit": ""},
    "Hackathons_Participated": {"good": 2, "label": "Hackathon experience", "unit": ""},
    "Coding_Contest_Rating": {"good": 1400, "label": "Coding contest rating", "unit": ""},
    "Mock_Interview_Score": {"good": 65, "label": "Mock interview performance", "unit": ""},
    "Confidence_Level": {"good": 65, "label": "Confidence", "unit": ""},
    "Teamwork_Score": {"good": 65, "label": "Teamwork", "unit": ""},
    "Leadership_Score": {"good": 60, "label": "Leadership", "unit": ""},
    "Resume_Score": {"good": 65, "label": "Resume quality", "unit": ""},
    "LinkedIn_Score": {"good": 60, "label": "LinkedIn profile", "unit": ""},
    "GitHub_Score": {"good": 60, "label": "GitHub activity", "unit": ""},
}

TOP_IMPORTANCE_FEATURES = [d["feature"] for d in METRICS["feature_importance"][:8]]


def _vector_from_profile(profile: dict) -> pd.DataFrame:
    row = {f: float(profile.get(f, 0)) for f in FEATURES}
    return pd.DataFrame([row], columns=FEATURES)


def predict_probability(profile: dict) -> float:
    X = _vector_from_profile(profile)
    X_scaled = SCALER.transform(X)
    proba = MODEL.predict_proba(X_scaled)[0][1]
    return float(proba)


def strengths_and_improvements(profile: dict, top_n=4):
    strengths, improvements = [], []
    # Rank by how important the feature is to the model, so we highlight
    # what actually moves the needle rather than every field.
    for feat in TOP_IMPORTANCE_FEATURES:
        bench = FEATURE_BENCHMARKS.get(feat)
        if not bench:
            continue
        val = float(profile.get(feat, 0))
        if val >= bench["good"]:
            strengths.append(f"Strong {bench['label']}")
        else:
            improvements.append(f"Improve {bench['label']}")

    if not improvements:
        improvements.append("Keep refreshing certifications and recent project work")
    if not strengths:
        strengths.append("Consistent, well-rounded profile")

    return strengths[:top_n], improvements[:top_n]


def full_prediction(profile: dict):
    proba = predict_probability(profile)
    strengths, improvements = strengths_and_improvements(profile)
    return {
        "probability": round(proba * 100, 1),
        "prediction": "Likely Selected" if proba >= 0.5 else "Likely Not Selected",
        "selected": bool(proba >= 0.5),
        "strengths": strengths,
        "improvements": improvements,
        "model_used": METRICS["best_model"],
    }


def what_if(profile: dict, feature: str, new_value: float):
    """Return probability before/after changing a single feature."""
    if feature not in FEATURES:
        raise ValueError(f"Unknown feature: {feature}")
    before = predict_probability(profile)
    changed = dict(profile)
    changed[feature] = new_value
    after = predict_probability(changed)
    return {
        "feature": feature,
        "before_value": profile.get(feature, 0),
        "after_value": new_value,
        "probability_before": round(before * 100, 1),
        "probability_after": round(after * 100, 1),
        "delta": round((after - before) * 100, 1),
    }


def compare_to_selected(profile: dict):
    comparison = []
    for feat in FEATURES:
        comparison.append({
            "feature": feat,
            "your_value": float(profile.get(feat, 0)),
            "selected_avg": float(SELECTED_AVG.get(feat, 0)),
        })
    return comparison


if __name__ == "__main__":
    sample = {
        "CGPA": 8.4, "Tenth_Percentage": 88, "Twelfth_Percentage": 85,
        "DSA_Score": 78, "Programming_Score": 82, "Aptitude_Score": 70,
        "Communication_Score": 75, "Projects_Completed": 4,
        "Internships_Completed": 1, "Certifications": 3,
        "Hackathons_Participated": 2, "Coding_Contest_Rating": 1550,
        "Mock_Interview_Score": 74, "Confidence_Level": 72,
        "Teamwork_Score": 70, "Leadership_Score": 60,
        "Resume_Score": 70, "LinkedIn_Score": 60, "GitHub_Score": 65,
    }
    print(json.dumps(full_prediction(sample), indent=2))
