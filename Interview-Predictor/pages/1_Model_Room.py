"""
pages/1_Model_Room.py
----------------------
Model comparison dashboard for the Streamlit build of Panel.
Streamlit auto-discovers files in pages/ and adds them to the sidebar nav.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import predict as pr

st.set_page_config(page_title="Model Room — Panel", page_icon="📊", layout="wide")

st.title("📊 The Model Room")
st.caption(
    "Five candidate algorithms, evaluated on the same held-out set. "
    "The best performer (by F1-score) is the one scoring candidates on the Assess page."
)

metrics = pr.METRICS
best_model = metrics["best_model"]

# ---------------- Comparison table ----------------
rows = []
for name, r in metrics["results"].items():
    rows.append({
        "Model": name + ("  ⭐ deployed" if name == best_model else ""),
        "Accuracy": f"{r['accuracy']*100:.1f}%",
        "Precision": f"{r['precision']*100:.1f}%",
        "Recall": f"{r['recall']*100:.1f}%",
        "F1-score": f"{r['f1']*100:.1f}%",
        "ROC AUC": f"{r['roc_auc']:.3f}",
    })
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

col1, col2 = st.columns([1.3, 1])

# ---------------- ROC curves ----------------
with col1:
    st.subheader("ROC Curves")
    fig = go.Figure()
    colors = ["#1c2430", "#5c8368", "#b8563b", "#c69a4a", "#7a6fb0"]
    for i, (name, r) in enumerate(metrics["results"].items()):
        fig.add_trace(go.Scatter(
            x=r["roc_curve"]["fpr"], y=r["roc_curve"]["tpr"],
            mode="lines", name=name, line=dict(color=colors[i % len(colors)], width=2),
        ))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance",
                              line=dict(color="#c9c2ae", dash="dash", width=1)))
    fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
                       height=420, legend=dict(orientation="h", yanchor="bottom", y=-0.35))
    st.plotly_chart(fig, use_container_width=True)

# ---------------- Confusion matrix ----------------
with col2:
    st.subheader(f"Confusion Matrix — {best_model}")
    tn, fp = metrics["results"][best_model]["confusion_matrix"][0]
    fn, tp = metrics["results"][best_model]["confusion_matrix"][1]

    m1, m2 = st.columns(2)
    m1.metric("True Negative", tn)
    m2.metric("False Positive", fp)
    m3, m4 = st.columns(2)
    m3.metric("False Negative", fn)
    m4.metric("True Positive", tp)

# ---------------- Feature importance ----------------
st.subheader("Feature Importance — What Actually Moves the Needle")
imp = metrics["feature_importance"]
fig3 = go.Figure(go.Bar(
    x=[d["importance"] * 100 for d in imp][::-1],
    y=[d["feature"].replace("_", " ") for d in imp][::-1],
    orientation="h",
    marker_color="#c69a4a",
))
fig3.update_layout(xaxis_title="Relative importance (%)", height=480)
st.plotly_chart(fig3, use_container_width=True)

st.divider()
st.caption(
    "Data: a synthetic dataset of 20,000 candidate profiles, built so every visible score is a "
    "noisy reflection of one hidden ability, then labelled through a weighted, noise-injected "
    "formula. Models: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and "
    "XGBoost (when installed) trained on an identical 80/20 split."
)
