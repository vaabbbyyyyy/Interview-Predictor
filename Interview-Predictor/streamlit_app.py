"""
streamlit_app.py
-----------------
Streamlit entry point for the Interview Selection Predictor ("Panel").
This is a native-Streamlit rebuild of the Flask app, reusing the same
trained model and prediction logic in predict.py, so it can be deployed
directly to Streamlit Community Cloud.

Run locally:
    streamlit run streamlit_app.py

Pages:
    streamlit_app.py          -> Assess (this file, the home page)
    pages/1_Model_Room.py     -> Model comparison dashboard
"""

import streamlit as st
import plotly.graph_objects as go

import predict as pr

st.set_page_config(page_title="Panel — Interview Selection Predictor", page_icon="🗂️", layout="wide")

# ---------------- Feature form config (mirrors the original web UI) ----------------
FIELD_CONFIG = {
    "Academic": [
        ("CGPA", "CGPA", 4.0, 10.0, 0.1, 7.5),
        ("Tenth_Percentage", "10th Percentage", 40.0, 100.0, 1.0, 82.0),
        ("Twelfth_Percentage", "12th Percentage", 40.0, 100.0, 1.0, 80.0),
    ],
    "Technical": [
        ("DSA_Score", "DSA Score", 0.0, 100.0, 1.0, 65.0),
        ("Programming_Score", "Programming Score", 0.0, 100.0, 1.0, 68.0),
        ("Aptitude_Score", "Aptitude Score", 0.0, 100.0, 1.0, 62.0),
        ("Communication_Score", "Communication Score", 0.0, 100.0, 1.0, 65.0),
        ("Projects_Completed", "Projects Completed", 0.0, 10.0, 1.0, 3.0),
        ("Internships_Completed", "Internships Completed", 0.0, 4.0, 1.0, 1.0),
        ("Certifications", "Certifications", 0.0, 8.0, 1.0, 2.0),
    ],
    "Experience": [
        ("Hackathons_Participated", "Hackathons Participated", 0.0, 10.0, 1.0, 2.0),
        ("Coding_Contest_Rating", "Coding Contest Rating", 800.0, 2400.0, 10.0, 1350.0),
        ("Mock_Interview_Score", "Mock Interview Score", 0.0, 100.0, 1.0, 64.0),
    ],
    "Soft Skills": [
        ("Confidence_Level", "Confidence Level", 0.0, 100.0, 1.0, 63.0),
        ("Teamwork_Score", "Teamwork Score", 0.0, 100.0, 1.0, 65.0),
        ("Leadership_Score", "Leadership Score", 0.0, 100.0, 1.0, 58.0),
    ],
    "Optional": [
        ("Resume_Score", "Resume Score", 0.0, 100.0, 1.0, 60.0),
        ("LinkedIn_Score", "LinkedIn Profile Score", 0.0, 100.0, 1.0, 55.0),
        ("GitHub_Score", "GitHub Activity Score", 0.0, 100.0, 1.0, 55.0),
    ],
}
ALL_FIELDS = {key: (label, lo, hi, step, default)
              for cat in FIELD_CONFIG.values() for key, label, lo, hi, step, default in cat}

st.title("🗂️ Panel — Interview Selection Predictor")
st.caption("Enter a candidate profile to get a selection probability, strengths, and improvement tips.")

left, right = st.columns([1.05, 1], gap="large")

# ---------------- Left: candidate form ----------------
with left:
    st.subheader("Candidate Ledger")
    profile = {}
    with st.form("candidate_form"):
        for category, fields in FIELD_CONFIG.items():
            st.markdown(f"**{category}**")
            cols = st.columns(2)
            for i, (key, label, lo, hi, step, default) in enumerate(fields):
                with cols[i % 2]:
                    profile[key] = st.slider(label, min_value=lo, max_value=hi, step=step,
                                              value=st.session_state.get(key, default), key=key)
            st.markdown("")
        submitted = st.form_submit_button("Evaluate Candidate", use_container_width=True)

# ---------------- Right: verdict ----------------
with right:
    st.subheader("Verdict")
    if submitted or "last_result" in st.session_state:
        if submitted:
            result = pr.full_prediction(profile)
            st.session_state["last_result"] = result
            st.session_state["last_profile"] = profile
        else:
            result = st.session_state["last_result"]
            profile = st.session_state["last_profile"]

        color = "#3f5f49" if result["selected"] else "#8f3f29"

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=result["probability"],
            number={"suffix": "%", "font": {"size": 40}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "bgcolor": "#e2ddd0",
                "borderwidth": 0,
            },
        ))
        fig.update_layout(height=260, margin=dict(l=20, r=20, t=20, b=0))
        st.plotly_chart(fig, use_container_width=True)

        badge_color = "green" if result["selected"] else "red"
        st.markdown(f":{badge_color}[**{result['prediction'].upper()}**]  "
                    f"&nbsp;·&nbsp; scored by *{result['model_used']}*")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**✔ Top Strengths**")
            for s in result["strengths"]:
                st.markdown(f"- {s}")
        with c2:
            st.markdown("**• Before the Interview**")
            for s in result["improvements"]:
                st.markdown(f"- {s}")
    else:
        st.info("Fill in the ledger on the left and press **Evaluate Candidate** to see a verdict.")

# ---------------- What-if analysis ----------------
if "last_result" in st.session_state:
    st.divider()
    st.subheader('"What if?" Analysis')
    st.caption("Nudge one factor and see how the odds move.")

    wi_col1, wi_col2 = st.columns([1, 2])
    profile = st.session_state["last_profile"]
    with wi_col1:
        feature_key = st.selectbox(
            "Feature", options=list(ALL_FIELDS.keys()),
            format_func=lambda k: ALL_FIELDS[k][0],
        )
    label, lo, hi, step, _ = ALL_FIELDS[feature_key]
    with wi_col2:
        new_val = st.slider(f"New value for {label}", min_value=lo, max_value=hi, step=step,
                             value=float(profile.get(feature_key, lo)))

    wi = pr.what_if(profile, feature_key, new_val)
    delta_color = "green" if wi["delta"] >= 0 else "red"
    sign = "+" if wi["delta"] >= 0 else ""
    st.markdown(
        f"**{wi['probability_before']}% → {wi['probability_after']}%**  "
        f"&nbsp; :{delta_color}[({sign}{wi['delta']}pp)]"
    )

    # ---------------- Compare to selected average ----------------
    st.divider()
    st.subheader("You vs. the Selected Average")
    comparison = pr.compare_to_selected(profile)
    labels = [ALL_FIELDS[c["feature"]][0] if c["feature"] in ALL_FIELDS else c["feature"] for c in comparison]

    def normalize(key, val):
        if key not in ALL_FIELDS:
            return val
        _, lo, hi, _, _ = ALL_FIELDS[key]
        return (val - lo) / (hi - lo) * 100

    you = [normalize(c["feature"], c["your_value"]) for c in comparison]
    avg = [normalize(c["feature"], c["selected_avg"]) for c in comparison]

    fig2 = go.Figure()
    fig2.add_bar(y=labels, x=you, name="You", orientation="h", marker_color="#c69a4a")
    fig2.add_bar(y=labels, x=avg, name="Selected avg.", orientation="h", marker_color="#5c8368")
    fig2.update_layout(barmode="group", height=520, xaxis=dict(range=[0, 100], title="normalized scale"),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02))
    st.plotly_chart(fig2, use_container_width=True)
