"""
app.py
------
Flask backend for the Interview Selection Predictor.

Endpoints:
    GET  /                     -> main UI
    POST /api/predict          -> full prediction for a candidate profile
    POST /api/whatif           -> re-score after changing one feature
    GET  /api/metrics          -> model comparison metrics (for dashboard)
    POST /api/compare          -> candidate vs. average selected candidate
    GET  /api/features         -> ordered feature list + benchmarks (for the form)
"""

from flask import Flask, jsonify, render_template, request

import predict as pr

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/model-room")
def model_room():
    return render_template("model_room.html")


@app.route("/api/features")
def api_features():
    return jsonify({
        "features": pr.FEATURES,
        "benchmarks": pr.FEATURE_BENCHMARKS,
        "top_importance": pr.TOP_IMPORTANCE_FEATURES,
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():
    profile = request.get_json(force=True)
    try:
        result = pr.full_prediction(profile)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/whatif", methods=["POST"])
def api_whatif():
    body = request.get_json(force=True)
    profile = body.get("profile", {})
    feature = body.get("feature")
    new_value = body.get("new_value")
    try:
        result = pr.what_if(profile, feature, float(new_value))
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/compare", methods=["POST"])
def api_compare():
    profile = request.get_json(force=True)
    try:
        result = pr.compare_to_selected(profile)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/metrics")
def api_metrics():
    return jsonify(pr.METRICS)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
