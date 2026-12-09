"""Flask web application for the educational symptom checker."""

from flask import Flask, jsonify, render_template, request

from src.care import build_care
from src.dashboard import build_dashboard
from src.disease_info import DiseaseInfo
from src.predictor import ModelNotReadyError, Predictor

app = Flask(__name__)
predictor = Predictor()
disease_info = DiseaseInfo()


@app.template_filter("pts")
def format_points(delta):
    """Format a score change (0-1 scale) as signed percentage points."""
    points = float(delta) * 100
    text = f"{abs(points):.0f}" if abs(points) >= 1 else f"{abs(points):.1f}"
    if text in ("0", "0.0"):
        return "0 pts"
    return f"{'+' if points > 0 else '\u2212'}{text} pts"


def _render_index(**context):
    try:
        symptoms = predictor.symptoms
        model_available = True
    except ModelNotReadyError:
        symptoms = []
        model_available = False
    return render_template(
        "index.html",
        symptoms=symptoms,
        model_available=model_available,
        **context,
    )


@app.get("/")
def index():
    return _render_index()


@app.get("/dashboard")
def dashboard():
    try:
        data = build_dashboard(predictor.bundle())
    except ModelNotReadyError:
        data = None
    return render_template("dashboard.html", data=data)


@app.post("/predict")
def predict():
    if request.is_json:
        data = request.get_json(silent=True) or {}
        selected = data.get("symptoms", [])
    else:
        selected = request.form.getlist("symptoms")
    if isinstance(selected, str):
        selected = [selected]
    if not isinstance(selected, list) or not selected:
        message = "Select at least one symptom."
        if request.is_json:
            return jsonify(error=message), 400
        return _render_index(error=message), 400

    try:
        analysis = predictor.analyze(selected, k=3)
        predictions = analysis["predictions"]
        explanation = analysis.get("explanation")
        care = build_care(predictions, analysis["model_name"])
        # Follow-up questions only help when the model is unsure.
        followups = (
            analysis.get("followups") or None if care["kind"] == "uncertain" else None
        )
        details = disease_info.details(predictions, care)
        # A "low" severity band must never sit beside an urgent-care message.
        severity = (
            None if care["kind"] == "emergency" else disease_info.severity(selected)
        )
    except ModelNotReadyError as exc:
        if request.is_json:
            return jsonify(error=str(exc)), 503
        return _render_index(error=str(exc)), 503
    except ValueError as exc:
        if request.is_json:
            return jsonify(error=str(exc)), 400
        return _render_index(error=str(exc), selected_symptoms=selected), 400

    if request.is_json:
        return jsonify(
            prediction=predictions[0]["label"] if predictions else None,
            predictions=predictions,
            care=care,
            descriptions=details["descriptions"],
            precautions=details["precautions"],
            severity=severity,
            explanation=explanation,
            followups=followups,
        )
    return _render_index(
        selected_symptoms=selected,
        predictions=predictions,
        care=care,
        descriptions=details["descriptions"],
        precautions=details["precautions"],
        severity=severity,
        explanation=explanation,
        followups=followups,
    )


if __name__ == "__main__":
    app.run(debug=True)
