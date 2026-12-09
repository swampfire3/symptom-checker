"""Flask web application for the educational symptom checker."""

from datetime import datetime
from io import BytesIO

from flask import Flask, jsonify, render_template, request, send_file

from src.care import build_care
from src.dashboard import build_dashboard, display_name
from src.disease_info import DiseaseInfo
from src.explain import format_points
from src.predictor import ModelNotReadyError, Predictor
from src.report import build_report_pdf

app = Flask(__name__)
predictor = Predictor()
disease_info = DiseaseInfo()

app.add_template_filter(format_points, "pts")


class CheckError(Exception):
    """A request that cannot be checked, with the status code to return."""

    def __init__(self, message, status, selected=None):
        super().__init__(message)
        self.status = status
        self.selected = selected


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


def _read_symptoms():
    """Return the submitted symptom list from a JSON or form request."""
    if request.is_json:
        data = request.get_json(silent=True) or {}
        selected = data.get("symptoms", [])
    else:
        selected = request.form.getlist("symptoms")
    if isinstance(selected, str):
        selected = [selected]
    if not isinstance(selected, list) or not selected:
        raise CheckError("Select at least one symptom.", 400)
    return selected


def _run_check(selected):
    """Run the model and every gate once; shared by the page, JSON, and PDF."""
    try:
        analysis = predictor.analyze(selected, k=3)
        predictions = analysis["predictions"]
        care = build_care(predictions, analysis["model_name"])
        details = disease_info.details(predictions, care)
    except ModelNotReadyError as exc:
        raise CheckError(str(exc), 503) from exc
    except ValueError as exc:
        raise CheckError(str(exc), 400, selected=selected) from exc
    return {
        "model_name": analysis["model_name"],
        "predictions": predictions,
        "care": care,
        "descriptions": details["descriptions"],
        "precautions": details["precautions"],
        # A "low" severity band must never sit beside an urgent-care message.
        "severity": (
            None if care["kind"] == "emergency" else disease_info.severity(selected)
        ),
        "explanation": analysis.get("explanation"),
        # Follow-up questions only help when the model is unsure.
        "followups": (
            analysis.get("followups") or None if care["kind"] == "uncertain" else None
        ),
    }


def _error_response(error):
    if request.is_json:
        return jsonify(error=str(error)), error.status
    context = {"error": str(error)}
    if error.selected is not None:
        context["selected_symptoms"] = error.selected
    return _render_index(**context), error.status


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
    try:
        selected = _read_symptoms()
        result = _run_check(selected)
    except CheckError as error:
        return _error_response(error)

    predictions = result["predictions"]
    shown = {key: value for key, value in result.items() if key != "model_name"}
    if request.is_json:
        return jsonify(
            prediction=predictions[0]["label"] if predictions else None,
            **shown,
        )
    return _render_index(selected_symptoms=selected, **shown)


@app.post("/report")
def report():
    """Return a PDF of the check for the submitted symptoms. Nothing is stored."""
    try:
        selected = _read_symptoms()
        result = _run_check(selected)
    except CheckError as error:
        return _error_response(error)

    try:
        trained_at = predictor.bundle().get("trained_at")
    except (AttributeError, ModelNotReadyError):
        trained_at = None
    generated_at = datetime.now().astimezone()
    pdf = build_report_pdf(
        selected,
        result,
        generated_at=generated_at,
        model_label=display_name(result["model_name"]),
        trained_at=trained_at,
    )
    response = send_file(
        BytesIO(pdf),
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"symptom-report-{generated_at:%Y-%m-%d}.pdf",
    )
    response.headers["Cache-Control"] = "no-store"
    return response


if __name__ == "__main__":
    app.run(debug=True)
