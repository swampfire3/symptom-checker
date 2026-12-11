"""Flask web application for HumanAware, an educational symptom checker."""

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


def _render_index(symptoms=None, **context):
    # After a check, the caller passes the symptom list from the same bundle
    # that scored it, so a retrain mid-request cannot mix two models.
    model_available = True
    if symptoms is None:
        try:
            symptoms = predictor.symptoms
        except ModelNotReadyError:
            symptoms = []
            model_available = False
    return render_template(
        "index.html",
        symptoms=symptoms,
        model_available=model_available,
        **context,
    )


# The model has 131 symptoms; anything far beyond that is not a real check,
# and an unbounded list would let one request tie up a worker.
MAX_SYMPTOMS = 200


def _read_symptoms():
    """Return the submitted symptom list from a JSON or form request."""
    if request.is_json:
        data = request.get_json(silent=True)
        selected = data.get("symptoms", []) if isinstance(data, dict) else []
    else:
        selected = request.form.getlist("symptoms")
    if isinstance(selected, str):
        selected = [selected]
    if not isinstance(selected, list) or not selected:
        raise CheckError("Select at least one symptom.", 400)
    if len(selected) > MAX_SYMPTOMS:
        raise CheckError(f"Select at most {MAX_SYMPTOMS} symptoms.", 400)
    return selected


def _metadata(call, fallback):
    """Run a display-only lookup; a broken supporting file must not fail a check."""
    try:
        return call()
    except Exception:  # noqa: BLE001 - metadata is optional by design
        app.logger.exception("Supporting metadata unavailable")
        return fallback


def _is_urgent(care):
    return care["kind"] == "emergency" or care.get("reason") == "emergency-low-confidence"


def _wants_followups(care):
    """Follow-ups are offered only on uncertain, non-urgent results."""
    return care["kind"] == "uncertain" and not _is_urgent(care)


def _run_check(selected):
    """Run the model and every gate once; shared by the page, JSON, and PDF."""
    try:
        analysis = predictor.analyze(
            selected,
            k=3,
            want_followups=lambda predictions, model_name: _wants_followups(
                build_care(predictions, model_name)
            ),
        )
    except ModelNotReadyError as exc:
        raise CheckError(str(exc), 503) from exc
    except ValueError as exc:
        raise CheckError(str(exc), 400, selected=selected) from exc

    predictions = analysis["predictions"]
    care = build_care(predictions, analysis["model_name"])
    # Any urgent-care message, even a low-scoring one, must stay the only
    # thing to act on: no severity band and no "add more symptoms" prompts.
    urgent = _is_urgent(care)
    # Descriptions, tips, and weights describe the bundled dataset only; a
    # model trained on another dataset gets none of them.
    matches = _metadata(
        lambda: disease_info.matches(analysis.get("dataset_sha256")), False
    )
    details = {"descriptions": {}, "precautions": None}
    severity = None
    if matches:
        details = _metadata(lambda: disease_info.details(predictions, care), details)
        if not urgent:
            severity = _metadata(lambda: disease_info.severity(selected), None)
    followups = None
    if _wants_followups(care):
        followups = analysis.get("followups") or None
    return {
        "model_name": analysis["model_name"],
        "trained_at": analysis.get("trained_at"),
        "symptoms": analysis.get("symptoms"),
        "predictions": predictions,
        "care": care,
        "descriptions": details["descriptions"],
        "precautions": details["precautions"],
        "severity": severity,
        "explanation": analysis.get("explanation"),
        "followups": followups,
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
    shown = {
        key: value for key, value in result.items()
        if key not in ("model_name", "trained_at", "symptoms")
    }
    if request.is_json:
        return jsonify(
            prediction=predictions[0]["label"] if predictions else None,
            **shown,
        )
    return _render_index(symptoms=result["symptoms"], selected_symptoms=selected, **shown)


@app.post("/report")
def report():
    """Return a PDF of the check for the submitted symptoms. Nothing is stored."""
    try:
        selected = _read_symptoms()
        result = _run_check(selected)
    except CheckError as error:
        return _error_response(error)

    generated_at = datetime.now().astimezone()
    pdf = build_report_pdf(
        selected,
        result,
        generated_at=generated_at,
        model_label=display_name(result["model_name"]),
        trained_at=result["trained_at"],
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
