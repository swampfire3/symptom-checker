from datetime import datetime, timedelta, timezone

import pytest

import app as app_module
from app import app
from src.predictor import Predictor
from src.report import _format_time, _pdf_text, build_report_pdf

WHEN = datetime(2026, 12, 9, 14, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))


def result(kind="specialty", precautions=True, severity=True):
    care = {
        "kind": kind,
        "title": {
            "specialty": "Specialist to read about",
            "emergency": "Urgent care may be appropriate",
            "uncertain": "Not enough confidence for a care suggestion",
        }[kind],
        "specialty": "Urology" if kind == "specialty" else None,
        "message": "The model's top label is Urinary tract infection.",
        "caveat": "Educational mapping, not a referral or medical advice.",
    }
    return {
        "model_name": "random_forest",
        "predictions": [
            {"label": "Urinary tract infection", "probability": 0.81},
            {"label": "Acne", "probability": 0.04},
        ],
        "care": care,
        "descriptions": {"Urinary tract infection": "An infection of the urinary tract."},
        "precautions": (
            {"label": "Urinary tract infection", "items": ["Drink plenty of water"],
             "note": "General tips copied from the dataset."}
            if precautions else None
        ),
        "severity": (
            {"level": "high", "max_weight": 6, "total": 10,
             "scored": [{"symptom": "continuous_feel_of_urine", "weight": 6}],
             "unscored": [], "note": "Not a triage score."}
            if severity else None
        ),
        "explanation": {
            "label": "Urinary tract infection",
            "score": 0.81,
            "contributions": [
                {"symptom": "bladder_discomfort", "delta": 0.52, "without": 0.29, "width": 1.0},
                {"symptom": "itching", "delta": -0.1, "without": 0.91, "width": 0.2},
            ],
        },
        "followups": None,
    }


def render(data, selected=("bladder_discomfort", "continuous_feel_of_urine")):
    """Build an uncompressed PDF and unescape brackets so text is searchable."""
    pdf = build_report_pdf(
        list(selected), data, generated_at=WHEN,
        model_label="Random forest", trained_at="2026-12-09T07:00:00+00:00",
        compress=False,
    )
    return pdf.replace(b"\\(", b"(").replace(b"\\)", b")")


def test_report_is_a_pdf_with_every_section():
    pdf = render(result())
    assert pdf.startswith(b"%PDF")
    for text in (
        b"HumanAware - Symptom Check Report", b"Not medical advice", b"Symptoms entered (2)",
        b"Bladder Discomfort", b"Specialist to read about", b"Urology",
        b"Top dataset labels", b"81.0%", b"Why Urinary tract infection?",
        b"+52 pts", b"-10 pts", b"General tips for Urinary tract infection",
        b"Drink plenty of water", b"Symptom severity", b"About the top labels",
        b"An infection of the urinary tract.", b"Random forest", b"2026-12-09",
        b"UTC+05:30",
    ):
        assert text in pdf, text


def test_emergency_report_has_no_tips_or_severity():
    pdf = render(result("emergency", precautions=False, severity=False))
    assert b"Urgent care may be appropriate" in pdf
    assert b"General tips" not in pdf
    assert b"Symptom severity" not in pdf


def test_uncertain_report_has_no_tips():
    pdf = render(result("uncertain", precautions=False))
    assert b"Not enough confidence" in pdf
    assert b"General tips" not in pdf
    assert b"Urology" not in pdf


def test_compressed_output_is_smaller_but_still_a_pdf():
    compressed = build_report_pdf(["cough"], result(), generated_at=WHEN)
    assert compressed.startswith(b"%PDF")
    assert len(compressed) < len(render(result()))


@pytest.mark.parametrize(
    ("raw", "clean"),
    [("−10 pts", "-10 pts"), ("a · b", "a | b"), ("x…", "x..."), ("→", "->")],
)
def test_pdf_text_maps_symbols_to_plain_text(raw, clean):
    assert _pdf_text(raw) == clean


def test_pdf_text_never_raises_on_unsupported_characters():
    assert _pdf_text("fever 你好") == "fever ??"
    assert render({**result(), "descriptions": {"Urinary tract infection": "你好"}})


def test_time_uses_a_portable_offset():
    assert _format_time(WHEN) == "09 Dec 2026, 14:00 (UTC+05:30)"
    assert _format_time(datetime(2026, 1, 2, 3, 4)) == "02 Jan 2026, 03:04"


# Route tests


class StubPredictor:
    symptoms = ["bladder_discomfort", "continuous_feel_of_urine"]
    model_name = "random_forest"

    def analyze(self, selected_symptoms, k=3, **_):
        unknown = set(selected_symptoms) - set(self.symptoms)
        if unknown:
            raise ValueError("Unknown symptom(s): " + ", ".join(sorted(unknown)))
        return {
            "model_name": self.model_name,
            "predictions": [{"label": "Urinary tract infection", "probability": 0.81}],
            "explanation": None,
            "followups": [],
        }


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_module, "predictor", StubPredictor())
    app.config["TESTING"] = True
    return app.test_client()


def test_report_route_downloads_a_pdf(client):
    response = client.post(
        "/report", data={"symptoms": ["bladder_discomfort", "continuous_feel_of_urine"]}
    )
    assert response.status_code == 200
    assert response.mimetype == "application/pdf"
    assert response.data.startswith(b"%PDF")
    disposition = response.headers["Content-Disposition"]
    assert disposition.startswith("attachment;")
    assert "symptom-report-" in disposition and disposition.endswith(".pdf")
    assert response.headers["Cache-Control"] == "no-store"


def test_report_route_accepts_json(client):
    response = client.post("/report", json={"symptoms": ["bladder_discomfort"]})
    assert response.status_code == 200
    assert response.mimetype == "application/pdf"


def test_report_route_rejects_empty_and_unknown_symptoms(client):
    assert client.post("/report", data={}).status_code == 400
    assert client.post("/report", json={"symptoms": []}).status_code == 400
    response = client.post("/report", data={"symptoms": ["not_a_symptom"]})
    assert response.status_code == 400
    assert b"Unknown symptom" in response.data


def test_report_route_without_a_model_returns_503(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "predictor", Predictor(tmp_path / "missing.joblib"))
    app.config["TESTING"] = True
    response = app.test_client().post("/report", json={"symptoms": ["cough"]})
    assert response.status_code == 503


def test_result_page_offers_the_report_with_the_current_symptoms(client):
    body = client.post(
        "/predict", data={"symptoms": ["bladder_discomfort", "continuous_feel_of_urine"]}
    ).data
    assert b'action="/report"' in body
    assert b"Download PDF report" in body
    form = body.split(b'action="/report"')[1].split(b"</form>")[0]
    assert form.count(b'name="symptoms"') == 2
    assert b'value="continuous_feel_of_urine"' in form


def test_empty_page_has_no_report_button(client):
    assert b"Download PDF report" not in client.get("/").data
