"""Regression tests for issues found in the whole-project review."""

import pandas as pd
import pytest

import app as app_module
from app import app
from src.dashboard import build_dashboard
from src.disease_info import DiseaseInfo
from src.report import build_report_pdf


class Stub:
    symptoms = ["cough", "high_fever", "itching"]
    model_name = "random_forest"

    def __init__(self, label="Paralysis (brain hemorrhage)", probability=0.2):
        self.label = label
        self.probability = probability

    def analyze(self, selected_symptoms, k=3, **_):
        return {
            "model_name": self.model_name,
            "trained_at": "2026-12-09T07:00:00+00:00",
            "predictions": [{"label": self.label, "probability": self.probability}],
            "explanation": None,
            "followups": [
                {"symptom": "high_fever", "label": self.label, "probability": 0.5, "gain": 0.3}
            ],
        }


@pytest.fixture
def client():
    app.config["TESTING"] = True
    return app.test_client()


# 1. A low-scoring urgent-care label must not get severity or follow-ups.

def test_low_confidence_emergency_hides_severity_and_followups(client, monkeypatch):
    monkeypatch.setattr(app_module, "predictor", Stub())
    body = client.post("/predict", json={"symptoms": ["cough"]}).get_json()
    assert body["care"]["reason"] == "emergency-low-confidence"
    assert body["severity"] is None
    assert body["followups"] is None


def test_ordinary_low_confidence_still_gets_severity_and_followups(client, monkeypatch):
    monkeypatch.setattr(app_module, "predictor", Stub(label="Migraine"))
    body = client.post("/predict", json={"symptoms": ["cough"]}).get_json()
    assert body["care"]["reason"] == "low-confidence"
    assert body["severity"] is not None
    assert body["followups"]


# 2. Broken supporting CSVs degrade to "no extra info", never an error.

def test_unreadable_supporting_files_degrade_quietly(tmp_path):
    for name in ("symptom_Description.csv", "symptom_precaution.csv", "Symptom-severity.csv"):
        (tmp_path / name).write_bytes(b'"unterminated,\n\xff\xfe\x00bad')
    info = DiseaseInfo(tmp_path)
    assert info.description("Alpha") is None
    assert info.precautions("Alpha") == []
    assert info.severity(["cough"]) is None


def test_broken_metadata_does_not_break_a_check(client, monkeypatch, tmp_path):
    def explode(*args, **kwargs):
        raise ValueError("Error tokenizing data")

    monkeypatch.setattr(app_module, "predictor", Stub(label="Migraine", probability=0.9))
    monkeypatch.setattr(app_module.disease_info, "details", explode)
    monkeypatch.setattr(app_module.disease_info, "severity", explode)
    response = client.post("/predict", json={"symptoms": ["cough"]})
    assert response.status_code == 200
    body = response.get_json()
    assert body["prediction"] == "Migraine"
    assert body["descriptions"] == {} and body["precautions"] is None
    assert body["severity"] is None


# 3. The dashboard copes with a bundle that has no dataset metadata.

def test_dashboard_hides_audit_when_dataset_metadata_is_missing(client, monkeypatch):
    class BundleStub:
        def bundle(self):
            return {"model_name": "random_forest", "model": object(),
                    "feature_names": ["cough"], "dataset": None, "metrics": {}}

    assert build_dashboard(BundleStub().bundle())["dataset"] is None
    monkeypatch.setattr(app_module, "predictor", BundleStub())
    response = client.get("/dashboard")
    assert response.status_code == 200
    assert b"Dataset audit" not in response.data


# 4. A JSON body that is not an object is a 400, not a crash.

@pytest.mark.parametrize("route", ["/predict", "/report"])
@pytest.mark.parametrize("payload", [["cough"], "cough", 5])
def test_non_object_json_is_a_bad_request(client, route, payload):
    response = client.post(route, json=payload)
    assert response.status_code == 400
    assert response.get_json()["error"] == "Select at least one symptom."


# 5. The PDF takes the training date from the same snapshot as the scores.

def test_report_uses_trained_at_from_the_analysis(client, monkeypatch):
    stub = Stub(label="Migraine", probability=0.9)
    stub.bundle = lambda: pytest.fail("report must not reload the bundle")
    monkeypatch.setattr(app_module, "predictor", stub)
    response = client.post("/report", json={"symptoms": ["cough"]})
    assert response.status_code == 200


def test_analyze_returns_trained_at():
    from src.predictor import ModelNotReadyError, Predictor

    try:
        analysis = Predictor().analyze(["cough"])
    except ModelNotReadyError:
        pytest.skip("trained model not available")
    assert analysis["trained_at"]


# 6. The PDF lists each symptom once, as the model saw it.

def test_report_deduplicates_symptom_variants():
    result = {"care": {"kind": "uncertain", "title": "t"}, "predictions": []}
    pdf = build_report_pdf(["itching", "ITCHING ", "skin_rash"], result,
                           generated_at=pd.Timestamp("2026-12-09").to_pydatetime(),
                           compress=False)
    pdf = pdf.replace(b"\\(", b"(").replace(b"\\)", b")")
    assert b"Symptoms entered (2)" in pdf
    assert b"Itching, Skin Rash" in pdf


# Sourcery finding: a model trained on another dataset gets no metadata.

def test_model_from_another_dataset_gets_no_descriptions_tips_or_severity(client, monkeypatch):
    class OtherDataset(Stub):
        def analyze(self, selected_symptoms, k=3, **_):
            return {**super().analyze(selected_symptoms, k), "dataset_sha256": "0" * 64}

    monkeypatch.setattr(app_module, "predictor", OtherDataset(label="Migraine", probability=0.9))
    body = client.post("/predict", json={"symptoms": ["cough"]}).get_json()
    assert body["care"]["kind"] == "specialty"
    assert body["descriptions"] == {}
    assert body["precautions"] is None
    assert body["severity"] is None


def test_model_from_the_bundled_dataset_keeps_metadata(client, monkeypatch):
    sha = app_module.disease_info.dataset_sha256

    class SameDataset(Stub):
        def analyze(self, selected_symptoms, k=3, **_):
            return {**super().analyze(selected_symptoms, k), "dataset_sha256": sha}

    monkeypatch.setattr(app_module, "predictor", SameDataset(label="Migraine", probability=0.9))
    body = client.post("/predict", json={"symptoms": ["cough"]}).get_json()
    assert "Migraine" in body["descriptions"]
    assert body["precautions"]["items"]


# Sourcery on #10: the explanation stays collapsed beside an urgent warning.

def test_low_confidence_emergency_collapses_the_explanation(client, monkeypatch):
    class Explaining(Stub):
        def analyze(self, selected_symptoms, k=3, **_):
            result = super().analyze(selected_symptoms, k)
            result["explanation"] = {
                "label": self.label,
                "score": 0.2,
                "contributions": [
                    {"symptom": "cough", "delta": 0.1, "without": 0.1, "width": 1.0}
                ],
            }
            return result

    monkeypatch.setattr(app_module, "predictor", Explaining())
    body = client.post("/predict", data={"symptoms": ["cough"]}).get_data(as_text=True)
    tag = body[body.index('<details class="explain"'):].split(">", 1)[0]
    assert "open" not in tag


# Sourcery on #10: concurrent reloads keep the bundle and its stamp together.

def test_concurrent_loads_share_one_bundle(tmp_path):
    import threading

    from src.predictor import Predictor
    from tests.test_app import CaptureModel, write_bundle

    predictor = Predictor(write_bundle(tmp_path / "model.joblib", CaptureModel()))
    seen = []
    threads = [threading.Thread(target=lambda: seen.append(predictor.bundle())) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len({id(bundle) for bundle in seen}) == 1
    assert predictor._cached[1] is seen[0]


# Sourcery on #12.

@pytest.mark.parametrize("route", ["/predict", "/report"])
def test_oversized_symptom_lists_are_rejected(client, monkeypatch, route):
    monkeypatch.setattr(app_module, "predictor", Stub(label="Migraine", probability=0.9))
    response = client.post(route, json={"symptoms": ["cough"] * (app_module.MAX_SYMPTOMS + 1)})
    assert response.status_code == 400
    assert "at most" in response.get_json()["error"]


def test_result_page_uses_the_symptom_list_of_the_scoring_bundle(client, monkeypatch):
    class Snapshot(Stub):
        symptoms = ["from_a_newer_model"]

        def analyze(self, selected_symptoms, k=3, **_):
            return {**super().analyze(selected_symptoms, k), "symptoms": ["cough", "snapshot_only"]}

    monkeypatch.setattr(app_module, "predictor", Snapshot(label="Migraine", probability=0.9))
    body = client.post("/predict", data={"symptoms": ["cough"]}).get_data(as_text=True)
    assert "snapshot_only" in body
    assert "from_a_newer_model" not in body


def test_missing_supporting_file_is_logged(tmp_path, caplog):
    with caplog.at_level("WARNING", logger="src.disease_info"):
        assert DiseaseInfo(tmp_path).description("Migraine") is None
    assert "unavailable" in caplog.text


def test_pdf_footer_prints_the_real_page_count():
    from datetime import datetime, timezone

    result = {
        "model_name": "random_forest", "trained_at": None,
        "predictions": [{"label": "Migraine", "probability": 0.9}],
        "care": {"kind": "specialty", "title": "t", "message": "m", "caveat": "c", "specialty": "Neurology"},
        "descriptions": {}, "precautions": None, "severity": None, "explanation": None, "followups": None,
    }
    pdf = build_report_pdf(["cough"], result, datetime.now(timezone.utc), compress=False)
    assert b"{nb}" not in pdf
    assert b"(Page 1 of ) Tj (1) Tj" in pdf
