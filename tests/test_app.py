import os

import joblib
import pytest

import app as app_module
from app import app, predictor
from src.modeling import build_bundle, save_bundle
from src.predictor import ModelNotReadyError, Predictor


class CaptureModel:
    def __init__(self, prediction="Example disease"):
        self.prediction = prediction
        self.received = None

    def predict(self, features):
        self.received = features.copy()
        return [self.prediction]


class ProbabilityModel(CaptureModel):
    classes_ = ["Alpha", "Beta", "Gamma"]

    def predict_proba(self, features):
        self.received = features.copy()
        return [[0.05, 0.75, 0.20]]


class StubPredictor:
    symptoms = ["cough", "high_fever"]

    def __init__(self, predictions=None, model_name="random_forest"):
        self.predictions = predictions if predictions is not None else [
            {"label": "Migraine", "probability": 0.75},
            {"label": "Hypertension", "probability": 0.15},
            {"label": "Common Cold", "probability": 0.10},
        ]
        self.model_name = model_name
        self.selected = None

    def top_predictions(self, selected_symptoms, k=3):
        self.selected = list(selected_symptoms)
        return self.predictions[:k]

    def analyze(self, selected_symptoms, k=3, **_):
        return {
            "model_name": self.model_name,
            "predictions": self.top_predictions(selected_symptoms, k=k),
        }


def write_bundle(path, model, feature_names=("cough", "high_fever"), labels=("Example disease", "Other")):
    bundle = build_bundle(
        model,
        "test_model",
        list(feature_names),
        list(labels),
        {},
        {"filename": "test.csv"},
        trained_at="2026-01-01T00:00:00+00:00",
    )
    joblib.dump(bundle, path)
    return path


def test_home_page_explains_missing_model(tmp_path, monkeypatch):
    app.config["TESTING"] = True
    monkeypatch.setattr(predictor, "model_path", tmp_path / "missing.joblib")
    monkeypatch.setattr(predictor, "_cached", None)

    response = app.test_client().get("/")
    assert response.status_code == 200
    assert b"Model not trained yet" in response.data
    assert b"Medical disclaimer" in response.data


def test_home_page_renders_search_and_theme_controls(monkeypatch):
    app.config["TESTING"] = True
    monkeypatch.setattr(app_module, "predictor", StubPredictor())

    response = app.test_client().get("/")

    assert response.status_code == 200
    assert b'id="symptom-search"' in response.data
    assert b"data-theme-toggle" in response.data
    assert b"data-symptom-list" in response.data
    assert b"data-symptom-form" in response.data
    assert b"data-selected-tray" in response.data
    assert b'data-name="High Fever"' in response.data
    assert b"0 selected" in response.data


def test_static_assets_are_served():
    client = app.test_client()

    for path in ("/static/css/style.css", "/static/js/app.js"):
        response = client.get(path)
        assert response.status_code == 200
        assert response.data


def test_prediction_requires_symptom():
    app.config["TESTING"] = True
    response = app.test_client().post("/predict", json={"symptoms": []})
    assert response.status_code == 400


def test_form_prediction_renders_ranked_scores(monkeypatch):
    app.config["TESTING"] = True
    monkeypatch.setattr(app_module, "predictor", StubPredictor())

    response = app.test_client().post("/predict", data={"symptoms": ["cough"]})

    assert response.status_code == 200
    assert b"Top dataset labels" in response.data
    assert b"Migraine" in response.data
    assert b"75.0%" in response.data
    assert b"Hypertension" in response.data
    assert b"15.0%" in response.data
    assert b"confidence" in response.data


def test_form_prediction_renders_specialty_care(monkeypatch):
    app.config["TESTING"] = True
    monkeypatch.setattr(app_module, "predictor", StubPredictor())

    response = app.test_client().post("/predict", data={"symptoms": ["cough"]})

    assert response.status_code == 200
    assert b"Specialist to read about" in response.data
    assert b"care care-specialty" in response.data
    assert b"Neurology" in response.data
    assert b"not a referral" in response.data


def test_form_prediction_renders_emergency_care(monkeypatch):
    app.config["TESTING"] = True
    monkeypatch.setattr(
        app_module,
        "predictor",
        StubPredictor(
            [
                {"label": "Heart attack", "probability": 0.55},
                {"label": "GERD", "probability": 0.2},
            ]
        ),
    )

    response = app.test_client().post("/predict", data={"symptoms": ["cough"]})

    assert response.status_code == 200
    assert b"Urgent care may be appropriate" in response.data
    assert b"care care-emergency" in response.data
    assert b"emergency services" in response.data
    assert b"Heart attack" in response.data
    assert b"Specialist to read about" not in response.data


def test_form_prediction_renders_insufficient_information(monkeypatch):
    app.config["TESTING"] = True
    monkeypatch.setattr(
        app_module,
        "predictor",
        StubPredictor([{"label": "Migraine", "probability": 0.2}]),
    )

    response = app.test_client().post("/predict", data={"symptoms": ["cough"]})

    assert response.status_code == 200
    assert b"Not enough confidence" in response.data
    assert b"care care-uncertain" in response.data
    assert b"Specialist to read about" not in response.data


def test_uncalibrated_model_withholds_care_guidance(monkeypatch):
    app.config["TESTING"] = True
    monkeypatch.setattr(
        app_module,
        "predictor",
        StubPredictor(model_name="logreg"),
    )

    response = app.test_client().post("/predict", data={"symptoms": ["cough"]})

    assert response.status_code == 200
    assert b"Care suggestions are unavailable" in response.data
    assert b"care care-unavailable" in response.data
    assert b"not been calibrated" in response.data
    assert b"Neurology" not in response.data


def test_form_prediction_passes_every_selected_symptom(monkeypatch):
    app.config["TESTING"] = True
    stub = StubPredictor()
    monkeypatch.setattr(app_module, "predictor", stub)

    response = app.test_client().post(
        "/predict", data={"symptoms": ["cough", "high_fever"]}
    )

    assert response.status_code == 200
    assert stub.selected == ["cough", "high_fever"]


def test_json_prediction_returns_top_three(monkeypatch):
    app.config["TESTING"] = True
    monkeypatch.setattr(app_module, "predictor", StubPredictor())

    response = app.test_client().post("/predict", json={"symptoms": ["cough"]})

    assert response.status_code == 200
    body = response.get_json()
    assert body["prediction"] == "Migraine"
    assert body["predictions"] == [
        {"label": "Migraine", "probability": 0.75},
        {"label": "Hypertension", "probability": 0.15},
        {"label": "Common Cold", "probability": 0.10},
    ]
    assert body["care"]["kind"] == "specialty"
    assert body["care"]["specialty"] == "Neurology"
    assert body["care"]["reason"] == "confident"
    assert body["care"]["title"] == "Specialist to read about"
    assert "Neurology" in body["care"]["message"]
    assert "not a referral" in body["care"]["caveat"]


def test_json_prediction_withholds_care_for_uncalibrated_model(monkeypatch):
    app.config["TESTING"] = True
    monkeypatch.setattr(
        app_module,
        "predictor",
        StubPredictor(model_name="logreg"),
    )

    response = app.test_client().post("/predict", json={"symptoms": ["cough"]})

    assert response.status_code == 200
    care = response.get_json()["care"]
    assert care["kind"] == "unavailable"
    assert care["reason"] == "model-not-calibrated"
    assert care["specialty"] is None


def test_form_result_handles_missing_probability(monkeypatch):
    app.config["TESTING"] = True
    monkeypatch.setattr(
        app_module,
        "predictor",
        StubPredictor([{"label": "Migraine", "probability": None}]),
    )

    response = app.test_client().post("/predict", data={"symptoms": ["cough"]})

    assert response.status_code == 200
    assert b"Migraine" in response.data
    assert b"prediction-score" not in response.data
    assert b"Not enough confidence" in response.data


def test_form_validation_renders_inline_error(monkeypatch):
    app.config["TESTING"] = True
    monkeypatch.setattr(app_module, "predictor", StubPredictor())

    response = app.test_client().post("/predict", data={})

    assert response.status_code == 400
    assert b"Select at least one symptom." in response.data
    assert b"Medical disclaimer" in response.data


def test_predictor_uses_training_normalization_and_feature_order(tmp_path):
    model = CaptureModel()
    predictor = Predictor(write_bundle(tmp_path / "test-model.joblib", model))

    assert predictor.predict([" High-fever "]) == "Example disease"
    assert predictor.symptoms == ["cough", "high_fever"]
    assert predictor.labels == ["Example disease", "Other"]
    assert predictor.model_name == "test_model"
    loaded_model = predictor.bundle()["model"]
    assert list(loaded_model.received.columns) == ["cough", "high_fever"]
    assert loaded_model.received.iloc[0].to_dict() == {"cough": 0, "high_fever": 1}


def test_predictor_reloads_when_the_bundle_file_changes(tmp_path):
    model_path = tmp_path / "test-model.joblib"
    predictor = Predictor(model_path)

    first = build_bundle(
        CaptureModel("Alpha"),
        "test_model",
        ["cough"],
        ["Alpha"],
        {},
        {"filename": "test.csv"},
    )
    save_bundle(first, model_path)
    assert predictor.predict(["cough"]) == "Alpha"

    second = build_bundle(
        CaptureModel("Beta"),
        "test_model",
        ["cough"],
        ["Beta"],
        {},
        {"filename": "test.csv"},
    )
    save_bundle(second, model_path)
    # A coarse filesystem could reuse the same timestamp, so make it distinct.
    stamp = model_path.stat().st_mtime_ns
    os.utime(model_path, ns=(stamp + 1_000_000_000, stamp + 1_000_000_000))

    assert predictor.predict(["cough"]) == "Beta"


def test_predictor_rejects_unknown_symptoms(tmp_path):
    model_path = write_bundle(
        tmp_path / "test-model.joblib",
        CaptureModel(),
        feature_names=("cough",),
        labels=("Example disease",),
    )
    with pytest.raises(ValueError, match="Unknown symptom"):
        Predictor(model_path).predict(["unknown symptom"])


def test_top_predictions_returns_sorted_probabilities(tmp_path):
    predictor = Predictor(
        write_bundle(
            tmp_path / "test-model.joblib",
            ProbabilityModel(),
            feature_names=("cough",),
            labels=("Alpha", "Beta", "Gamma"),
        )
    )
    assert predictor.top_predictions(["cough"], k=2) == [
        {"label": "Beta", "probability": 0.75},
        {"label": "Gamma", "probability": 0.20},
    ]


def test_analyze_returns_model_name_with_its_predictions(tmp_path):
    predictor = Predictor(
        write_bundle(
            tmp_path / "test-model.joblib",
            ProbabilityModel(),
            feature_names=("cough",),
            labels=("Alpha", "Beta", "Gamma"),
        )
    )

    analysis = predictor.analyze(["cough"], k=2)

    assert analysis["model_name"] == "test_model"
    assert analysis["predictions"] == [
        {"label": "Beta", "probability": 0.75},
        {"label": "Gamma", "probability": 0.20},
    ]


def test_analyze_loads_the_bundle_once(tmp_path, monkeypatch):
    predictor = Predictor(
        write_bundle(
            tmp_path / "test-model.joblib",
            ProbabilityModel(),
            feature_names=("cough",),
            labels=("Alpha", "Beta", "Gamma"),
        )
    )
    calls = []
    original = predictor._load

    def counting_load():
        calls.append(1)
        return original()

    monkeypatch.setattr(predictor, "_load", counting_load)

    predictor.analyze(["cough"])

    assert len(calls) == 1


def test_top_predictions_falls_back_without_probabilities(tmp_path):
    predictor = Predictor(
        write_bundle(
            tmp_path / "test-model.joblib",
            CaptureModel(),
            feature_names=("cough",),
            labels=("Example disease",),
        )
    )
    assert predictor.top_predictions(["cough"]) == [
        {"label": "Example disease", "probability": None}
    ]


def test_top_predictions_rejects_invalid_k(tmp_path):
    predictor = Predictor(
        write_bundle(
            tmp_path / "test-model.joblib",
            CaptureModel(),
            feature_names=("cough",),
            labels=("Example disease",),
        )
    )
    with pytest.raises(ValueError, match="positive integer"):
        predictor.top_predictions(["cough"], k=0)


def test_predictor_rejects_legacy_bundle(tmp_path):
    model_path = tmp_path / "legacy.joblib"
    joblib.dump({"model": CaptureModel(), "feature_names": ["cough"]}, model_path)
    with pytest.raises(ModelNotReadyError, match="missing"):
        Predictor(model_path).predict(["cough"])


def test_predictor_rejects_wrong_schema_version(tmp_path):
    bundle = build_bundle(
        CaptureModel(),
        "test_model",
        ["cough"],
        ["Example disease"],
        {},
        {"filename": "test.csv"},
    )
    bundle["schema_version"] = 99
    model_path = tmp_path / "wrong-schema.joblib"
    joblib.dump(bundle, model_path)
    with pytest.raises(ModelNotReadyError, match="Unsupported model bundle schema"):
        Predictor(model_path).predict(["cough"])


def test_predictor_rejects_unreadable_bundle(tmp_path):
    model_path = tmp_path / "broken.joblib"
    model_path.write_text("not a joblib file")
    with pytest.raises(ModelNotReadyError, match="cannot be used"):
        Predictor(model_path).predict(["cough"])


def test_form_prediction_renders_descriptions_tips_and_severity(monkeypatch):
    app.config["TESTING"] = True
    monkeypatch.setattr(app_module, "predictor", StubPredictor())

    response = app.test_client().post(
        "/predict", data={"symptoms": ["cough", "high_fever"]}
    )

    assert response.status_code == 200
    assert b"What is Migraine?" in response.data
    assert b"What is Hypertension?" in response.data
    assert b"General tips for Migraine" in response.data
    assert b"Meditation" in response.data
    assert b"Symptom severity" in response.data
    assert b"severity severity-high" in response.data


def test_low_confidence_result_hides_tips_but_keeps_descriptions(monkeypatch):
    app.config["TESTING"] = True
    monkeypatch.setattr(
        app_module,
        "predictor",
        StubPredictor([{"label": "Typhoid", "probability": 0.2}]),
    )

    response = app.test_client().post("/predict", data={"symptoms": ["cough"]})

    assert response.status_code == 200
    assert b"What is Typhoid?" in response.data
    assert b"General tips" not in response.data
    assert b"Medication" not in response.data


def test_json_prediction_includes_details(monkeypatch):
    app.config["TESTING"] = True
    monkeypatch.setattr(app_module, "predictor", StubPredictor())

    response = app.test_client().post(
        "/predict", json={"symptoms": ["cough", "high_fever"]}
    )

    body = response.get_json()
    assert set(body["descriptions"]) == {"Migraine", "Hypertension", "Common Cold"}
    assert body["precautions"]["label"] == "Migraine"
    assert "Consult doctor" in body["precautions"]["items"]
    assert body["severity"]["level"] == "high"
    assert body["severity"]["max_weight"] == 7
    assert body["severity"]["total"] == 11


def test_json_prediction_withholds_tips_for_uncalibrated_model(monkeypatch):
    app.config["TESTING"] = True
    monkeypatch.setattr(app_module, "predictor", StubPredictor(model_name="tree"))

    response = app.test_client().post("/predict", json={"symptoms": ["cough"]})

    body = response.get_json()
    assert body["precautions"] is None
    assert "Migraine" in body["descriptions"]


def test_emergency_result_shows_no_tips_or_severity(monkeypatch):
    app.config["TESTING"] = True
    monkeypatch.setattr(
        app_module,
        "predictor",
        StubPredictor([{"label": "Paralysis (brain hemorrhage)", "probability": 0.3}]),
    )

    response = app.test_client().post("/predict", json={"symptoms": ["headache"]})

    body = response.get_json()
    assert body["care"]["kind"] == "emergency"
    assert body["precautions"] is None
    assert body["severity"] is None
    assert "Paralysis (brain hemorrhage)" in body["descriptions"]
