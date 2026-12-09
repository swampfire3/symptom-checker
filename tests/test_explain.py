import pytest

from src.predictor import ModelNotReadyError

import app as app_module
from app import app
from src.explain import explain_prediction

FEATURES = ["cough", "high_fever", "itching"]


class AdditiveModel:
    """Score for Alpha = 0.1 + 0.5*cough + 0.3*high_fever - 0.05*itching."""

    classes_ = ["Alpha", "Beta"]

    def __init__(self):
        self.calls = 0

    def predict_proba(self, features):
        self.calls += 1
        rows = []
        for _, row in features.iterrows():
            alpha = 0.1 + 0.5 * row["cough"] + 0.3 * row["high_fever"] - 0.05 * row["itching"]
            alpha = min(max(alpha, 0.0), 1.0)
            rows.append([alpha, 1 - alpha])
        return rows


def bundle(model=None):
    return {"model": model or AdditiveModel(), "feature_names": FEATURES}


def test_each_symptom_gets_its_leave_one_out_contribution():
    result = explain_prediction(bundle(), ["cough", "high_fever"], "Alpha")
    assert result["label"] == "Alpha"
    assert result["score"] == pytest.approx(0.9)
    assert [item["symptom"] for item in result["contributions"]] == ["cough", "high_fever"]
    assert result["contributions"][0]["delta"] == pytest.approx(0.5)
    assert result["contributions"][0]["without"] == pytest.approx(0.4)
    assert result["contributions"][1]["delta"] == pytest.approx(0.3)


def test_symptoms_that_lower_the_score_have_negative_deltas_and_sort_last():
    result = explain_prediction(bundle(), ["itching", "cough"], "Alpha")
    deltas = [item["delta"] for item in result["contributions"]]
    assert deltas == sorted(deltas, reverse=True)
    assert result["contributions"][-1]["symptom"] == "itching"
    assert result["contributions"][-1]["delta"] == pytest.approx(-0.05)


def test_bar_width_is_relative_to_the_largest_effect():
    result = explain_prediction(bundle(), ["cough", "high_fever", "itching"], "Alpha")
    widths = {item["symptom"]: item["width"] for item in result["contributions"]}
    assert widths["cough"] == pytest.approx(1.0)
    assert widths["high_fever"] == pytest.approx(0.6)
    assert widths["itching"] == pytest.approx(0.1)


def test_scores_every_variant_in_one_model_call():
    model = AdditiveModel()
    explain_prediction(bundle(model), ["cough", "high_fever", "itching"], "Alpha")
    assert model.calls == 1


def test_input_names_are_normalized_and_deduplicated():
    result = explain_prediction(bundle(), ["Cough", "cough", "high fever"], "Alpha")
    assert [item["symptom"] for item in result["contributions"]] == ["cough", "high_fever"]


def test_returns_none_without_probabilities_or_label():
    class NoProba:
        classes_ = ["Alpha"]

    assert explain_prediction(bundle(NoProba()), ["cough"], "Alpha") is None
    assert explain_prediction(bundle(), ["cough"], "Gamma") is None
    assert explain_prediction(bundle(), [], "Alpha") is None


def test_real_model_explains_the_uti_demo_case():
    from src.predictor import Predictor

    predictor = Predictor()
    try:
        analysis = predictor.analyze(["bladder_discomfort", "continuous_feel_of_urine"])
    except ModelNotReadyError:
        pytest.skip("trained model not available")
    explanation = analysis["explanation"]
    assert explanation["label"] == analysis["predictions"][0]["label"]
    assert all(item["delta"] > 0 for item in explanation["contributions"])


class ExplainingStub:
    symptoms = ["cough", "high_fever"]
    model_name = "random_forest"

    def analyze(self, selected_symptoms, k=3, **_):
        return {
            "model_name": self.model_name,
            "predictions": [{"label": "Migraine", "probability": 0.75}],
            "explanation": {
                "label": "Migraine",
                "score": 0.75,
                "contributions": [
                    {"symptom": "high_fever", "delta": 0.4, "without": 0.35, "width": 1.0},
                    {"symptom": "cough", "delta": -0.1, "without": 0.85, "width": 0.25},
                ],
            },
        }


def test_page_renders_the_explanation(monkeypatch):
    monkeypatch.setattr(app_module, "predictor", ExplainingStub())
    app.config["TESTING"] = True

    response = app.test_client().post(
        "/predict", data={"symptoms": ["cough", "high_fever"]}
    )

    body = response.data
    assert b"Why Migraine?" in body
    assert b"High Fever" in body
    assert b"+40 pts" in body
    assert "−10 pts".encode() in body
    assert b"contribution-up" in body
    assert b"contribution-down" in body


def test_json_includes_the_explanation(monkeypatch):
    monkeypatch.setattr(app_module, "predictor", ExplainingStub())
    app.config["TESTING"] = True

    body = app.test_client().post(
        "/predict", json={"symptoms": ["cough", "high_fever"]}
    ).get_json()

    assert body["explanation"]["label"] == "Migraine"
    assert body["explanation"]["contributions"][0]["symptom"] == "high_fever"


def test_returns_none_when_the_model_answers_in_the_wrong_shape():
    class OneRow(AdditiveModel):
        def predict_proba(self, features):
            return super().predict_proba(features)[:1]

    assert explain_prediction(bundle(OneRow()), ["cough", "high_fever"], "Alpha") is None


@pytest.mark.parametrize(
    ("delta", "text"),
    [(0.4, "+40 pts"), (-0.1, "−10 pts"), (0.004, "+0.4 pts"), (0.0, "0 pts"), (0.00001, "0 pts")],
)
def test_points_filter(delta, text):
    from app import format_points

    assert format_points(delta) == text


@pytest.mark.parametrize(
    "answer",
    [
        lambda rows: [[0.5]] * rows,  # too few columns
        lambda rows: [0.5] * rows,  # one-dimensional
        lambda rows: [["x", "y", "z"]] * rows,  # not numbers
    ],
)
def test_returns_none_when_scores_are_malformed(answer):
    class Malformed(AdditiveModel):
        def predict_proba(self, features):
            return answer(len(features))

    assert explain_prediction(bundle(Malformed()), ["cough", "high_fever"], "Alpha") is None
