import pytest

import app as app_module
from app import app
from src.followup import MIN_GAIN, NOT_ASKED, suggest_followups
from src.predictor import ModelNotReadyError

FEATURES = ["chest_pain", "cough", "high_fever", "itching", "sweating"]


class LookupModel:
    """Scores depend only on which symptoms are present.

    Base (cough only): Alpha 0.40, Beta 0.35, Gamma 0.25.
    + chest_pain  -> Alpha 0.80
    + sweating    -> Alpha 0.55 (weaker lift for Alpha)
    + high_fever  -> Beta 0.70
    + itching     -> Gamma 0.45 (lift of 0.20)
    """

    classes_ = ["Alpha", "Beta", "Gamma"]

    def __init__(self):
        self.calls = 0

    def predict_proba(self, features):
        self.calls += 1
        rows = []
        for _, row in features.iterrows():
            if row["chest_pain"]:
                rows.append([0.80, 0.10, 0.10])
            elif row["high_fever"]:
                rows.append([0.15, 0.70, 0.15])
            elif row["sweating"]:
                rows.append([0.55, 0.25, 0.20])
            elif row["itching"]:
                rows.append([0.30, 0.25, 0.45])
            else:
                rows.append([0.40, 0.35, 0.25])
        return rows


def bundle(model=None):
    return {"model": model or LookupModel(), "feature_names": FEATURES}


PREDICTIONS = [
    {"label": "Alpha", "probability": 0.40},
    {"label": "Beta", "probability": 0.35},
    {"label": "Gamma", "probability": 0.25},
]


def test_one_best_symptom_per_candidate_sorted_by_resulting_score():
    result = suggest_followups(bundle(), ["cough"], PREDICTIONS)
    assert [(s["symptom"], s["label"]) for s in result] == [
        ("chest_pain", "Alpha"),
        ("high_fever", "Beta"),
        ("itching", "Gamma"),
    ]
    assert result[0]["probability"] == pytest.approx(0.80)
    assert result[0]["gain"] == pytest.approx(0.40)


def test_all_candidates_are_scored_in_one_model_call():
    model = LookupModel()
    suggest_followups(bundle(model), ["cough"], PREDICTIONS)
    assert model.calls == 1


def test_selected_symptoms_are_never_suggested():
    result = suggest_followups(bundle(), ["cough", "chest_pain"], PREDICTIONS)
    assert "chest_pain" not in {s["symptom"] for s in result}


def test_history_and_risk_factors_are_never_asked():
    class HistoryModel(LookupModel):
        def predict_proba(self, features):
            self.calls += 1
            return [
                [0.95, 0.03, 0.02] if row["extra_marital_contacts"] else [0.40, 0.35, 0.25]
                for _, row in features.iterrows()
            ]

    features = FEATURES + ["extra_marital_contacts"]
    result = suggest_followups(
        {"model": HistoryModel(), "feature_names": features}, ["cough"], PREDICTIONS
    )
    assert "extra_marital_contacts" not in {s["symptom"] for s in result}


def test_every_not_asked_name_is_a_real_feature():
    from src.predictor import Predictor

    try:
        symptoms = set(Predictor().symptoms)
    except ModelNotReadyError:
        pytest.skip("trained model not available")
    assert NOT_ASKED <= symptoms


def test_small_gains_are_dropped():
    assert MIN_GAIN > 0
    result = suggest_followups(bundle(), ["cough"], PREDICTIONS, min_gain=0.30)
    assert [s["symptom"] for s in result] == ["chest_pain", "high_fever"]


def test_limit_caps_the_number_of_suggestions():
    assert len(suggest_followups(bundle(), ["cough"], PREDICTIONS, limit=1)) == 1


def test_no_suggestions_without_probabilities():
    class NoProba:
        classes_ = ["Alpha"]

    assert suggest_followups(bundle(NoProba()), ["cough"], PREDICTIONS) == []
    assert suggest_followups(bundle(), ["cough"], []) == []


def test_real_model_suggests_for_a_low_confidence_case():
    from src.predictor import Predictor

    try:
        analysis = Predictor().analyze(["high_fever", "cough"])
    except ModelNotReadyError:
        pytest.skip("trained model not available")
    followups = analysis["followups"]
    assert 1 <= len(followups) <= 3
    assert all(s["symptom"] not in ("high_fever", "cough") for s in followups)
    assert all(s["gain"] >= MIN_GAIN for s in followups)


class FollowupStub:
    symptoms = ["cough", "high_fever", "chest_pain"]
    model_name = "random_forest"

    def __init__(self, probability):
        self.probability = probability

    def analyze(self, selected_symptoms, k=3, **_):
        return {
            "model_name": self.model_name,
            "predictions": [{"label": "Migraine", "probability": self.probability}],
            "explanation": None,
            "followups": [
                {"symptom": "chest_pain", "label": "Migraine", "probability": 0.7, "gain": 0.5},
            ],
        }


def test_page_offers_followups_on_low_confidence(monkeypatch):
    monkeypatch.setattr(app_module, "predictor", FollowupStub(0.2))
    app.config["TESTING"] = True

    body = app.test_client().post(
        "/predict", data={"symptoms": ["cough", "high_fever"]}
    ).data

    assert b"Did you also have" in body
    assert b"Chest Pain" in body
    assert b"only symptoms you actually have" in body
    # The add form re-submits every current symptom plus the new one.
    assert b'name="symptoms" value="cough"' in body
    assert b'name="symptoms" value="chest_pain"' in body


def test_page_hides_followups_on_confident_results(monkeypatch):
    monkeypatch.setattr(app_module, "predictor", FollowupStub(0.9))
    app.config["TESTING"] = True

    body = app.test_client().post("/predict", data={"symptoms": ["cough"]}).data

    assert b"Did you also have" not in body


def test_json_followups_follow_the_same_gate(monkeypatch):
    app.config["TESTING"] = True
    monkeypatch.setattr(app_module, "predictor", FollowupStub(0.2))
    low = app.test_client().post("/predict", json={"symptoms": ["cough"]}).get_json()
    assert low["followups"][0]["symptom"] == "chest_pain"

    monkeypatch.setattr(app_module, "predictor", FollowupStub(0.9))
    high = app.test_client().post("/predict", json={"symptoms": ["cough"]}).get_json()
    assert high["followups"] is None


def test_obesity_is_never_asked():
    assert "obesity" in NOT_ASKED


@pytest.mark.parametrize(
    "answer",
    [
        lambda rows: [[0.5]] * rows,  # too few class columns
        lambda rows: [0.5] * rows,  # one-dimensional
        lambda rows: [["x", "y", "z"]] * rows,  # not numbers
    ],
)
def test_malformed_scores_give_no_suggestions(answer):
    class Malformed(LookupModel):
        def predict_proba(self, features):
            return answer(len(features))

    assert suggest_followups(bundle(Malformed()), ["cough"], PREDICTIONS) == []


def test_a_shared_best_symptom_goes_to_the_label_it_helps_most():
    class Shared(LookupModel):
        """chest_pain is the best lift for both Alpha (+0.10) and Beta (+0.40).

        Beta should get chest_pain, and Alpha its next best, high_fever (+0.12)."""

        def predict_proba(self, features):
            rows = []
            for _, row in features.iterrows():
                if row["chest_pain"]:
                    rows.append([0.55, 0.75, 0.0])
                elif row["high_fever"]:
                    rows.append([0.52, 0.30, 0.18])
                else:
                    rows.append([0.40, 0.35, 0.25])
            return rows

    result = suggest_followups(bundle(Shared()), ["cough"], PREDICTIONS)
    assert {(s["label"], s["symptom"]) for s in result} == {
        ("Beta", "chest_pain"),
        ("Alpha", "high_fever"),
    }


def test_analyze_skips_the_followup_search_when_not_wanted(tmp_path):
    from src.predictor import Predictor
    from tests.test_app import CaptureModel, write_bundle

    predictor = Predictor(write_bundle(tmp_path / "model.joblib", CaptureModel()))
    calls = []
    analysis = predictor.analyze(
        ["cough"], want_followups=lambda predictions, name: calls.append(name) or False
    )
    assert calls == ["test_model"]
    assert analysis["followups"] is None


def test_confident_results_do_not_run_the_followup_search(monkeypatch):
    import src.predictor as predictor_module

    calls = []
    monkeypatch.setattr(
        predictor_module, "suggest_followups", lambda *args, **kwargs: calls.append(1) or []
    )
    try:
        predictor_module.Predictor().bundle()
    except ModelNotReadyError:
        pytest.skip("trained model not available")
    monkeypatch.setattr(app_module, "predictor", predictor_module.Predictor())
    app.config["TESTING"] = True
    body = app.test_client().post(
        "/predict", json={"symptoms": ["bladder_discomfort", "continuous_feel_of_urine", "burning_micturition"]}
    ).get_json()
    assert body["care"]["kind"] == "specialty"
    assert calls == []
