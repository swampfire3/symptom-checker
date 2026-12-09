import joblib
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import app as app_module
from app import app
from src.dashboard import MODEL_DISPLAY_NAMES, build_dashboard
from src.modeling import build_bundle, save_bundle
from src.predictor import Predictor

FEATURES = ["cough", "high_fever", "itching"]
LABELS = ["Alpha", "Beta"]


def make_bundle(model=None, model_name="random_forest"):
    X = pd.DataFrame(
        [[1, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 1]], columns=FEATURES
    )
    y = ["Alpha", "Alpha", "Beta", "Beta"]
    model = model or RandomForestClassifier(n_estimators=10, random_state=0)
    model.fit(X, y)
    metrics = {
        "cross_validation": {
            "random_forest": {"mean_accuracy": 0.9, "std_accuracy": 0.05,
                              "min_accuracy": 0.8, "max_accuracy": 1.0,
                              "folds": 5, "repeats": 5},
            "tree_baseline": {"mean_accuracy": 0.25, "std_accuracy": 0.04,
                              "min_accuracy": 0.2, "max_accuracy": 0.3,
                              "folds": 5, "repeats": 5},
        },
        "holdout": {
            "accuracy": 0.75,
            "macro_f1": 0.7,
            "weighted_f1": 0.72,
            "test_rows": 4,
            "labels": LABELS,
            "per_class": {
                "Alpha": {"precision": 1.0, "recall": 0.5, "f1-score": 0.67, "support": 2},
                "Beta": {"precision": 0.67, "recall": 1.0, "f1-score": 0.8, "support": 2},
            },
            "confusion_matrix": [[1, 1], [0, 2]],
        },
    }
    dataset = {"filename": "dataset.csv", "csv_rows": 40, "unique_rows": 4,
               "duplicate_rows_removed": 36, "feature_count": 3, "class_count": 2}
    return build_bundle(model, model_name, FEATURES, LABELS, metrics, dataset,
                        trained_at="2026-12-09T07:00:00+00:00")


def test_models_are_sorted_best_first_with_the_chosen_one_flagged():
    data = build_dashboard(make_bundle())
    models = data["models"]
    assert [m["key"] for m in models] == ["random_forest", "tree_baseline"]
    assert models[0]["chosen"] is True
    assert models[1]["chosen"] is False
    assert models[0]["name"] == MODEL_DISPLAY_NAMES["random_forest"]
    assert models[1]["mean"] == pytest.approx(0.25)


def test_holdout_summary_counts_misclassified_rows():
    holdout = build_dashboard(make_bundle())["holdout"]
    assert holdout["accuracy"] == pytest.approx(0.75)
    assert holdout["test_rows"] == 4
    assert holdout["misclassified"] == 1


def test_confusion_matrix_cells_carry_intensity_and_diagonal_flag():
    matrix = build_dashboard(make_bundle())["confusion"]
    assert matrix["labels"] == LABELS
    first_row = matrix["rows"][0]
    assert first_row["label"] == "Alpha"
    assert [cell["count"] for cell in first_row["cells"]] == [1, 1]
    assert first_row["cells"][0]["diagonal"] is True
    assert first_row["cells"][1]["diagonal"] is False
    assert matrix["rows"][1]["cells"][1]["intensity"] == pytest.approx(1.0)
    assert matrix["rows"][1]["cells"][0]["intensity"] == 0


def test_feature_importance_uses_forest_importances():
    bundle = make_bundle()
    features = build_dashboard(bundle)["features"]
    expected = sorted(
        ((name, float(value)) for name, value in
         zip(FEATURES, bundle["model"].feature_importances_) if value > 0),
        key=lambda item: (-item[1], item[0]),
    )
    assert [(f["name"], f["importance"]) for f in features] == [
        (name, pytest.approx(value)) for name, value in expected
    ]
    assert features[0]["share"] == pytest.approx(1.0)


def test_feature_importance_is_none_for_models_without_it():
    bundle = make_bundle(LogisticRegression(), model_name="logreg")
    assert build_dashboard(bundle)["features"] is None


def test_dataset_summary_is_passed_through():
    data = build_dashboard(make_bundle())
    assert data["dataset"]["csv_rows"] == 40
    assert data["dataset"]["unique_rows"] == 4
    assert data["model_name"] == MODEL_DISPLAY_NAMES["random_forest"]
    assert data["trained_at"] == "2026-12-09T07:00:00+00:00"


def test_dashboard_page_renders_from_a_saved_bundle(tmp_path, monkeypatch):
    model_path = tmp_path / "model.joblib"
    save_bundle(make_bundle(), model_path)
    monkeypatch.setattr(app_module, "predictor", Predictor(model_path))
    app.config["TESTING"] = True

    response = app.test_client().get("/dashboard")

    assert response.status_code == 200
    body = response.data
    assert b"Model dashboard" in body
    assert b"Model comparison" in body
    assert b"Random forest" in body
    assert b"Confusion matrix" in body
    assert b"Most important symptoms" in body
    assert b"not clinical accuracy" in body
    assert b"after removing duplicates" in body
    assert b"No single symptom dominates" in body
    assert b"Medical disclaimer" in body


def test_dashboard_explains_a_missing_model(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "predictor", Predictor(tmp_path / "missing.joblib"))
    app.config["TESTING"] = True

    response = app.test_client().get("/dashboard")

    assert response.status_code == 200
    assert b"Model not trained yet" in response.data


def test_checker_page_links_to_the_dashboard(monkeypatch):
    app.config["TESTING"] = True
    response = app.test_client().get("/")
    assert b'href="/dashboard"' in response.data


def test_partial_holdout_metrics_do_not_break_the_dashboard():
    bundle = make_bundle()
    holdout = bundle["metrics"]["holdout"]
    del holdout["macro_f1"]
    del holdout["labels"]
    data = build_dashboard(bundle)
    assert data["holdout"]["accuracy"] == pytest.approx(0.75)
    assert data["holdout"]["macro_f1"] is None
    assert data["confusion"] is None


def test_holdout_without_accuracy_is_hidden():
    bundle = make_bundle()
    bundle["metrics"]["holdout"] = {"test_rows": 4}
    assert build_dashboard(bundle)["holdout"] is None


def test_partial_holdout_page_renders(tmp_path, monkeypatch):
    bundle = make_bundle()
    del bundle["metrics"]["holdout"]["macro_f1"]
    del bundle["metrics"]["holdout"]["labels"]
    model_path = tmp_path / "model.joblib"
    save_bundle(bundle, model_path)
    monkeypatch.setattr(app_module, "predictor", Predictor(model_path))
    app.config["TESTING"] = True
    response = app.test_client().get("/dashboard")
    assert response.status_code == 200
    assert b"Macro F1" not in response.data
    assert b"Confusion matrix" not in response.data


def test_tree_importances_are_not_called_a_forest(tmp_path, monkeypatch):
    from sklearn.tree import DecisionTreeClassifier

    model_path = tmp_path / "model.joblib"
    save_bundle(make_bundle(DecisionTreeClassifier(random_state=0), "tree_baseline"), model_path)
    monkeypatch.setattr(app_module, "predictor", Predictor(model_path))
    app.config["TESTING"] = True
    body = app.test_client().get("/dashboard").data
    assert b"Decision tree (baseline) model" in body
    assert b"forest" not in body.split(b"Most important symptoms")[1]
