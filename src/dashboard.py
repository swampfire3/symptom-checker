"""Turn a saved model bundle into view data for the dashboard page.

Everything shown comes from the bundle that ``train_model.py`` saved: the
dataset audit, the cross-validation comparison, the holdout evaluation, and the
fitted model itself (for feature importance). Nothing is recomputed here, so
the page always describes the exact model the checker is using.
"""

MODEL_DISPLAY_NAMES = {
    "random_forest": "Random forest",
    "logreg": "Logistic regression",
    "knn_jaccard": "KNN (Jaccard, k=1)",
    "tree_baseline": "Decision tree (baseline)",
}

TOP_FEATURES = 15


def display_name(key):
    return MODEL_DISPLAY_NAMES.get(key, str(key).replace("_", " ").capitalize())


def _models(cross_validation, chosen):
    models = [
        {
            "key": key,
            "name": display_name(key),
            "mean": float(result["mean_accuracy"]),
            "std": float(result.get("std_accuracy", 0.0)),
            "min": float(result.get("min_accuracy", result["mean_accuracy"])),
            "max": float(result.get("max_accuracy", result["mean_accuracy"])),
            "folds": result.get("folds"),
            "repeats": result.get("repeats"),
            "chosen": key == chosen,
        }
        for key, result in (cross_validation or {}).items()
    ]
    models.sort(key=lambda item: (-item["mean"], not item["chosen"], item["name"]))
    return models


def _number(value):
    return float(value) if isinstance(value, (int, float)) else None


def _holdout(holdout):
    """Return holdout view data, skipping any field the bundle lacks."""
    if not isinstance(holdout, dict) or _number(holdout.get("accuracy")) is None:
        return None
    matrix = holdout.get("confusion_matrix") or []
    correct = sum(row[index] for index, row in enumerate(matrix) if index < len(row))
    test_rows = int(holdout.get("test_rows") or 0)
    per_class = []
    for label, detail in (holdout.get("per_class") or {}).items():
        try:
            per_class.append({
                "label": label,
                "precision": float(detail["precision"]),
                "recall": float(detail["recall"]),
                "f1": float(detail["f1-score"]),
                "support": int(detail["support"]),
            })
        except (KeyError, TypeError, ValueError):
            continue
    return {
        "accuracy": _number(holdout["accuracy"]),
        "macro_f1": _number(holdout.get("macro_f1")),
        "test_rows": test_rows,
        "misclassified": test_rows - correct if matrix and test_rows else None,
        "per_class": per_class,
    }


def _confusion(holdout):
    if not isinstance(holdout, dict) or not holdout.get("confusion_matrix"):
        return None
    labels = [str(label) for label in holdout.get("labels") or []]
    matrix = holdout["confusion_matrix"]
    if len(labels) != len(matrix) or any(len(row) != len(labels) for row in matrix):
        return None
    peak = max((count for row in matrix for count in row), default=0) or 1
    rows = []
    for row_index, (label, row) in enumerate(zip(labels, matrix)):
        rows.append({
            "label": label,
            "cells": [
                {
                    "count": int(count),
                    "predicted": labels[column],
                    "diagonal": column == row_index,
                    "intensity": round(count / peak, 3),
                }
                for column, count in enumerate(row)
            ],
        })
    return {"labels": labels, "rows": rows}


def _features(model, feature_names):
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return None
    ranked = sorted(
        zip(feature_names, (float(value) for value in importances)),
        key=lambda item: (-item[1], item[0]),
    )
    ranked = [item for item in ranked if item[1] > 0][:TOP_FEATURES]
    if not ranked:
        return None
    peak = ranked[0][1]
    return [
        {"name": name, "importance": value, "share": value / peak}
        for name, value in ranked
    ]


DATASET_KEYS = ("csv_rows", "unique_rows", "duplicate_rows_removed",
                "class_count", "feature_count")


def _dataset(dataset):
    """Return the audit numbers, or None if the bundle lacks any of them."""
    if not isinstance(dataset, dict):
        return None
    if not all(isinstance(dataset.get(key), int) for key in DATASET_KEYS):
        return None
    return dataset


def build_dashboard(bundle):
    """Return the dashboard's view data from a validated bundle."""
    metrics = bundle.get("metrics") or {}
    holdout = metrics.get("holdout")
    return {
        "model_name": display_name(bundle["model_name"]),
        "trained_at": bundle.get("trained_at"),
        "dataset": _dataset(bundle.get("dataset")),
        "models": _models(metrics.get("cross_validation"), bundle["model_name"]),
        "holdout": _holdout(holdout),
        "confusion": _confusion(holdout),
        "features": _features(bundle["model"], bundle["feature_names"]),
    }
