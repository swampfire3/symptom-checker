"""Explain a prediction by leaving one symptom out at a time.

For the top label, the model is re-scored once for every selected symptom with
that symptom removed. The drop in the label's score is that symptom's
contribution:

    contribution = score(all symptoms) - score(all symptoms except this one)

A positive number means the symptom pushed the label up; a negative number
means the label would score higher without it. All variants go to the model
in a single batch, so the explanation costs one extra model call.

This describes how this model reacts to the input. It is not medical
reasoning, and contributions do not add up to the total score because
symptoms interact inside the model.
"""

import numpy as np
import pandas as pd

from src.preprocessing import normalize_symptom


def explain_prediction(bundle, selected_symptoms, label):
    """Return leave-one-out contributions for ``label``, or ``None``."""
    model = bundle["model"]
    feature_names = list(bundle["feature_names"])
    if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
        return None
    classes = [str(name) for name in model.classes_]
    if label not in classes:
        return None

    selected = []
    for name in selected_symptoms or []:
        normalized = normalize_symptom(name)
        if normalized in feature_names and normalized not in selected:
            selected.append(normalized)
    if not selected:
        return None

    present = set(selected)
    rows = [{name: int(name in present) for name in feature_names}]
    for symptom in selected:
        rows.append(
            {name: int(name in present and name != symptom) for name in feature_names}
        )
    # The explanation is optional; a model that answers in an unexpected
    # shape must not break the prediction it accompanies.
    try:
        scores = np.asarray(
            model.predict_proba(pd.DataFrame(rows, columns=feature_names)),
            dtype=float,
        )
    except (TypeError, ValueError):
        return None
    if scores.shape != (len(rows), len(classes)):
        return None
    column = classes.index(label)
    full = float(scores[0][column])

    contributions = [
        {
            "symptom": symptom,
            "without": float(scores[index][column]),
            "delta": full - float(scores[index][column]),
        }
        for index, symptom in enumerate(selected, start=1)
    ]
    contributions.sort(key=lambda item: (-item["delta"], item["symptom"]))
    peak = max(abs(item["delta"]) for item in contributions) or 1.0
    for item in contributions:
        item["width"] = abs(item["delta"]) / peak
    return {"label": label, "score": full, "contributions": contributions}


def format_points(delta):
    """Format a score change (0-1 scale) as signed percentage points."""
    points = float(delta) * 100
    text = f"{abs(points):.0f}" if abs(points) >= 1 else f"{abs(points):.1f}"
    if text in ("0", "0.0"):
        return "0 pts"
    sign = "+" if points > 0 else "−"
    return f"{sign}{text} pts"
