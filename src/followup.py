"""Suggest follow-up symptoms when the model is unsure.

For every symptom the user has not selected, the model is re-scored with that
symptom added (all candidates in one batched call). For each of the current
top labels, the symptom that would raise that label's score the most is kept,
so the suggestions point in different directions instead of all confirming
the current favourite.

The page asks the user to tick a suggestion only if they actually have it.
This is a way to explore the model, not a questionnaire that steers anyone
towards an answer.
"""

import pandas as pd

from src.preprocessing import normalize_symptom

MIN_GAIN = 0.10
LIMIT = 3

# Dataset features that are personal history or risk factors rather than
# symptoms. "Did you also have...?" never asks about them; users can still
# tick them in the main list.
NOT_ASKED = frozenset({
    "extra_marital_contacts",
    "family_history",
    "history_of_alcohol_consumption",
    "receiving_blood_transfusion",
    "receiving_unsterile_injections",
})


def suggest_followups(bundle, selected_symptoms, predictions, limit=LIMIT, min_gain=MIN_GAIN):
    """Return up to ``limit`` suggestions, best resulting score first."""
    model = bundle["model"]
    feature_names = list(bundle["feature_names"])
    if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
        return []
    classes = [str(name) for name in model.classes_]
    targets = [
        (item["label"], float(item["probability"]))
        for item in predictions or []
        if item.get("probability") is not None and item.get("label") in classes
    ]
    if not targets:
        return []

    present = {normalize_symptom(name) for name in selected_symptoms or []}
    candidates = [
        name for name in feature_names if name not in present and name not in NOT_ASKED
    ]
    if not candidates:
        return []
    rows = [
        {name: int(name in present or name == extra) for name in feature_names}
        for extra in candidates
    ]
    scores = model.predict_proba(pd.DataFrame(rows, columns=feature_names))
    if len(scores) != len(rows):
        return []

    suggestions = []
    used = set()
    for label, current in targets:
        column = classes.index(label)
        best = None
        for extra, row in zip(candidates, scores):
            if extra in used:
                continue
            gain = float(row[column]) - current
            if best is None or gain > best[1]:
                best = (extra, gain, float(row[column]))
        if best is None or best[1] < min_gain:
            continue
        used.add(best[0])
        suggestions.append({
            "symptom": best[0],
            "label": label,
            "probability": best[2],
            "gain": best[1],
        })

    suggestions.sort(key=lambda item: (-item["probability"], item["symptom"]))
    return suggestions[:limit]
