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

import numpy as np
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
    "obesity",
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
    # Suggestions are optional; malformed scores must not break the check.
    try:
        scores = np.asarray(
            model.predict_proba(pd.DataFrame(rows, columns=feature_names)),
            dtype=float,
        )
    except (TypeError, ValueError):
        return []
    if scores.shape != (len(rows), len(classes)):
        return []

    # Rank every (label, symptom) pair by gain and take the best ones,
    # one per label and one per symptom. Taking the strongest pairs first
    # means a symptom that helps two labels goes to the label it helps
    # most, instead of to whichever label happened to be ranked first.
    pairs = []
    for label, current in targets:
        column = classes.index(label)
        for index, extra in enumerate(candidates):
            gain = float(scores[index, column]) - current
            if gain >= min_gain:
                pairs.append((gain, label, extra, float(scores[index, column])))
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))

    suggestions = []
    used_labels, used_symptoms = set(), set()
    for gain, label, extra, probability in pairs:
        if label in used_labels or extra in used_symptoms:
            continue
        used_labels.add(label)
        used_symptoms.add(extra)
        suggestions.append({
            "symptom": extra,
            "label": label,
            "probability": probability,
            "gain": gain,
        })

    suggestions.sort(key=lambda item: (-item["probability"], item["symptom"]))
    return suggestions[:limit]
