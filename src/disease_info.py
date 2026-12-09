"""Disease descriptions, filtered precautions, and symptom severity.

These come from the dataset's supporting CSVs, which are not model features.
They are display metadata only: nothing here changes a prediction or the care
gate. The source files stay unchanged on disk; every cleanup below happens at
read time and is listed here so it can be reviewed.

Safety rules:

- Descriptions are shown for every ranked label. They explain what a label
  means and make no claim about the user.
- Precautions are shown only for the top label, and only when the care gate
  has named a specialty. A low-confidence guess never comes with advice
  attached. Urgent-care results get no tips either: the dataset's tips for
  those labels include rehab advice such as "exercise", and the urgent-care
  message must stay the only thing to act on.
- Precautions are shown only if they are on an explicit allow list of general
  care (seeing a clinician, rest, fluids, hygiene, simple positions). Medicines,
  vaccines, home or herbal remedies, and diet rules never appear, including any
  added to the CSV later. The dataset's list was not clinically reviewed, and
  this demo must not suggest treatment.
- The severity level is the dataset's own 1-7 symptom weight. It is not a
  triage score, and a low level is never presented as reassurance. The app
  hides it on urgent-care results so a "low" band cannot undercut them.
"""

import logging
from functools import cached_property
from pathlib import Path

import pandas as pd

from src.modeling import sha256_file
from src.preprocessing import SUPPORTING_FILES, normalize_symptom

logger = logging.getLogger(__name__)

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

# Supporting-file labels that are spelled differently from the training label.
# Merged explicitly here, never by fuzzy matching.
LABEL_ALIASES = {
    "Dimorphic hemorrhoids(piles)": "Dimorphic hemmorhoids(piles)",  # sic
}

# Severity-file symptom names that differ from the training feature name.
SYMPTOM_ALIASES = {
    "foul_smell_ofurine": "foul_smell_of_urine",  # sic upstream
}
# Rows in the severity file that are not symptoms.
IGNORED_SYMPTOMS = frozenset({"prognosis"})

# Lower-cased precaution text that MAY be shown. Everything else in the
# dataset's list is hidden, so a new or unreviewed tip never appears by
# default. Only general care is allowed: seeking care, rest and fluids,
# hygiene and protection, and simple non-treatment first-aid positions.
# Medicines, vaccines, home or herbal remedies, and diet rules are excluded.
ALLOWED_PRECAUTIONS = frozenset({
    # seeking care
    "call ambulance",
    "consult doctor",
    "consult nearest hospital",
    "follow up",
    "seek help",
    # rest, fluids, and general health
    "drink plenty of water",
    "eat healthy",
    "exercise",
    "get proper sleep",
    "have balanced diet",
    "keep calm",
    "keep hydrated",
    "limit alcohol",
    "maintain healthy weight",
    "meditation",
    "reduce stress",
    "relax",
    "rest",
    "stop alcohol consumption",
    # hygiene and protection
    "avoid open cuts",
    "avoid public places",
    "cover mouth",
    "keep infected area dry",
    "keep mosquitos away",
    "keep mosquitos out",
    "use clean cloths",
    "wash hands through",
    "wash hands with warm soapy water",
    "wear ppe if possible",
    # simple positions and breathing, no treatment
    "avoid abrupt head movment",
    "avoid lying down after eating",
    "avoid sudden change in body",
    "get away from trigger",
    "lie down",
    "lie down on side",
    "switch to loose cloothing",
    "take deep breaths",
})

# Spelling fixes for display only, keyed by lower-cased source text.
DISPLAY_FIXES = {
    "avoid abrupt head movment": "avoid abrupt head movement",
    "check in pulse": "check pulse",
    "dont stand still for long": "don't stand still for long",
    "drink vitamin c rich drinks": "drink vitamin C rich drinks",
    "eat fruits and high fiberous food": "eat fruits and high-fibre food",
    "eat high calorie vegitables": "eat high-calorie vegetables",
    "increase vitamin c intake": "increase vitamin C intake",
    "keep mosquitos away": "keep mosquitoes away",
    "keep mosquitos out": "keep mosquitoes out",
    "switch to loose cloothing": "switch to loose clothing",
    "use poloroid glasses in sun": "use polarised sunglasses in the sun",
    "wash hands through": "wash hands thoroughly",
}

# Care-gate outcomes that may show precautions.
PRECAUTION_KINDS = frozenset({"specialty"})

PRECAUTION_NOTE = (
    "General-care tips from the dataset; medicines, remedies, and diet rules "
    "are never shown. Not medical advice: follow a clinician's guidance."
)
SEVERITY_NOTE = (
    "Uses the dataset's 1-7 weight for each selected symptom. It is not a "
    "triage score, and a low level does not mean you are fine."
)


def severity_level(weight):
    """Map the highest selected symptom weight (1-7) to a display band."""
    if weight >= 6:
        return "high"
    if weight >= 4:
        return "moderate"
    return "low"


def _canonical_label(value):
    label = str(value).strip()
    return LABEL_ALIASES.get(label, label)


def _clean_precaution(value):
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    key = text.lower()
    if not text or key not in ALLOWED_PRECAUTIONS:
        return None
    text = DISPLAY_FIXES.get(key, text)
    return text[0].upper() + text[1:]


def _read_csv(path):
    # Parser and encoding errors are ValueError subclasses. Display metadata
    # must degrade to "nothing to show", never fail the check it decorates.
    try:
        return pd.read_csv(path)
    except (OSError, ValueError) as exc:
        # Logged once per file (callers cache), so an incomplete deployment
        # is visible to whoever runs the app.
        logger.warning("Supporting file %s unavailable: %s", path, exc)
        return None


class DiseaseInfo:
    """Lazy, read-only view of the supporting CSVs."""

    def __init__(self, raw_dir=RAW_DIR):
        self.raw_dir = Path(raw_dir)

    @cached_property
    def _descriptions(self):
        data = _read_csv(self.raw_dir / SUPPORTING_FILES["description"])
        if data is None or not {"Disease", "Description"} <= set(data.columns):
            return {}
        result = {}
        for label, text in zip(data["Disease"], data["Description"]):
            if isinstance(label, str) and isinstance(text, str) and text.strip():
                result[_canonical_label(label)] = " ".join(text.split())
        return result

    @cached_property
    def _precautions(self):
        data = _read_csv(self.raw_dir / SUPPORTING_FILES["precautions"])
        if data is None or "Disease" not in data.columns:
            return {}
        columns = [column for column in data.columns if column != "Disease"]
        result = {}
        for _, row in data.iterrows():
            if not isinstance(row["Disease"], str):
                continue
            items, seen = [], set()
            for column in columns:
                item = _clean_precaution(row[column])
                if item and item.lower() not in seen:
                    seen.add(item.lower())
                    items.append(item)
            result[_canonical_label(row["Disease"])] = items
        return result

    @cached_property
    def _weights(self):
        data = _read_csv(self.raw_dir / SUPPORTING_FILES["severity"])
        if data is None or not {"Symptom", "weight"} <= set(data.columns):
            return {}
        result = {}
        weights = pd.to_numeric(data["weight"], errors="coerce")
        for symptom, weight in zip(data["Symptom"], weights):
            if not isinstance(symptom, str) or pd.isna(weight):
                continue
            name = normalize_symptom(symptom)
            name = SYMPTOM_ALIASES.get(name, name)
            if name and name not in IGNORED_SYMPTOMS:
                # Some symptoms are listed twice with different weights
                # (fluid_overload: 6 and 4). Keep the higher one, so the
                # band is never understated.
                result[name] = max(result.get(name, 0), int(weight))
        return result

    @cached_property
    def dataset_sha256(self):
        """SHA-256 of the dataset these files belong to, or None if unreadable."""
        try:
            return sha256_file(self.raw_dir / "dataset.csv")
        except OSError:
            return None

    def matches(self, model_dataset_sha256):
        """Whether this metadata describes the dataset a model was trained on.

        A model trained with ``--data`` on another dataset must not be shown
        this dataset's descriptions, tips, or weights. Bundles without a
        recorded hash are trusted, as before.
        """
        if model_dataset_sha256 is None:
            return True
        return model_dataset_sha256 == self.dataset_sha256

    @property
    def labels(self):
        return sorted(set(self._descriptions) | set(self._precautions))

    def description(self, label):
        return self._descriptions.get(label)

    def precautions(self, label):
        return list(self._precautions.get(label, []))

    def severity(self, selected_symptoms):
        """Summarize the dataset weights of the selected symptoms."""
        names = sorted({normalize_symptom(name) for name in selected_symptoms or []})
        scored = [
            {"symptom": name, "weight": self._weights[name]}
            for name in names
            if name in self._weights
        ]
        if not scored:
            return None
        scored.sort(key=lambda item: (-item["weight"], item["symptom"]))
        max_weight = scored[0]["weight"]
        return {
            "level": severity_level(max_weight),
            "max_weight": max_weight,
            "total": sum(item["weight"] for item in scored),
            "scored": scored,
            "unscored": [name for name in names if name not in self._weights],
            "note": SEVERITY_NOTE,
        }

    def details(self, predictions, care):
        """Return descriptions for every label and gated precautions."""
        descriptions = {}
        for item in predictions or []:
            label = item.get("label") if isinstance(item, dict) else None
            text = self.description(label) if isinstance(label, str) else None
            if text:
                descriptions[label] = text

        precautions = None
        label = (care or {}).get("label")
        if (care or {}).get("kind") in PRECAUTION_KINDS and isinstance(label, str):
            items = self.precautions(label)
            if items:
                precautions = {"label": label, "items": items, "note": PRECAUTION_NOTE}
        return {"descriptions": descriptions, "precautions": precautions}
