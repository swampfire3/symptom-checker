from pathlib import Path

import pandas as pd
import pytest

from src.disease_info import (
    ALLOWED_PRECAUTIONS,
    DiseaseInfo,
    severity_level,
)

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def write_sidecars(tmp_path, descriptions=None, precautions=None, severity=None):
    pd.DataFrame(
        descriptions
        or {"Disease": ["Alpha", "Beta "], "Description": ["About alpha.", "About beta."]}
    ).to_csv(tmp_path / "symptom_Description.csv", index=False)
    pd.DataFrame(
        precautions
        or {
            "Disease": ["Alpha", "Beta"],
            "Precaution_1": ["rest", "consult doctor"],
            "Precaution_2": ["medication", None],
            "Precaution_3": ["Rest", "drink plenty of water"],
        }
    ).to_csv(tmp_path / "symptom_precaution.csv", index=False)
    pd.DataFrame(
        severity
        or {"Symptom": ["cough", "high fever", "chest_pain"], "weight": [4, 7, 7]}
    ).to_csv(tmp_path / "Symptom-severity.csv", index=False)
    return DiseaseInfo(tmp_path)


def test_description_strips_label_whitespace(tmp_path):
    info = write_sidecars(tmp_path)
    assert info.description("Alpha") == "About alpha."
    assert info.description("Beta") == "About beta."
    assert info.description("Gamma") is None


def test_precautions_keep_only_allowed_unique_items(tmp_path):
    info = write_sidecars(tmp_path)
    assert info.precautions("Alpha") == ["Rest"]
    assert info.precautions("Beta") == ["Consult doctor", "Drink plenty of water"]
    assert info.precautions("Gamma") == []


def test_missing_files_degrade_to_empty_results(tmp_path):
    info = DiseaseInfo(tmp_path)
    assert info.description("Alpha") is None
    assert info.precautions("Alpha") == []
    assert info.severity(["cough"]) is None


def test_severity_uses_the_most_severe_selected_symptom(tmp_path):
    info = write_sidecars(tmp_path)
    result = info.severity(["cough", "high_fever"])
    assert result["level"] == "high"
    assert result["total"] == 11
    assert result["max_weight"] == 7
    assert result["scored"] == [
        {"symptom": "high_fever", "weight": 7},
        {"symptom": "cough", "weight": 4},
    ]
    assert result["unscored"] == []


def test_severity_reports_symptoms_without_a_weight(tmp_path):
    info = write_sidecars(tmp_path)
    result = info.severity(["cough", "mystery"])
    assert result["level"] == "moderate"
    assert result["unscored"] == ["mystery"]


def test_severity_is_none_when_nothing_can_be_scored(tmp_path):
    info = write_sidecars(tmp_path)
    assert info.severity(["mystery"]) is None
    assert info.severity([]) is None


@pytest.mark.parametrize(
    ("weight", "level"),
    [(1, "low"), (3, "low"), (4, "moderate"), (5, "moderate"), (6, "high"), (7, "high")],
)
def test_severity_level_bands(weight, level):
    assert severity_level(weight) == level


def test_details_show_precautions_only_when_the_gate_passes(tmp_path):
    info = write_sidecars(tmp_path)
    predictions = [
        {"label": "Alpha", "probability": 0.8},
        {"label": "Beta", "probability": 0.1},
    ]

    confident = info.details(predictions, {"kind": "specialty", "label": "Alpha"})
    assert confident["descriptions"] == {"Alpha": "About alpha.", "Beta": "About beta."}
    assert confident["precautions"]["label"] == "Alpha"
    assert confident["precautions"]["items"] == ["Rest"]
    assert "not medical advice" in confident["precautions"]["note"].lower()

    for kind in ("uncertain", "unavailable", "emergency"):
        gated = info.details(predictions, {"kind": kind, "label": "Alpha"})
        assert gated["precautions"] is None
        assert gated["descriptions"]["Alpha"] == "About alpha."


def test_details_omit_precautions_when_none_survive_the_filter(tmp_path):
    info = write_sidecars(
        tmp_path,
        precautions={"Disease": ["Alpha"], "Precaution_1": ["medication"]},
    )
    result = info.details(
        [{"label": "Alpha", "probability": 0.9}], {"kind": "specialty", "label": "Alpha"}
    )
    assert result["precautions"] is None


# The checks below run against the real dataset files.


def real_info():
    return DiseaseInfo(RAW_DIR)


def test_every_allowed_precaution_exists_in_the_dataset():
    # Guards against typos in the allow list: each entry must match real text.
    raw = pd.read_csv(RAW_DIR / "symptom_precaution.csv").drop(columns="Disease")
    present = {
        str(value).strip().lower()
        for value in raw.to_numpy().ravel()
        if isinstance(value, str) and value.strip()
    }
    assert set(ALLOWED_PRECAUTIONS) <= present


def test_real_dataset_hides_treatment_advice():
    info = real_info()
    shown = {item.lower() for label in info.labels for item in info.precautions(label)}
    for blocked in ("increase vitamin c intake", "salt baths", "avoid fatty spicy food",
                    "drink sugary drinks", "use antibiotics", "medication", "chew or swallow asprin",
                    "take radioactive iodine treatment", "try acupuncture",
                    "take probiotics"):
        assert blocked not in shown
    assert "Call ambulance" in info.precautions("Heart attack")


def test_display_fixes_correct_spelling():
    assert "Wash hands thoroughly" in real_info().precautions("hepatitis A")


def test_real_dataset_covers_every_model_label():
    from src.specialties import SPECIALTY_BY_LABEL

    info = real_info()
    for label in SPECIALTY_BY_LABEL:
        assert info.description(label), label


def test_real_dataset_weights_the_misspelled_urine_symptom():
    result = real_info().severity(["foul_smell_of_urine"])
    assert result["scored"] == [{"symptom": "foul_smell_of_urine", "weight": 5}]


def test_only_allowed_tips_are_ever_shown():
    from src.disease_info import DISPLAY_FIXES

    allowed_display = {
        DISPLAY_FIXES.get(item, item).lower() for item in ALLOWED_PRECAUTIONS
    }
    info = real_info()
    for label in info.labels:
        for item in info.precautions(label):
            assert item.lower() in allowed_display, (label, item)


def test_uti_tips_no_longer_include_a_vitamin_remedy():
    assert real_info().precautions("Urinary tract infection") == ["Drink plenty of water"]


def test_duplicate_severity_rows_keep_the_higher_weight(tmp_path):
    info = write_sidecars(
        tmp_path,
        severity={"Symptom": ["fluid_overload", "fluid overload"], "weight": [6, 4]},
    )
    result = info.severity(["fluid_overload"])
    assert result["max_weight"] == 6
    assert result["level"] == "high"


def test_real_fluid_overload_weight_is_six():
    assert real_info().severity(["fluid_overload"])["max_weight"] == 6


def test_metadata_matches_only_its_own_dataset(tmp_path):
    (tmp_path / "dataset.csv").write_text("Disease,Symptom_1\nAlpha,cough\n")
    info = write_sidecars(tmp_path)
    assert info.matches(None) is True
    assert info.matches(info.dataset_sha256) is True
    assert info.matches("0" * 64) is False
    assert DiseaseInfo(tmp_path / "missing").matches("0" * 64) is False
