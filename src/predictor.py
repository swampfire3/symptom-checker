"""Load a trained model bundle and create predictions."""

import pickle
import threading
from pathlib import Path

import joblib
import pandas as pd

from src.explain import explain_prediction
from src.followup import suggest_followups
from src.modeling import validate_bundle
from src.preprocessing import normalize_symptom

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "symptom_disease_model.joblib"


class ModelNotReadyError(RuntimeError):
    """Raised when a model has not yet been trained or saved."""


class Predictor:
    def __init__(self, model_path=MODEL_PATH):
        self.model_path = Path(model_path)
        # The bundle and the file stamp it was loaded from are stored
        # together, under a lock, so concurrent reloads during retraining
        # can never pair an old bundle with a new stamp.
        self._cached = None  # (stamp, bundle)
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            return self._load_locked()

    def _load_locked(self):
        try:
            stamp = self.model_path.stat().st_mtime_ns
        except FileNotFoundError:
            self._cached = None
            raise ModelNotReadyError(
                "The prediction model is not available yet. Add a dataset to "
                "data/raw/ and run python train_model.py first."
            ) from None
        if self._cached is not None and self._cached[0] == stamp:
            return self._cached[1]
        try:
            bundle = joblib.load(self.model_path)
            validate_bundle(bundle)
        except (
            OSError,
            EOFError,
            KeyError,
            ImportError,
            pickle.UnpicklingError,
            ValueError,
        ) as exc:
            raise ModelNotReadyError(
                f"The saved model cannot be used: {exc}"
            ) from exc
        self._cached = (stamp, bundle)
        return bundle

    def bundle(self):
        """Return the loaded bundle, reloading it if the file changed."""
        return self._load()

    @property
    def symptoms(self):
        return self._load()["feature_names"]

    @property
    def labels(self):
        return list(self._load()["labels"])

    @property
    def model_name(self):
        return self._load()["model_name"]

    @staticmethod
    def _build_features(selected_symptoms, feature_names):
        if not isinstance(selected_symptoms, (list, tuple, set)):
            raise ValueError("Symptoms must be supplied as a list.")
        normalized_selected = {
            normalize_symptom(symptom) for symptom in selected_symptoms
        }
        if "" in normalized_selected:
            raise ValueError("Symptoms cannot be blank.")
        valid = set(feature_names)
        unknown = sorted(normalized_selected - valid)
        if unknown:
            raise ValueError("Unknown symptom(s): " + ", ".join(unknown))
        row = {name: int(name in normalized_selected) for name in feature_names}
        return pd.DataFrame([row], columns=feature_names)

    def predict(self, selected_symptoms):
        bundle = self._load()
        features = self._build_features(selected_symptoms, bundle["feature_names"])
        return str(bundle["model"].predict(features)[0])

    def top_predictions(self, selected_symptoms, k=3):
        """Return the most likely labels, with probabilities when available."""
        return self._top_predictions(self._load(), selected_symptoms, k)

    def analyze(self, selected_symptoms, k=3, want_followups=None):
        """Return predictions, the model name, a leave-one-out explanation of
        the top label, and follow-up symptom suggestions, all from one loaded
        bundle.

        Reading both from the same snapshot keeps a caller from pairing scores
        with metadata from a different bundle if the file is replaced between
        two separate loads.

        ``want_followups(predictions, model_name)`` lets the caller skip the
        follow-up search (a batched model call) when it will not show them.
        """
        bundle = self._load()
        predictions = self._top_predictions(bundle, selected_symptoms, k)
        explanation = None
        if predictions and predictions[0]["probability"] is not None:
            explanation = explain_prediction(
                bundle, selected_symptoms, predictions[0]["label"]
            )
        followups = None
        if want_followups is None or want_followups(predictions, str(bundle["model_name"])):
            followups = suggest_followups(bundle, selected_symptoms, predictions)
        return {
            "model_name": str(bundle["model_name"]),
            "trained_at": bundle.get("trained_at"),
            "dataset_sha256": (bundle.get("dataset") or {}).get("sha256"),
            "symptoms": list(bundle["feature_names"]),
            "predictions": predictions,
            "explanation": explanation,
            "followups": followups,
        }

    @staticmethod
    def _top_predictions(bundle, selected_symptoms, k):
        if not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer.")
        features = Predictor._build_features(
            selected_symptoms, bundle["feature_names"]
        )
        model = bundle["model"]
        if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
            return [
                {
                    "label": str(model.predict(features)[0]),
                    "probability": None,
                }
            ]

        probabilities = model.predict_proba(features)[0]
        ranked = sorted(
            zip(model.classes_, probabilities),
            key=lambda item: item[1],
            reverse=True,
        )
        return [
            {"label": str(label), "probability": float(probability)}
            for label, probability in ranked[:k]
            if probability > 0
        ]
