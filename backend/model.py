"""Peregrine-1 classifier wrapper for the Name That LLM backend.

This replaces the older TF-IDF + stylometry logistic-regression pipeline (the
40 MB `model.joblib` / `logreg_222k_bundle.joblib` pair). The classifier is now a
fine-tuned ModernBERT-large encoder with four heads:

    model class (41)  |  lab (20)  |  version (113, auxiliary)  |  frontier (binary)

Weights and taxonomy come from the Hugging Face Hub repo `Sidhu2690/Who_Are_You`;
`download_models.py` fetches them into `backend/artifacts/` once per Actions-cache
miss. The forward pass lives in the vendored `peregrine.py` (a byte-identical copy
of the `peregrine.py` in the Hub repo), so there is a single source of truth.

CPU only: the demo runs on a GitHub-hosted runner, so the model is loaded in fp32
and scored on CPU. One 320-token window takes roughly 1-2 s there.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

HUB_REPO = "Sidhu2690/Who_Are_You"
BACKEND_DIR = Path(__file__).resolve().parent
ARTIFACTS = BACKEND_DIR / "artifacts"

_LOCK = threading.Lock()
_CLASSIFIER = None
_CLASS_LAB: dict[str, str] = {}


def load_classifier(device: str | None = None):
    """Load the model once and reuse it for every request."""
    global _CLASSIFIER, _CLASS_LAB
    if _CLASSIFIER is not None:
        return _CLASSIFIER

    with _LOCK:
        if _CLASSIFIER is None:
            import sys

            if str(BACKEND_DIR) not in sys.path:
                sys.path.insert(0, str(BACKEND_DIR))
            from peregrine import Peregrine

            taxonomy = json.loads((ARTIFACTS / "taxonomy.json").read_text(encoding="utf-8"))
            _CLASS_LAB = dict(taxonomy["class_lab"])
            _CLASSIFIER = Peregrine(str(ARTIFACTS), device=device or "cpu")
    return _CLASSIFIER


def class_lab(label: str) -> str:
    """'claude-sonnet' -> 'Anthropic'."""
    if not _CLASS_LAB:
        load_classifier()
    return _CLASS_LAB.get(label, "Unknown")


def classify(text: str, top_models: int | None = None) -> dict:
    """Score one passage.

    Returns the payload the static front end consumes:

        {
          "confidences": [{"label": "claude-sonnet", "confidence": 0.31, "lab": "Anthropic"}, ...],
          "labs":        [{"lab": "Anthropic", "confidence": 0.44}, ...],
          "frontier":    {"probability": 0.08, "label": "no"},
          "tokens": 512, "windows": 2
        }
    """
    classifier = load_classifier()
    result = classifier(text)

    models = sorted(result["model"].items(), key=lambda kv: -kv[1])
    if top_models is not None:
        models = models[:top_models]

    labs = sorted(result["lab"].items(), key=lambda kv: -kv[1])
    frontier_p = float(result["frontier"])
    return {
        "confidences": [
            {"label": name, "confidence": float(p), "lab": class_lab(name)} for name, p in models
        ],
        "labs": [{"lab": name, "confidence": float(p)} for name, p in labs],
        "frontier": {"probability": frontier_p, "label": "yes" if frontier_p >= 0.5 else "no"},
        "tokens": int(result["tokens"]),
        "windows": int(result["windows"]),
    }


def predict_proba(text: str) -> dict[str, float]:
    """Backwards-compatible label -> probability mapping."""
    return {item["label"]: item["confidence"] for item in classify(text)["confidences"]}
