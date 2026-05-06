"""
inference.py – Alzheimer's Risk Prediction Inference Pipeline
=============================================================
Loads trained artefacts once (cached) and exposes a single `predict(raw_input)`
function that returns a structured risk assessment.

Key improvements over the original:
  * Model cache – artefacts are loaded from disk exactly once per process.
  * Vectorised defuzzification – np-array operations replace the Python for-loop
    that iterated over the 100-point universe.
  * Threshold alignment – the binary prediction threshold (0.5) now matches the
    fusion notebook exactly.
  * Docstrings + type hints throughout.
"""

import os
import pickle
from functools import lru_cache
from typing import Dict, List

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(_PROJECT_ROOT, "models")

# ---------------------------------------------------------------------------
# Model cache
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _load_all_models() -> dict:
    """Load all model artefacts from disk (called at most once per process)."""
    def _pkl(name: str):
        path = os.path.join(MODELS_DIR, name)
        with open(path, "rb") as fh:
            return pickle.load(fh)

    return {
        "scaler":          _pkl("scaler.pkl"),
        "features":        _pkl("selected_features.pkl"),
        "ann":             _pkl("ann_model.pkl"),
        "nb":              _pkl("naive_bayes.pkl"),
        "fusion_weights":  _pkl("fusion_weights.pkl"),
        "fuzzy_params":    _pkl("best_fuzzy_params.pkl"),
    }

# ---------------------------------------------------------------------------
# Fuzzy membership functions
# ---------------------------------------------------------------------------

def _trimf(x: float, a: float, b: float, c: float) -> float:
    """Triangular membership function."""
    if x <= a or x >= c:
        return 0.0
    if x <= b:
        return (x - a) / (b - a + 1e-9)
    return (c - x) / (c - b + 1e-9)


def _trapmf(x: float, a: float, b: float, c: float, d: float) -> float:
    """Trapezoidal membership function."""
    if x <= a or x >= d:
        return 0.0
    if x <= b:
        return (x - a) / (b - a + 1e-9)
    if x <= c:
        return 1.0
    return (d - x) / (d - c + 1e-9)


# ---------------------------------------------------------------------------
# Fuzzy inference (vectorised defuzzification)
# ---------------------------------------------------------------------------

#: Features consumed by the fuzzy subsystem (must match training notebooks).
FUZZY_KEYS: List[str] = [
    "MMSE", "FunctionalAssessment", "ADL", "MemoryComplaints", "Age"
]

#: Indices whose *high* membership maps to *low* risk (good scores → low risk).
_INVERSE_RISK_INDICES = {0, 1, 2}  # MMSE, FunctionalAssessment, ADL

#: Pre-built universe for defuzzification (shape: (100,))
_UNIVERSE = np.linspace(0.0, 1.0, 100)

# Pre-compute output membership values for each universe point once.
# low-output MF  : trimf(u, 0.0, 0.2, 0.4)
# med-output MF  : trimf(u, 0.3, 0.5, 0.7)
# high-output MF : trimf(u, 0.6, 0.8, 1.0)
_MF_LOW  = np.array([_trimf(u, 0.0, 0.2, 0.4) for u in _UNIVERSE])
_MF_MED  = np.array([_trimf(u, 0.3, 0.5, 0.7) for u in _UNIVERSE])
_MF_HIGH = np.array([_trimf(u, 0.6, 0.8, 1.0) for u in _UNIVERSE])


def _fuzzy_score(features_dict: dict, params: np.ndarray) -> float:
    """
    Compute a defuzzified Mamdani fuzzy risk score in [0, 1].

    Parameters
    ----------
    features_dict:
        Mapping of feature name → *scaled* feature value.
    params:
        Flat array of fuzzy membership parameters (5 values per feature).

    Returns
    -------
    float
        Crisp risk score: 0 = low risk, 1 = high risk.
    """
    low_risk: List[float] = []
    med_risk: List[float] = []
    high_risk: List[float] = []

    available_keys = [k for k in FUZZY_KEYS if k in features_dict]
    for i, key in enumerate(available_keys):
        v = float(features_dict.get(key, 0.5))
        base = i * 5
        if base + 5 <= len(params):
            p = params[base: base + 5]
        else:
            p = np.array([0.2, 0.35, 0.5, 0.65, 0.8])

        mlow  = _trapmf(v, 0.0, 0.0, p[0], p[1])
        mmed  = _trimf(v,  p[1], p[2], p[3])
        mhigh = _trapmf(v, p[3], p[4], 1.0, 1.0)

        # For MMSE / FA / ADL: low *feature* value → high *risk*
        if i in _INVERSE_RISK_INDICES:
            low_risk.append(mhigh)
            high_risk.append(mlow)
        else:
            low_risk.append(mlow)
            high_risk.append(mhigh)
        med_risk.append(mmed)

    if not low_risk:
        return 0.5

    act_low  = max(low_risk)
    act_med  = max(med_risk)
    act_high = max(high_risk)

    # Vectorised Mamdani aggregation + centroid defuzzification
    agg = np.maximum.reduce([
        np.minimum(act_low,  _MF_LOW),
        np.minimum(act_med,  _MF_MED),
        np.minimum(act_high, _MF_HIGH),
    ])
    denom = agg.sum()
    return float((_UNIVERSE * agg).sum() / denom) if denom > 1e-9 else 0.5


# ---------------------------------------------------------------------------
# Risk labelling
# ---------------------------------------------------------------------------

def _risk_label(score: float) -> str:
    if score < 0.35:
        return "Low Risk"
    if score < 0.65:
        return "Medium Risk"
    return "High Risk"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def predict(raw_input: Dict[str, float]) -> dict:
    """
    Run end-to-end inference for a single patient.

    Parameters
    ----------
    raw_input:
        Dictionary mapping *unscaled* feature names to their raw values.
        Missing features default to 0.0.

    Returns
    -------
    dict with keys:
        prediction   – int  (0 = No Alzheimer, 1 = Alzheimer)
        risk_label   – str  ("Low Risk" | "Medium Risk" | "High Risk")
        risk_score   – float, fused probability in [0, 1]
        ann_prob     – float, ANN class-1 probability
        nb_prob      – float, Naïve Bayes class-1 probability
        fuzzy_score  – float, Mamdani defuzzified score
    """
    models = _load_all_models()

    scaler         = models["scaler"]
    selected_feats = models["features"]
    ann            = models["ann"]
    nb             = models["nb"]
    fusion_weights = models["fusion_weights"]
    fuzzy_params   = models["fuzzy_params"]

    # ----- Feature extraction & scaling -----
    row = np.array([[raw_input.get(f, 0.0) for f in selected_feats]])
    row_scaled = scaler.transform(row)
    scaled_dict = {f: float(row_scaled[0, i]) for i, f in enumerate(selected_feats)}

    # ----- Individual model scores -----
    ann_prob  = float(ann.predict_proba(row_scaled)[0, 1])
    nb_prob   = float(nb.predict_proba(row_scaled)[0, 1])
    fz_score  = _fuzzy_score(scaled_dict, fuzzy_params)

    # ----- Weighted fusion -----
    w       = fusion_weights
    total_w = w["ann"] + w["bayes"] + w["fuzzy"]
    fused   = (w["ann"] * ann_prob + w["bayes"] * nb_prob + w["fuzzy"] * fz_score) / total_w

    return {
        "prediction":  int(fused >= 0.5),
        "risk_label":  _risk_label(fused),
        "risk_score":  round(fused, 4),
        "ann_prob":    round(ann_prob, 4),
        "nb_prob":     round(nb_prob, 4),
        "fuzzy_score": round(fz_score, 4),
    }
