"""
Subperiod evaluation utilities.
"""

from __future__ import annotations
from typing import Dict, List
import numpy as np
import pandas as pd
from evaluation.metrics import regression_metrics


def eval_by_subperiod(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dates: np.ndarray,
    subperiods: List[Dict[str, str]],
) -> Dict[str, Dict[str, float]]:
    d = pd.to_datetime(dates)
    results: Dict[str, Dict[str, float]] = {}
    for sp in subperiods:
        name = sp["name"]
        start = pd.to_datetime(sp["start"])
        end = pd.to_datetime(sp["end"])
        mask = (d >= start) & (d <= end)
        if mask.sum() == 0:
            continue
        results[name] = regression_metrics(np.asarray(y_true)[mask], np.asarray(y_pred)[mask])
    return results
