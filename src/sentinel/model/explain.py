"""Per-transaction explanations: how much each feature pushed this score up or down.

LightGBM's pred_contrib returns SHAP values: one share per feature plus a base value, in
log-odds, which add up exactly to the model's raw score. Positive shares push toward fraud.
"""

import math

import lightgbm as lgb
import pandas as pd


def _plain(value):
    """A JSON-friendly value: None for missing, Python numbers, text for categories."""
    if value is None or (isinstance(value, float) and math.isnan(value)) or pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value if isinstance(value, int | float) else str(value)


def explain(booster: lgb.Booster, row: pd.DataFrame, top: int = 5) -> tuple[float, list[dict]]:
    """The base value and the `top` features with the strongest pushes, strongest first."""
    shares = booster.predict(row, pred_contrib=True)[0]
    first = row.iloc[0]
    contributions = [
        {"feature": name, "value": _plain(first[name]), "shap": round(float(share), 4)}
        for name, share in zip(row.columns, shares[:-1], strict=True)
    ]
    contributions.sort(key=lambda c: -abs(c["shap"]))
    return float(shares[-1]), contributions[:top]
