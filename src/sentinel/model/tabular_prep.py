"""Preprocessing for the neural-network comparison model, fitted on the training split only.

Trees take raw values; a neural network needs numbers on similar scales. This module turns
the model features into standardised numeric inputs plus missing-value flags, and the
category into an integer code for an embedding. It uses no PyTorch, so it is tested in CI.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

CATEGORY_COL = "category"
# Heavily skewed, non-negative features: log1p before standardising.
LOG_COLUMNS = ["amt", "city_pop", "avg_amt_30d", "amt_ratio_30d"]


@dataclass(frozen=True)
class TabularPrep:
    """Everything learned from the training split; apply with transform()."""

    numeric: list[str]
    fill: dict[str, float]
    means: dict[str, float]
    stds: dict[str, float]
    flag_columns: list[str]
    categories: list[str]

    @property
    def n_inputs(self) -> int:
        """Numeric inputs per row: the features plus one missing flag per flagged column."""
        return len(self.numeric) + len(self.flag_columns)

    def transform(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Numeric inputs (float32) and category codes (int64; 0 means unknown)."""
        values = _logged(frame[self.numeric])
        flags = values[self.flag_columns].isna().to_numpy(np.float32)
        values = values.fillna(self.fill)
        scaled = (values - pd.Series(self.means)) / pd.Series(self.stds)
        numeric = np.hstack([scaled[self.numeric].to_numpy(np.float32), flags])
        codes = {name: i + 1 for i, name in enumerate(self.categories)}
        category = frame[CATEGORY_COL].astype(str).map(codes).fillna(0).to_numpy(np.int64)
        return numeric, category


def _logged(values: pd.DataFrame) -> pd.DataFrame:
    """A float copy with log1p applied to the skewed columns (negatives clipped to 0)."""
    values = values.astype(float).copy()
    for column in LOG_COLUMNS:
        if column in values:
            values[column] = np.log1p(values[column].clip(lower=0))
    return values


def fit_prep(train: pd.DataFrame, numeric: list[str]) -> TabularPrep:
    """Learn fill values, scaling and the category list from the training split."""
    values = _logged(train[numeric])
    fill = values.median().to_dict()
    filled = values.fillna(fill)
    stds = filled.std().replace(0, 1.0).fillna(1.0)
    return TabularPrep(
        numeric=list(numeric),
        fill=fill,
        means=filled.mean().to_dict(),
        stds=stds.to_dict(),
        flag_columns=[c for c in numeric if values[c].isna().any()],
        categories=sorted(train[CATEGORY_COL].astype(str).unique()),
    )
