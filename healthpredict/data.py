"""Loading and cleaning the diabetes dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import DEFAULT_DATA_PATH, FEATURE_NAMES, TARGET, ZERO_MEANS_MISSING


def load_raw(path: Path | str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    df = pd.read_csv(path)
    missing = set(FEATURE_NAMES + (TARGET,)) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    return df


def clean(df: pd.DataFrame, deduplicate: bool = True) -> pd.DataFrame:
    """Keep model columns, drop repeated patients and mark impossible zeros as missing.

    The Kaggle "Healthcare-Diabetes" CSV is an expanded copy of the Pima Indians dataset:
    2,768 rows but only 778 distinct patients. Without de-duplication the same patient lands in
    both train and test folds and the scores look better than they are.
    """
    out = df[list(FEATURE_NAMES) + [TARGET]].copy()
    if deduplicate:
        out = out.drop_duplicates().reset_index(drop=True)
    for col in ZERO_MEANS_MISSING:
        out[col] = out[col].replace(0, np.nan)
    return out


def load_dataset(path: Path | str = DEFAULT_DATA_PATH, deduplicate: bool = True):
    df = clean(load_raw(path), deduplicate=deduplicate)
    return df[list(FEATURE_NAMES)], df[TARGET].astype(int)
