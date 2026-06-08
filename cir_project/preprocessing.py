from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


DEFAULT_TENOR_MAP = {
    "3m": 0.25,
    "6m": 0.50,
    "9m": 0.75,
    "1y": 1.0,
    "2y": 2.0,
    "3y": 3.0,
    "5y": 5.0,
    "7y": 7.0,
    "10y": 10.0,
    "20y": 20.0,
    "30y": 30.0,
}

TENOR_ALIASES = {
    "zc025yr": "3m",
    "zc050yr": "6m",
    "zc075yr": "9m",
    "zc100yr": "1y",
    "zc200yr": "2y",
    "zc500yr": "5y",
    "zc1000yr": "10y",
    "zc2000yr": "20y",
    "zc3000yr": "30y",
}


@dataclass(slots=True)
class PreparedYieldData:
    frame: pd.DataFrame
    date_column: str
    tenor_columns: list[str]
    tenors_in_years: dict[str, float]


def load_yield_frame(path: str | bytes | "os.PathLike[str]") -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame.columns = [_normalize_name(str(col)) for col in frame.columns]
    frame = frame.rename(columns={column: TENOR_ALIASES.get(column, column) for column in frame.columns})
    return frame


def prepare_yield_frame(
    frame: pd.DataFrame,
    date_column: str | None = None,
    tenor_map: dict[str, float] | None = None,
    require_multiple_tenors: bool = True,
) -> PreparedYieldData:
    tenor_map = tenor_map or DEFAULT_TENOR_MAP
    normalized = frame.copy()
    normalized.columns = [_normalize_name(col) for col in normalized.columns]
    normalized = normalized.rename(
        columns={column: TENOR_ALIASES.get(column, column) for column in normalized.columns}
    )

    resolved_date = _resolve_date_column(normalized.columns, date_column)
    normalized[resolved_date] = pd.to_datetime(normalized[resolved_date], errors="coerce")
    normalized = normalized.dropna(subset=[resolved_date]).sort_values(resolved_date)

    tenor_columns = [col for col in normalized.columns if col in tenor_map]
    if "3m" not in tenor_columns:
        raise ValueError("Expected a 3M column to use as the short-rate proxy.")
    if require_multiple_tenors and len(tenor_columns) < 2:
        raise ValueError("Expected at least two tenor columns in the yield dataset.")

    numeric = normalized[tenor_columns].apply(pd.to_numeric, errors="coerce")
    numeric = _fill_and_clip(numeric)
    normalized[tenor_columns] = numeric
    normalized = normalized.dropna(subset=tenor_columns).reset_index(drop=True)

    return PreparedYieldData(
        frame=normalized[[resolved_date, *tenor_columns]],
        date_column=resolved_date,
        tenor_columns=tenor_columns,
        tenors_in_years={column: tenor_map[column] for column in tenor_columns},
    )


def split_train_test(
    prepared: PreparedYieldData,
    train_fraction: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_index = max(1, int(len(prepared.frame) * train_fraction))
    train = prepared.frame.iloc[:split_index].reset_index(drop=True)
    test = prepared.frame.iloc[split_index:].reset_index(drop=True)
    return train, test


def _fill_and_clip(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.interpolate(limit_direction="both")
    cleaned = cleaned.ffill().bfill()
    for column in cleaned.columns:
        series = cleaned[column]
        median = series.median()
        mad = np.median(np.abs(series - median))
        if mad == 0 or np.isnan(mad):
            continue
        scale = 1.4826 * mad
        lower = median - 5.0 * scale
        upper = median + 5.0 * scale
        cleaned[column] = series.clip(lower=lower, upper=upper)
    return cleaned


def _resolve_date_column(columns: Iterable[str], explicit: str | None) -> str:
    normalized_columns = list(columns)
    if explicit:
        explicit_name = _normalize_name(explicit)
        if explicit_name in normalized_columns:
            return explicit_name
    for candidate in ("date", "timestamp", "day"):
        if candidate in normalized_columns:
            return candidate
    raise ValueError("Could not find a date column in the dataset.")


def _normalize_name(value: str) -> str:
    return value.strip().lower().replace(" ", "").replace("_", "")
