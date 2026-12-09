"""Honest column handling: which columns are dates, which are IDs.

Decided once per dataset at ingest (plan_columns) and then reused unchanged
by every training run and by Predict, so a column is never treated one way
when training and another way when predicting.

- Date columns (>= DATE_MIN_PARSE_RATE of the values parse as dates) become
  "days since the first date" -- a number a model can use -- instead of being
  label-encoded into meaningless codes.
- ID columns (a different value in every row, and either named like
  id/_id/code/key or a text column with no repeats) carry no signal and are
  dropped before training. They can't be the target either.
"""
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DATE_MIN_PARSE_RATE = 0.90
# Tried in order; the first format with the best parse rate wins, so an
# ambiguous 01/02/2023 reads day-first unless the data proves month-first.
DATE_FORMATS = (
    "%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%m-%d-%Y",
    "%d.%m.%Y", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M",
    "%d %b %Y", "%b %d, %Y", "%d %B %Y", "%B %d, %Y", "%Y%m%d", "ISO8601",
)
_ID_TOKENS = {"id", "uuid", "guid", "code", "key"}
_CAMEL_ID = re.compile(r"[a-z0-9]Id$|[a-z0-9]ID$")


@dataclass
class ColumnPlan:
    """How each non-target column is treated."""

    id_columns: list[str] = field(default_factory=list)
    date_columns: dict[str, str] = field(default_factory=dict)  # name -> format

    @property
    def dropped(self) -> set[str]:
        return set(self.id_columns)


def _tokens(name: str) -> set[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    return {t for t in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if t}


def looks_like_id_name(name: str) -> bool:
    return bool(_tokens(name) & _ID_TOKENS) or bool(_CAMEL_ID.search(str(name)))


def parse_dates(series: pd.Series, fmt: str) -> pd.Series:
    """Parse with a known format; anything unparseable becomes NaT."""
    text = series.astype("string").str.strip()
    if fmt == "ISO8601":
        parsed = pd.to_datetime(text, format="ISO8601", errors="coerce")
    else:
        parsed = pd.to_datetime(text, format=fmt, errors="coerce")
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_convert(None)
    return parsed


def detect_date_format(series: pd.Series) -> str | None:
    """The date format >= 90% of the non-missing values parse with, else None.
    Only text columns are candidates -- a numeric column is never a date."""
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return None
    clean = series.dropna().astype(str).str.strip()
    clean = clean[clean != ""]
    if clean.empty:
        return None
    # Pure digits ("2023", "12345") are numbers/codes, not dates.
    if clean.str.fullmatch(r"[-+]?\d+(\.\d+)?").mean() > 0.5 and not clean.str.fullmatch(r"\d{8}").all():
        return None
    best_fmt, best_rate = None, 0.0
    for fmt in DATE_FORMATS:
        rate = float(parse_dates(clean, fmt).notna().mean())
        if rate > best_rate + 1e-9:
            best_fmt, best_rate = fmt, rate
        if best_rate == 1.0:
            break
    return best_fmt if best_rate >= DATE_MIN_PARSE_RATE else None


def to_days(series: pd.Series, fmt: str, origin: pd.Timestamp) -> np.ndarray:
    parsed = parse_dates(series, fmt)
    return ((parsed - origin).dt.total_seconds() / 86400.0).to_numpy(dtype=np.float64)


def _is_unique_per_row(series: pd.Series) -> bool:
    return bool(series.notna().all() and series.nunique() == len(series))


def plan_columns(df: pd.DataFrame, target_column: str | None = None) -> ColumnPlan:
    plan = ColumnPlan()
    for column in df.columns:
        if column == target_column:
            continue
        series = df[column]
        fmt = detect_date_format(series)
        if fmt is not None:
            plan.date_columns[column] = fmt
            continue
        if _is_unique_per_row(series):
            is_text = not pd.api.types.is_numeric_dtype(series)
            if looks_like_id_name(column) or is_text:
                plan.id_columns.append(column)
    return plan


def classify_special(df: pd.DataFrame, column: str) -> str | None:
    """'id' / 'date' when a column would be treated that way (for the target
    check, where the target itself is exempt from plan_columns)."""
    series = df[column]
    if detect_date_format(series) is not None:
        return "date"
    if _is_unique_per_row(series) and (
        looks_like_id_name(column) or not pd.api.types.is_numeric_dtype(series)
    ):
        return "id"
    return None


def case_variant_columns(df: pd.DataFrame, columns: list[str]) -> list[str]:
    """Text columns where 'Gold' and 'gold ' are the same category."""
    out = []
    for column in columns:
        series = df[column]
        if pd.api.types.is_numeric_dtype(series):
            continue
        text = series.dropna().astype(str)
        if text.str.strip().str.casefold().nunique() < text.nunique():
            out.append(column)
    return out


def canonical_labels(values: pd.Series) -> dict[str, str]:
    """casefolded+stripped key -> the most common spelling of that category."""
    text = values.dropna().astype(str).str.strip()
    out: dict[str, str] = {}
    for key, group in text.groupby(text.str.casefold(), sort=False):
        out[key] = group.value_counts().index[0]
    return out
