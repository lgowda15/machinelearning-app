"""CSV reading that survives real-world files.

Handles, without the person doing anything: a UTF-8 BOM, ";" / tab / "|"
delimiters, "1,234" thousands separators, European "1,5" decimals (with a ";"
file), "NA" / "N/A" / "-" / "" as missing, duplicate and blank headers, stray
header whitespace, and all-empty columns. Everything it changed is returned as
plain-English notes, which Explore shows. Anything it cannot read is refused
with a message a person can act on.
"""
import csv
import io
import re

import numpy as np
import pandas as pd

from app.core.errors import DataValidationError

MISSING_TOKENS = {
    "", "na", "n/a", "nan", "null", "none", "nil", "-", "--", "?", "#n/a", "missing",
}
_CANDIDATE_DELIMITERS = [",", ";", "\t", "|"]
_THOUSANDS = re.compile(r"^[-+]?\d{1,3}(,\d{3})+(\.\d+)?$")
_EURO_THOUSANDS = re.compile(r"^[-+]?\d{1,3}(\.\d{3})+,\d+$")
_EURO_DECIMAL = re.compile(r"^[-+]?\d+,\d+$")
_PLAIN_NUMBER = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")
_CURRENCY = re.compile(r"^([-+]?)[$€£]\s?")


def _decode(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            return raw.decode(encoding)
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise DataValidationError(
        "Could not read the file as text. Save it as a UTF-8 CSV and upload it again."
    )


def _detect_delimiter(text: str) -> str:
    lines = [ln for ln in text.splitlines()[:20] if ln.strip()]
    if not lines:
        raise DataValidationError("The file is empty. Upload a CSV with a header row and data rows.")
    best, best_score = ",", -1.0
    for delim in _CANDIDATE_DELIMITERS:
        counts = [len(next(csv.reader([ln], delimiter=delim))) for ln in lines]
        if counts[0] < 2:
            continue
        consistency = sum(c == counts[0] for c in counts) / len(counts)
        score = consistency * 1000 + counts[0]
        if score > best_score:
            best, best_score = delim, score
    return best


def _unique_headers(header: list[str], notes: list[str]) -> list[str]:
    cleaned: list[str] = []
    stripped = False
    for i, raw_name in enumerate(header):
        name = (raw_name or "").strip()
        stripped |= name != (raw_name or "")
        if not name or name.lower().startswith("unnamed:"):
            name = f"column_{i + 1}"
            notes.append(f"Column {i + 1} had no header; it is called '{name}'.")
        cleaned.append(name)
    if stripped:
        notes.append("Removed extra spaces around some column names.")
    seen: dict[str, int] = {}
    out: list[str] = []
    for name in cleaned:
        key = name.casefold()
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            new = f"{name}_{seen[key]}"
            while new.casefold() in {o.casefold() for o in out} | {c.casefold() for c in cleaned}:
                seen[key] += 1
                new = f"{name}_{seen[key]}"
            notes.append(f"Column name '{name}' appears more than once; the repeat is called '{new}'.")
            out.append(new)
        else:
            out.append(name)
    return out


def _convert_numeric(column: pd.Series, euro_decimal: bool) -> pd.Series | None:
    """The column as numbers when every non-missing value is one, else None."""
    values = column.dropna()
    if values.empty:
        return None
    cleaned = values.str.replace(_CURRENCY, r"\1", regex=True).str.replace("%", "", regex=False).str.strip()
    cleaned = cleaned.str.replace(r"(?<=\d)[  ](?=\d{3}\b)", "", regex=True)
    if euro_decimal:
        # A ";"-separated file: "1,5" and "1,234" are decimals, "1.234,5" has dot thousands.
        dotted = cleaned.str.match(_EURO_THOUSANDS)
        cleaned = cleaned.where(~dotted, cleaned.str.replace(".", "", regex=False))
        is_euro = cleaned.str.match(_EURO_DECIMAL)
        cleaned = cleaned.where(~is_euro, cleaned.str.replace(",", ".", regex=False))
    else:
        is_thousands = cleaned.str.match(_THOUSANDS)
        cleaned = cleaned.where(~is_thousands, cleaned.str.replace(",", "", regex=False))
    if not cleaned.str.match(_PLAIN_NUMBER).all():
        return None
    out = pd.Series(np.nan, index=column.index, dtype="float64")
    out.loc[values.index] = pd.to_numeric(cleaned)
    if (out.dropna() % 1 == 0).all() and out.abs().max() < 1e15:
        return out if out.isna().any() else out.astype("int64")
    return out


def parse_csv(raw: bytes, *, for_prediction: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """Returns the table and the plain-English notes about what was tidied.

    for_prediction keeps every column (even an empty one in a one-row file),
    because Predict must present exactly the columns the model trained on.
    """
    text = _decode(raw)
    delimiter = _detect_delimiter(text)
    notes: list[str] = []
    try:
        frame = pd.read_csv(
            io.StringIO(text), sep=delimiter, header=None, dtype=str,
            keep_default_na=False, skip_blank_lines=True, skipinitialspace=True,
        )
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError(
            "The file is empty. Upload a CSV with a header row and data rows."
        ) from exc
    except (pd.errors.ParserError, ValueError) as exc:
        raise DataValidationError(
            "Could not read this file as a table: some rows have a different number of "
            f"columns than the header. Check for stray quotes or delimiters. ({exc})"
        ) from exc
    if frame.shape[1] < 1 or frame.shape[0] < 1:
        raise DataValidationError("The file has no columns. Upload a CSV with a header row.")
    if delimiter != ",":
        label = {";": "semicolons", "\t": "tabs", "|": "pipes"}[delimiter]
        notes.append(f"The columns were separated by {label}; they were read correctly.")
    if text.startswith("﻿") or raw.startswith(b"\xef\xbb\xbf"):
        notes.append("Removed an invisible byte-order mark from the start of the file.")

    header = _unique_headers(frame.iloc[0].tolist(), notes)
    body = frame.iloc[1:].reset_index(drop=True)
    body.columns = header

    euro_decimal = delimiter != ","
    converted_thousands: list[str] = []
    converted_missing = 0
    out = pd.DataFrame(index=body.index)
    for name in header:
        col = body[name].astype(str).str.strip()
        is_missing = col.str.casefold().isin(MISSING_TOKENS)
        converted_missing += int((is_missing & (col != "")).sum())
        col = col.mask(is_missing)
        numeric = _convert_numeric(col, euro_decimal)
        if numeric is not None:
            if not euro_decimal and col.dropna().str.contains(r"\d,\d{3}\b", regex=True).any():
                converted_thousands.append(name)
            out[name] = numeric
        else:
            out[name] = col
    if converted_missing:
        notes.append(f"Treated {converted_missing} entries such as NA, N/A or - as missing.")
    if converted_thousands:
        notes.append("Read numbers with thousands separators (like 1,234) as numbers in: "
                     + ", ".join(converted_thousands[:5]) + ".")

    if not for_prediction:
        empty = [c for c in out.columns if out[c].isna().all()]
        if empty:
            out = out.drop(columns=empty)
            notes.append("Dropped empty columns (no values at all): " + ", ".join(empty) + ".")
        if out.shape[1] == 0:
            raise DataValidationError("Every column in this file is empty.")
    return out, notes
