"""Stage 1 -- raw table validation, data-type inference, and EDA profiling
(DATA_FLOW_GUIDE.md SS2, CODING_STANDARDS.md SS4 upload rejects).

Nothing here cleans the data. This is what powers the EDA screen: summary
statistics, missing-value counts, and distribution charts computed
directly on the raw table, before Stage 2 preprocessing touches anything.
"""
import numpy as np
import pandas as pd

from app.core.columns import (
    ColumnPlan,
    canonical_labels,
    case_variant_columns,
    classify_special,
    parse_dates,
    plan_columns,
)
from app.core.errors import DataValidationError
from app.core.imbalance import detect_imbalance
from app.schemas.data import (
    CategoricalDistribution,
    ColumnSummary,
    DataProfileResponse,
    DataType,
    NumericDistribution,
)

MIN_ROWS = 50
MAX_COLUMNS = 1000  # 784 pixel columns (28x28 images) + a label must fit
NUMERIC_DISTRIBUTION_BINS = 10
CATEGORICAL_TOP_N = 20
MIN_CLASSES = 2
MAX_CLASSES = 10


def validate_raw_dataframe(df: pd.DataFrame) -> None:
    """CODING_STANDARDS.md SS4 / BUILD_SESSIONS.md Session 2 upload rejects."""
    if len(df) < MIN_ROWS:
        raise DataValidationError(
            f"Dataset has {len(df)} rows; at least {MIN_ROWS} are required.",
            details={"n_rows": len(df), "minimum": MIN_ROWS},
        )
    if len(df.columns) > MAX_COLUMNS:
        raise DataValidationError(
            f"Dataset has {len(df.columns)} columns; at most {MAX_COLUMNS} are allowed.",
            details={"n_columns": len(df.columns), "maximum": MAX_COLUMNS},
        )
    if len(df.columns) < 2:
        raise DataValidationError(
            "Dataset has no columns to learn from: only one column has values. Add at least "
            "one more column with values (or upload it without a target to look for clusters).",
            details={"columns": list(df.columns)},
        )


def resolve_target_column(
    df: pd.DataFrame, target_column: str | None, has_target: bool
) -> str | None:
    """Named by the user, defaulted to the last column, or explicitly absent
    (clustering) -- DATA_FLOW_GUIDE.md SS2."""
    if not has_target:
        return None
    if target_column is not None:
        if target_column not in df.columns:
            raise DataValidationError(
                f"Target column '{target_column}' not found in the dataset.",
                details={"target_column": target_column, "columns": list(df.columns)},
            )
        return target_column
    return df.columns[-1]


def default_target(df: pd.DataFrame, notes: list[str]) -> str:
    """The last column, unless it is an ID or a date (neither can be a target):
    then the last column that can be, with a note."""
    last = df.columns[-1]
    for column in reversed(df.columns):
        if classify_special(df, column) is None:
            if column != last:
                notes.append(f"'{last}' looks like an ID or a date, so '{column}' is the target "
                             "(change it in the Target column list).")
            return column
    return last


def infer_data_type(df: pd.DataFrame, target_column: str | None) -> DataType:
    """DATA_FLOW_GUIDE.md SS2:
    - no target given -> clustering
    - target categorical, 2-10 unique values -> classification
    - target continuous, more than 10 unique values -> regression
    A text target with more than 10 values, a single value, or a class of one
    row is refused here, with a message that says what to change.
    """
    if target_column is None:
        return "clustering"

    target = df[target_column].dropna()
    n_unique = int(target.nunique())
    if n_unique < MIN_CLASSES:
        only = f" ('{target.iloc[0]}')" if n_unique == 1 else ""
        raise DataValidationError(
            f"The target column '{target_column}' has the same value{only} in every row, "
            "so there is nothing to learn. Choose a different target column.",
            details={"target_column": target_column, "unique_values": n_unique},
        )
    is_text = not pd.api.types.is_numeric_dtype(target)
    if n_unique <= MAX_CLASSES:
        counts = target.value_counts()
        singles = [str(label) for label in counts[counts < 2].index]
        if singles:
            shown = ", ".join(f"'{label}'" for label in singles[:3])
            raise DataValidationError(
                f"The target column '{target_column}' has a class with only 1 row ({shown}). "
                "Every class needs at least 2 rows so it can appear in both training and "
                "test data. Remove those rows or choose a different target.",
                details={"target_column": target_column, "classes_with_one_row": singles},
            )
        return "classification"
    if is_text:
        raise DataValidationError(
            f"The target column '{target_column}' is text with {n_unique} different values, "
            f"but classification supports at most {MAX_CLASSES} classes. Choose a target with "
            "fewer categories, or group the rare ones first.",
            details={"target_column": target_column, "unique_values": n_unique},
        )
    return "regression"


def clean_target(
    df: pd.DataFrame, target_column: str | None, notes: list[str],
) -> pd.DataFrame:
    """Drop rows with no target value and merge spellings of one class
    ('Yes' / 'yes ' / 'YES'). Notes say what changed."""
    if target_column is None:
        return df
    target = df[target_column]
    if target.isna().all():
        raise DataValidationError(
            f"The target column '{target_column}' is empty. Choose a different target column."
        )
    n_missing = int(target.isna().sum())
    if n_missing:
        df = df[target.notna()].reset_index(drop=True)
        notes.append(f"Dropped {n_missing} rows that have no value in the target column.")
    if not pd.api.types.is_numeric_dtype(df[target_column]):
        text = df[target_column].astype(str).str.strip()
        canon = canonical_labels(text)
        merged = text.map(lambda v: canon[v.casefold()])
        if merged.nunique() < text.nunique():
            notes.append(f"Merged spellings of one class in '{target_column}' "
                         "(capitals and spaces ignored).")
        df = df.assign(**{target_column: merged})
    return df


def check_target_usable(df: pd.DataFrame, target_column: str | None) -> None:
    """An ID or date column can't be the target."""
    if target_column is None:
        return
    kind = classify_special(df, target_column)
    if kind == "id":
        raise DataValidationError(
            f"'{target_column}' looks like an ID (a different value in every row), so it "
            "can't be the target. Choose a column you want to predict.",
            details={"target_column": target_column},
        )
    if kind == "date":
        raise DataValidationError(
            f"'{target_column}' holds dates, so it can't be the target. Choose a number or "
            "a category to predict.",
            details={"target_column": target_column},
        )


def column_notes(df: pd.DataFrame, target_column: str | None, plan: ColumnPlan) -> list[str]:
    """One plain line per thing done to the feature columns."""
    notes: list[str] = []
    for column, fmt in plan.date_columns.items():
        first = parse_dates(df[column], fmt).min()
        notes.append(f"'{column}' is a date: used as days since {first:%Y-%m-%d}.")
    for column in plan.id_columns:
        notes.append(f"'{column}' is different in every row: treated as an ID and left out.")
    features = [c for c in df.columns if c != target_column]
    constant = [c for c in features if df[c].nunique(dropna=True) <= 1 and c not in plan.dropped]
    if constant:
        shown = ", ".join(f"'{c}'" for c in constant[:3]) + (", ..." if len(constant) > 3 else "")
        verb = "is" if len(constant) == 1 else "are"
        notes.append(f"{shown} {verb} the same in every row, so no signal (kept).")
    variants = case_variant_columns(df, [c for c in features if c not in plan.dropped])
    if variants:
        shown = ", ".join(f"'{c}'" for c in variants[:3])
        notes.append(f"Merged spellings that differ only in capitals or spaces in {shown}.")
    return notes


def prepare_dataset(
    df: pd.DataFrame, target_column: str | None, notes: list[str],
) -> tuple[pd.DataFrame, ColumnPlan]:
    """Everything between a parsed table and a stored dataset."""
    check_target_usable(df, target_column)
    df = clean_target(df, target_column, notes)
    if len(df) < MIN_ROWS:
        raise DataValidationError(
            f"Only {len(df)} rows are left after removing rows with no target; "
            f"at least {MIN_ROWS} are required.",
            details={"n_rows": len(df), "minimum": MIN_ROWS},
        )
    plan = plan_columns(df, target_column)
    usable = [c for c in df.columns if c != target_column and c not in plan.dropped]
    if not usable:
        raise DataValidationError(
            "Every column besides the target looks like an ID, so there is nothing to learn "
            "from. Add columns with real values.",
        )
    notes.extend(column_notes(df, target_column, plan))
    return df, plan


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series)


def _numeric_distribution(series: pd.Series) -> NumericDistribution:
    clean = series.dropna()
    if clean.empty:
        return NumericDistribution(bin_edges=[], counts=[])
    counts, edges = np.histogram(clean.to_numpy(dtype=float), bins=NUMERIC_DISTRIBUTION_BINS)
    return NumericDistribution(bin_edges=edges.tolist(), counts=counts.tolist())


def _categorical_distribution(series: pd.Series) -> CategoricalDistribution:
    clean = series.dropna().astype(str)
    value_counts = clean.value_counts()
    top = value_counts.iloc[:CATEGORICAL_TOP_N]
    other_count = int(value_counts.iloc[CATEGORICAL_TOP_N:].sum())
    return CategoricalDistribution(
        categories=top.index.tolist(),
        counts=[int(c) for c in top.to_numpy()],
        other_count=other_count,
    )


def _date_summary(series: pd.Series, fmt: str) -> dict:
    """Rows per month (per year over 3 years) plus first/last date, for Explore."""
    dates = parse_dates(series, fmt).dropna()
    if dates.empty:
        return {}
    first, last = dates.min(), dates.max()
    span = int((last - first).days)
    period = "year" if span > 3 * 365 else "month"
    counts = dates.dt.to_period("Y" if period == "year" else "M").value_counts().sort_index()
    return {
        "first_date": f"{first:%Y-%m-%d}", "last_date": f"{last:%Y-%m-%d}",
        "span_days": span, "period": period,
        "distribution": CategoricalDistribution(
            categories=[str(p) for p in counts.index], counts=[int(c) for c in counts.to_numpy()],
        ),
    }


def _role(column: str, target_column: str | None, plan: ColumnPlan) -> str:
    if column == target_column:
        return "target"
    if column in plan.id_columns:
        return "id"
    if column in plan.date_columns:
        return "date"
    return "feature"


def _profile_column(
    df: pd.DataFrame, column: str, target_column: str | None, plan: ColumnPlan,
) -> ColumnSummary:
    series = df[column]
    role = _role(column, target_column, plan)
    n = len(series)
    missing_count = int(series.isna().sum())
    missing_pct = (missing_count / n) if n else 0.0
    is_target = column == target_column

    if _is_numeric(series):
        clean = series.dropna()
        return ColumnSummary(
            name=column,
            dtype="numeric",
            role=role,
            is_target=is_target,
            missing_count=missing_count,
            missing_pct=missing_pct,
            unique_count=int(series.nunique(dropna=True)),
            distribution=_numeric_distribution(series),
            mean=float(clean.mean()) if not clean.empty else None,
            std=float(clean.std()) if len(clean) > 1 else None,
            min=float(clean.min()) if not clean.empty else None,
            max=float(clean.max()) if not clean.empty else None,
            median=float(clean.median()) if not clean.empty else None,
        )

    clean = series.dropna().astype(str)
    top_value = None
    top_value_freq = None
    if not clean.empty:
        value_counts = clean.value_counts()
        top_value = str(value_counts.index[0])
        top_value_freq = int(value_counts.iloc[0])
    date = _date_summary(series, plan.date_columns[column]) if role == "date" else {}
    return ColumnSummary(
        name=column,
        dtype="categorical",
        role=role,
        is_target=is_target,
        missing_count=missing_count,
        missing_pct=missing_pct,
        unique_count=int(series.nunique(dropna=True)),
        **{"distribution": _categorical_distribution(series), **date},
        top_value=top_value,
        top_value_freq=top_value_freq,
    )


def profile_dataset(
    data_id: str,
    df: pd.DataFrame,
    data_type: DataType,
    target_column: str | None,
    source: str,
    plan: ColumnPlan | None = None,
    notes: list[str] | None = None,
) -> DataProfileResponse:
    plan = plan or ColumnPlan()
    columns = [_profile_column(df, column, target_column, plan) for column in df.columns]

    class_imbalance = None
    if data_type == "classification" and target_column is not None:
        class_imbalance = detect_imbalance(df[target_column])

    return DataProfileResponse(
        data_id=data_id,
        source=source,
        n_rows=len(df),
        n_columns=len(df.columns),
        data_type=data_type,
        target_column=target_column,
        columns=columns,
        class_imbalance=class_imbalance,
        notes=notes or [],
    )
