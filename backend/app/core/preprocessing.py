"""Stage 2 -- raw table to model-ready array (DATA_FLOW_GUIDE.md SS3,
.claude/rules/backend.md).

Fixed order: split -> impute -> encode -> scale -> cast float64. Every fit
is on the training split only; the test split (and, at Stage 6, brand-new
data) is only ever transformed. This is the one place "input format" gets
decided once, for every one of the twelve models -- models receive
identical clean float64 arrays and preprocess nothing themselves
(CODING_STANDARDS.md SS4).

Decisions not spelled out in the locked docs, confirmed with the
integration lead for Session 2:
- categorical encoding: one-hot for columns with <= ONE_HOT_MAX_CARDINALITY
  unique values (fit-time, train split only), label-encode above that.
- scaling: StandardScaler applies only to columns that were numeric before
  encoding. Encoded categorical columns (one-hot 0/1, or label codes) pass
  through unscaled.

Dimensionality reduction (PCA) is a deliberate exception to "every fit is
on the training split only", confirmed with the integration lead -- see
fit_reduced_pipeline() and DECISIONS.md.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.core.columns import (
    ColumnPlan,
    canonical_labels,
    parse_dates,
    plan_columns,
    to_days,
)
from app.core.errors import DataValidationError
from app.schemas.data import DataType
from models.group_15_pca.model import PCAModel

RANDOM_STATE = 42
DEFAULT_TEST_SIZE = 0.2
ONE_HOT_MAX_CARDINALITY = 10

# Dimensionality reduction (app/routes/data.py's /reduce-dimensions).
PCA_VARIANCE_THRESHOLD = 0.95
# The dataset profile sets pca_offered only when the model-ready feature count
# (after encoding) is strictly above this. The reduce-dimensions endpoint
# itself is unrestricted.
PCA_OFFER_ABOVE_N_FEATURES = 15


_UNSTRATIFIED_NOTE = (
    "The test share is too small to keep every class in both halves, "
    "so the rows were split at random."
)


@dataclass
class _CategoricalEncoding:
    """One fitted encoding for a single categorical column."""

    column: str
    strategy: str  # "onehot" | "label"
    onehot: OneHotEncoder | None = None
    label_map: dict[str, int] = field(default_factory=dict)  # only for "label"
    unseen_code: int = -1  # code assigned to a category not seen at fit time
    # "gold" / "Gold " / "GOLD" are one category: casefolded+stripped key ->
    # the most common spelling seen at fit time.
    canonical: dict[str, str] = field(default_factory=dict)

    def feature_names(self) -> list[str]:
        if self.strategy == "onehot":
            return [f"{self.column} = {category}" for category in self.onehot.categories_[0]]
        return [self.column]

    def _canon(self, series: pd.Series) -> pd.Series:
        text = series.astype(str).str.strip()
        return text.map(lambda v: self.canonical.get(v.casefold(), v))

    def transform(self, series: pd.Series) -> np.ndarray:
        values = self._canon(series).to_numpy().reshape(-1, 1)
        if self.strategy == "onehot":
            return self.onehot.transform(values)
        codes = np.array(
            [self.label_map.get(v, self.unseen_code) for v in values.ravel()],
            dtype=np.float64,
        )
        return codes.reshape(-1, 1)


@dataclass
class FittedPreprocessors:
    """Everything needed to transform new data without refitting -- Stage 6
    reuses this instead of touching the training split again.

    pca_transformer is set only for a dataset that had dimensionality
    reduction applied (fit_reduced_pipeline); None otherwise, and
    transform() is then a pure impute/encode/scale pass, unchanged from
    before PCA existed.
    """

    numeric_columns: list[str]
    categorical_columns: list[str]
    numeric_imputer: SimpleImputer | None
    categorical_imputer: SimpleImputer | None
    encodings: dict[str, _CategoricalEncoding]
    scaler: StandardScaler | None
    feature_names: list[str]
    pca_transformer: PCAModel | None = None
    # Columns present in the raw table but not used as features (IDs, the
    # target): tolerated in new data, never trained on.
    ignored_columns: list[str] = field(default_factory=list)
    # date column -> (format, first date). Converted to days since that date.
    date_columns: dict[str, tuple[str, pd.Timestamp]] = field(default_factory=dict)

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """Column check, then dates -> days and numbers coerced. No fitting."""
        expected = set(self.numeric_columns) | set(self.categorical_columns)
        actual = set(df.columns)
        missing = expected - actual
        extra = actual - expected - set(self.ignored_columns)
        if missing or extra:
            raise DataValidationError(
                "Columns do not match the columns this model was trained on.",
                details={
                    "missing_columns": sorted(missing),
                    "unexpected_columns": sorted(extra),
                },
            )
        out = df[[c for c in df.columns if c in expected]].copy()
        for column, (fmt, origin) in self.date_columns.items():
            out[column] = to_days(out[column], fmt, origin)
        for column in self.numeric_columns:
            if column not in self.date_columns:
                out[column] = pd.to_numeric(out[column], errors="coerce")
        return out

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Apply the already-fitted pipeline to new data (no fitting)."""
        df = self._prepare(df)

        pieces = []

        if self.numeric_columns:
            numeric = self.numeric_imputer.transform(df[self.numeric_columns])
            # scaler is None when every numeric column was empty at fit time
            # (the imputer drops them, leaving nothing to scale).
            if self.scaler is not None:
                numeric = self.scaler.transform(numeric)
            pieces.append(numeric)

        if self.categorical_columns:
            # The imputer was fit jointly on all categorical columns, so it
            # must be applied to all of them at once, not one at a time.
            imputed = self.categorical_imputer.transform(
                df[self.categorical_columns].astype(object),
            )
            categorical_df = pd.DataFrame(
                imputed, columns=self.categorical_columns, index=df.index,
            )
            for column in self.categorical_columns:
                pieces.append(self.encodings[column].transform(categorical_df[column]))

        if not pieces:
            raise DataValidationError("Dataset has no columns to build features from.")

        X = np.hstack(pieces).astype(np.float64)
        if self.pca_transformer is not None:
            X = self.pca_transformer.predict(X)
        return X


@dataclass
class PreprocessingResult:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray | None
    y_test: np.ndarray | None
    feature_names: list[str]
    fitted: FittedPreprocessors
    # The raw (pre-transform) test rows, kept so the UI can show a real example
    # row; None when a caller builds a result without them.
    X_test_raw: pd.DataFrame | None = None
    # Set when the split had to be unstratified (too few rows per class).
    split_note: str | None = None


def _split_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = df.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in df.columns if c not in numeric]
    return numeric, categorical


def _fit_categorical_encoding(column: str, train_series: pd.Series) -> _CategoricalEncoding:
    canonical = canonical_labels(train_series)
    shell = _CategoricalEncoding(column=column, strategy="label", canonical=canonical)
    values = shell._canon(train_series)
    categories = values.unique().tolist()

    if len(categories) <= ONE_HOT_MAX_CARDINALITY:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoder.fit(values.to_numpy().reshape(-1, 1))
        return _CategoricalEncoding(
            column=column, strategy="onehot", onehot=encoder, canonical=canonical,
        )

    label_map = {category: i for i, category in enumerate(sorted(categories))}
    return _CategoricalEncoding(
        column=column,
        strategy="label",
        label_map=label_map,
        unseen_code=len(label_map),
        canonical=canonical,
    )


def _resolve_plan(X_df: pd.DataFrame, plan: ColumnPlan | None) -> ColumnPlan:
    return plan if plan is not None else plan_columns(X_df)


def _apply_plan(
    X_df: pd.DataFrame, plan: ColumnPlan,
) -> tuple[pd.DataFrame, dict[str, tuple[str, pd.Timestamp]], list[str]]:
    """Drop ID columns and turn date columns into days since the first date
    (fit-time first date). Returns the table, the date settings to reuse in
    transform(), and the ignored column names."""
    ignored = [c for c in X_df.columns if c in plan.dropped]
    X_df = X_df.drop(columns=ignored)
    dates: dict[str, tuple[str, pd.Timestamp]] = {}
    X_df = X_df.copy()
    for column, fmt in plan.date_columns.items():
        if column not in X_df.columns:
            continue
        parsed = parse_dates(X_df[column], fmt)
        origin = parsed.min()
        if pd.isna(origin):
            origin = pd.Timestamp("1970-01-01")
        dates[column] = (fmt, origin)
        X_df[column] = to_days(X_df[column], fmt, origin)
    return X_df, dates, ignored


def _fit_pipeline(
    X_df: pd.DataFrame, plan: ColumnPlan | None = None,
) -> tuple[FittedPreprocessors, np.ndarray]:
    """Fit impute -> encode -> scale on X_df; return the fitted pipeline
    together with X_df's own transformed float64 array.

    Shared by fit_transform_split (fit on the train split) and
    fit_reduced_pipeline (fit on the full dataset, for PCA). `plan` says
    which columns are IDs (dropped) and dates (turned into days); without
    one it is worked out from X_df itself.
    """
    plan = _resolve_plan(X_df, plan)
    X_df, date_columns, ignored = _apply_plan(X_df, plan)
    numeric_columns, categorical_columns = _split_columns(X_df)

    numeric_imputer = None
    numeric = np.empty((len(X_df), 0))
    if numeric_columns:
        numeric_imputer = SimpleImputer(strategy="median")
        numeric = numeric_imputer.fit_transform(X_df[numeric_columns])

    categorical_imputer = None
    # astype(object): SimpleImputer rejects bool dtype; True/False columns are
    # ordinary categories.
    categorical_df = X_df[categorical_columns].astype(object)
    if categorical_columns:
        categorical_imputer = SimpleImputer(strategy="most_frequent")
        categorical_df[:] = categorical_imputer.fit_transform(categorical_df)

    encodings: dict[str, _CategoricalEncoding] = {
        column: _fit_categorical_encoding(column, categorical_df[column])
        for column in categorical_columns
    }

    scaler = None
    if numeric.shape[1]:
        scaler = StandardScaler()
        numeric = scaler.fit_transform(numeric)

    pieces = [numeric] if numeric_columns else []
    for column in categorical_columns:
        pieces.append(encodings[column].transform(categorical_df[column]))

    X = np.hstack(pieces).astype(np.float64) if pieces else np.empty((len(X_df), 0))
    if not X.shape[1]:
        raise DataValidationError("Dataset has no columns to build features from.")

    # Empty numeric columns are dropped by the imputer, so name only the kept ones.
    feature_names = (
        list(numeric_imputer.get_feature_names_out()) if scaler is not None else []
    )
    for column in categorical_columns:
        feature_names.extend(encodings[column].feature_names())

    fitted = FittedPreprocessors(
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        numeric_imputer=numeric_imputer,
        categorical_imputer=categorical_imputer,
        encodings=encodings,
        scaler=scaler,
        feature_names=feature_names,
        ignored_columns=ignored,
        date_columns=date_columns,
    )
    return fitted, X


def count_model_features(
    df: pd.DataFrame, target_column: str | None, plan: ColumnPlan | None = None,
) -> int:
    """Number of columns the models would receive after encoding, before any
    PCA. Fitted on all rows for counting only; nothing trains on this fit.

    Raises DataValidationError if the feature columns yield nothing to train on.
    """
    X_df = df.drop(columns=[target_column]) if target_column is not None else df
    if X_df.shape[1] == 0:
        return 0
    _, X = _fit_pipeline(X_df, plan)
    return X.shape[1]


def _split_raw(
    X_df: pd.DataFrame,
    y: pd.Series | None,
    data_type: DataType,
    test_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series | None, pd.Series | None, str | None]:
    stratify = y if data_type == "classification" else None
    try:
        if y is not None:
            try:
                return (*train_test_split(
                    X_df, y, test_size=test_size, random_state=random_state, stratify=stratify,
                ), None)
            except ValueError:
                if stratify is None:
                    raise
                # Too few rows per class to keep class shares equal in both
                # halves: split at random instead and say so.
                return (*train_test_split(
                    X_df, y, test_size=test_size, random_state=random_state,
                ), _UNSTRATIFIED_NOTE)
        X_train_df, X_test_df = train_test_split(
            X_df, test_size=test_size, random_state=random_state,
        )
        return X_train_df, X_test_df, None, None, None
    except ValueError as exc:
        raise DataValidationError(
            f"Could not split the data at test_size={test_size}: {exc}",
            details={"test_size": test_size, "data_type": data_type},
        ) from exc


def fit_transform_split(
    df: pd.DataFrame,
    target_column: str | None,
    data_type: DataType,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = RANDOM_STATE,
    plan: ColumnPlan | None = None,
) -> PreprocessingResult:
    """Split -> impute -> encode -> scale -> cast float64.

    target_column is None for clustering (fitted with y=None per the
    contract exceptions); every column is then treated as a feature.
    """
    if target_column is not None:
        X_df = df.drop(columns=[target_column])
        y = df[target_column]
    else:
        X_df = df.copy()
        y = None

    X_train_df, X_test_df, y_train_raw, y_test_raw, split_note = _split_raw(
        X_df, y, data_type, test_size, random_state,
    )

    plan = _resolve_plan(X_df, plan)
    fitted, X_train = _fit_pipeline(X_train_df, plan)
    if target_column is not None:
        fitted.ignored_columns.append(target_column)
    X_test = fitted.transform(X_test_df)

    y_train = y_train_raw.to_numpy() if y_train_raw is not None else None
    y_test = y_test_raw.to_numpy() if y_test_raw is not None else None

    return PreprocessingResult(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=fitted.feature_names,
        fitted=fitted,
        X_test_raw=X_test_df.drop(columns=[c for c in fitted.ignored_columns if c in X_test_df]),
        split_note=split_note,
    )


def fit_reduced_pipeline(
    df: pd.DataFrame, target_column: str | None, plan: ColumnPlan | None = None,
) -> FittedPreprocessors:
    """Fit impute -> encode -> scale -> PCA on the FULL dataset (no split).

    Deliberate exception to "every fit is on the training split only"
    (CLAUDE.md hard rule), confirmed with the integration lead: dimensionality
    reduction happens before a model is even chosen, so no train/test split
    exists yet to fit against. The whole pipeline -- not just PCA -- is fit
    on the full dataset here and reused unchanged (transform-only, via
    split_with_fitted_pipeline) for every later training run on this
    dataset. Fitting impute/encode/scale on a train split instead would risk
    a column-count mismatch against the already-fitted PCA components (e.g.
    a categorical value present in the full dataset but absent from that
    particular split). See DECISIONS.md.

    n_components is chosen automatically for PCA_VARIANCE_THRESHOLD
    (95%) retained variance.
    """
    X_df = df.drop(columns=[target_column]) if target_column is not None else df.copy()
    fitted, X = _fit_pipeline(X_df, plan)
    if target_column is not None:
        fitted.ignored_columns.append(target_column)

    pca = PCAModel(n_components=PCA_VARIANCE_THRESHOLD, random_state=RANDOM_STATE)
    pca.fit(X)
    fitted.pca_transformer = pca
    fitted.feature_names = [f"PC{i + 1}" for i in range(pca.n_components_in_)]
    return fitted


def split_with_fitted_pipeline(
    df: pd.DataFrame,
    target_column: str | None,
    data_type: DataType,
    fitted: FittedPreprocessors,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> PreprocessingResult:
    """Split -> transform with an already-fitted pipeline. Never refits.

    Used for a dataset that had dimensionality reduction applied
    (fit_reduced_pipeline): the impute/encode/scale/PCA pipeline was fit
    once on the full dataset, so every training run on this data_id reuses
    it rather than fitting a new one per train split.
    """
    if target_column is not None:
        X_df = df.drop(columns=[target_column])
        y = df[target_column]
    else:
        X_df = df.copy()
        y = None

    X_train_df, X_test_df, y_train_raw, y_test_raw, split_note = _split_raw(
        X_df, y, data_type, test_size, random_state,
    )

    X_train = fitted.transform(X_train_df)
    X_test = fitted.transform(X_test_df)

    y_train = y_train_raw.to_numpy() if y_train_raw is not None else None
    y_test = y_test_raw.to_numpy() if y_test_raw is not None else None

    return PreprocessingResult(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=fitted.feature_names,
        fitted=fitted,
        X_test_raw=X_test_df.drop(columns=[c for c in fitted.ignored_columns if c in X_test_df]),
        split_note=split_note,
    )


def transform_new(df: pd.DataFrame, fitted: FittedPreprocessors) -> np.ndarray:
    """Stage 6: transform brand-new data with an already-trained model's
    fitted imputer/encoder/scaler(/PCA). Never refits. Rejects a column
    mismatch before the model ever sees the data."""
    return fitted.transform(df)
