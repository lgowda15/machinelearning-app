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


@dataclass
class _CategoricalEncoding:
    """One fitted encoding for a single categorical column."""

    column: str
    strategy: str  # "onehot" | "label"
    onehot: OneHotEncoder | None = None
    label_map: dict[str, int] = field(default_factory=dict)  # only for "label"
    unseen_code: int = -1  # code assigned to a category not seen at fit time

    def feature_names(self) -> list[str]:
        if self.strategy == "onehot":
            return [f"{self.column}={category}" for category in self.onehot.categories_[0]]
        return [self.column]

    def transform(self, series: pd.Series) -> np.ndarray:
        values = series.astype(str).to_numpy().reshape(-1, 1)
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

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Apply the already-fitted pipeline to new data (no fitting)."""
        expected = set(self.numeric_columns) | set(self.categorical_columns)
        actual = set(df.columns)
        missing = expected - actual
        extra = actual - expected
        if missing or extra:
            raise DataValidationError(
                "Columns do not match the columns this model was trained on.",
                details={
                    "missing_columns": sorted(missing),
                    "unexpected_columns": sorted(extra),
                },
            )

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


def _split_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = df.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in df.columns if c not in numeric]
    return numeric, categorical


def _fit_categorical_encoding(column: str, train_series: pd.Series) -> _CategoricalEncoding:
    values = train_series.astype(str)
    categories = values.unique().tolist()

    if len(categories) <= ONE_HOT_MAX_CARDINALITY:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoder.fit(values.to_numpy().reshape(-1, 1))
        return _CategoricalEncoding(column=column, strategy="onehot", onehot=encoder)

    label_map = {category: i for i, category in enumerate(sorted(categories))}
    return _CategoricalEncoding(
        column=column,
        strategy="label",
        label_map=label_map,
        unseen_code=len(label_map),
    )


def _fit_pipeline(X_df: pd.DataFrame) -> tuple[FittedPreprocessors, np.ndarray]:
    """Fit impute -> encode -> scale on X_df; return the fitted pipeline
    together with X_df's own transformed float64 array.

    Shared by fit_transform_split (fit on the train split) and
    fit_reduced_pipeline (fit on the full dataset, for PCA).
    """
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
    )
    return fitted, X


def count_model_features(df: pd.DataFrame, target_column: str | None) -> int:
    """Number of columns the models would receive after encoding, before any
    PCA. Fitted on all rows for counting only; nothing trains on this fit.

    Raises DataValidationError if the feature columns yield nothing to train on.
    """
    X_df = df.drop(columns=[target_column]) if target_column is not None else df
    if X_df.shape[1] == 0:
        return 0
    _, X = _fit_pipeline(X_df)
    return X.shape[1]


def _split_raw(
    X_df: pd.DataFrame,
    y: pd.Series | None,
    data_type: DataType,
    test_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series | None, pd.Series | None]:
    stratify = y if data_type == "classification" else None
    try:
        if y is not None:
            return train_test_split(
                X_df, y, test_size=test_size, random_state=random_state, stratify=stratify,
            )
        X_train_df, X_test_df = train_test_split(
            X_df, test_size=test_size, random_state=random_state,
        )
        return X_train_df, X_test_df, None, None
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

    X_train_df, X_test_df, y_train_raw, y_test_raw = _split_raw(
        X_df, y, data_type, test_size, random_state,
    )

    fitted, X_train = _fit_pipeline(X_train_df)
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
        X_test_raw=X_test_df,
    )


def fit_reduced_pipeline(df: pd.DataFrame, target_column: str | None) -> FittedPreprocessors:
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
    fitted, X = _fit_pipeline(X_df)

    pca = PCAModel(n_components=PCA_VARIANCE_THRESHOLD, random_state=RANDOM_STATE)
    pca.fit(X)
    fitted.pca_transformer = pca
    fitted.feature_names = [f"principal_component_{i + 1}" for i in range(pca.n_components_in_)]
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

    X_train_df, X_test_df, y_train_raw, y_test_raw = _split_raw(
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
        X_test_raw=X_test_df,
    )


def transform_new(df: pd.DataFrame, fitted: FittedPreprocessors) -> np.ndarray:
    """Stage 6: transform brand-new data with an already-trained model's
    fitted imputer/encoder/scaler(/PCA). Never refits. Rejects a column
    mismatch before the model ever sees the data."""
    return fitted.transform(df)
