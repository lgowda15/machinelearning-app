"""Compatibility filter -- not recommendation (ARCHITECTURE.md SS5,
CLAUDE.md "Hard rules": no AutoML, no recommendations).

One rule set, shared by POST /api/models/compatible and the train route, so a
model is either marked incompatible with a reason a person can act on, before
training, or it trains. Two layers:

1. Task type (model_requirements.tasks vs. the dataset's data_type):
   classifiers need a categorical target, regressors a numeric one, clusterers
   no target. Dimensionality reducers only consume X, so they fit any dataset.
2. Declared requirements (registry.ModelRequirements), checked on what the
   model will really receive -- after one-hot encoding, date conversion and
   PCA: an exact column count, and the smallest class a model can fit.
"""
from dataclasses import dataclass

import numpy as np

from app.schemas.data import DataType

_COMPATIBLE_DATA_TYPES: dict[str, set[DataType]] = {
    "classifier": {"classification"},
    "regressor": {"regression"},
    "clusterer": {"clustering"},
    "dimensionality_reducer": {"classification", "regression", "clustering"},
}

QDA_MESSAGE = (
    "QDA needs more rows in each class than columns. "
    "Try Reduce dimensions (step 2b) or fewer columns."
)

_REASONS: dict[str, str] = {
    "classifier": "Predicts a category, but this data's target is {what}.",
    "regressor": "Predicts a number, but this data's target is {what}.",
    "clusterer": "Groups rows that have no target column; this data has {what}.",
}
_WHAT = {
    "classification": "a category (classification)",
    "regression": "a number (regression)",
}
_WHAT_CLUSTER = {
    "classification": "a target column to predict (classification)",
    "regression": "a target column to predict (regression)",
}


@dataclass
class DataShape:
    """What the models would receive, after preprocessing."""

    data_type: DataType
    n_features: int
    # Rows per class that will be in the training split; None unless classification.
    min_train_class_rows: int | None = None
    # False when some class's columns are exact/near copies of each other, so
    # its covariance can't be inverted (QDA). None = not checked.
    class_covariances_full_rank: bool | None = None
    pca_applied: bool = False


QDA_TOL = 1e-4  # sklearn's default rank tolerance, which QDA uses unchanged


def class_covariances_full_rank(X: np.ndarray, y: np.ndarray, tol: float = QDA_TOL) -> bool:
    """Would every class's covariance matrix be invertible? Mirrors the rank
    test scikit-learn's QDA runs while fitting, so we can say 'no' before
    training instead of failing in the middle of it."""
    for label in np.unique(y):
        rows = X[y == label]
        if rows.shape[0] < 2:
            return False
        centred = rows - rows.mean(axis=0)
        singular = np.linalg.svd(centred, compute_uv=False)
        rank = int(np.sum(singular**2 / (rows.shape[0] - 1) > tol))
        if rank < X.shape[1]:
            return False
    return True


def incompatibility_reason(model_type: str, data_type: DataType) -> str | None:
    """None if compatible; otherwise a one-sentence reason naming the mismatch."""
    compatible_types = _COMPATIBLE_DATA_TYPES.get(model_type)
    if compatible_types is None:
        raise ValueError(f"Unrecognised model_type: {model_type!r}")
    if data_type in compatible_types:
        return None
    if data_type == "clustering":
        return "Needs a target column to learn from; this data has none (clustering)."
    what = (_WHAT_CLUSTER if model_type == "clusterer" else _WHAT)[data_type]
    return _REASONS[model_type].format(what=what)


def requirement_reason(requirements, shape: DataShape) -> str | None:
    """Reason a model's declared requirements (registry.ModelRequirements)
    cannot be met by this data, else None. Task type is checked here too, so
    this is the single question 'can this model train on this data?'."""
    if shape.data_type not in requirements.tasks:
        # Describe the mismatch with the model's own kind of task.
        kind = ("classifier" if "classification" in requirements.tasks
                else "regressor" if "regression" in requirements.tasks else "clusterer")
        return incompatibility_reason(kind, shape.data_type)

    if requirements.exact_features is not None and shape.n_features != requirements.exact_features:
        reason = requirements.features_reason.format(n=shape.n_features)
        if shape.pca_applied:
            reason = reason.rstrip(".") + " (after Reduce dimensions)."
        return reason

    rows = shape.min_train_class_rows
    if shape.data_type == "classification" and rows is not None:
        if requirements.rows_exceed_columns:
            if rows <= shape.n_features:
                return (
                    f"{QDA_MESSAGE} (Smallest class: {rows} training rows; "
                    f"{shape.n_features} columns.)"
                )
            if shape.class_covariances_full_rank is False:
                return (
                    f"{QDA_MESSAGE} (Some columns carry almost the same information, so "
                    "QDA can't measure each class's spread.)"
                )
        if rows < requirements.min_rows_per_class:
            return (
                f"Needs at least {requirements.min_rows_per_class} training rows in every "
                f"class; the smallest class here has {rows}."
            )
    return None
