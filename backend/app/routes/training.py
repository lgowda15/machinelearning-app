"""Training endpoints (ARCHITECTURE.md SS6, DATA_FLOW_GUIDE.md Stages 2-4).

POST /api/training/train                       -- train selected models,
                                                    synchronous, returns metrics
GET  /api/training/{training_id}/results        -- retrieve a past training run
GET  /api/training/{training_id}/test-row       -- one real test-split row (Predict demo)
"""
import json
from dataclasses import replace
from typing import Any

import numpy as np
from fastapi import APIRouter
from sklearn.preprocessing import PolynomialFeatures

from app.core import storage, training_store
from app.core.compatibility import (
    QDA_MESSAGE,
    DataShape,
    class_covariances_full_rank,
    requirement_reason,
)
from app.core.errors import DataValidationError, NotFoundError
from app.core.metrics import compute_metrics, compute_plot_data
from app.core.model_adapter import AdaptedModel
from app.core.preprocessing import (
    PreprocessingResult,
    fit_transform_split,
    split_with_fitted_pipeline,
)
from app.core.registry import REGISTRY, REQUIREMENTS, ModelRequirements, display_name
from app.core.training_store import TrainedModelResult
from app.schemas.errors import ErrorResponse
from app.schemas.training import (
    ModelTrainSpec,
    TestRowResponse,
    TrainedModelResponse,
    TrainRequest,
    TrainResponse,
)
from models.base_model import BaseModel

router = APIRouter(
    prefix="/api/training",
    tags=["training"],
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)

# Contract exception (CLAUDE.md): clusterers and reducers are always fitted
# with y=None, whether or not the dataset actually carries a target.
_UNSUPERVISED_MODEL_TYPES = {"clusterer", "dimensionality_reducer"}



def _instantiate(model_key: str, hyperparameters: dict[str, Any]) -> BaseModel:
    cls = REGISTRY[model_key]
    try:
        return cls(**hyperparameters)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(
            f"Could not construct model '{model_key}' with the given hyperparameters: {exc}",
            details={"model_key": model_key, "hyperparameters": hyperparameters},
        ) from exc


def _check_known_and_compatible(spec: ModelTrainSpec, shape: DataShape) -> ModelRequirements:
    """Raises before any fit() is called if the key is unknown or the model
    cannot work on this data -- the same reasons POST /api/models/compatible
    reports, never a raw exception from inside fit() (BUILD_SESSIONS.md
    Session 3 'Done when'). Class sizes are not checked here: they depend on
    the split and are reported per model, without stopping the others."""
    if spec.model_key not in REGISTRY:
        raise NotFoundError(
            f"No registered model '{spec.model_key}'.",
            details={"model_key": spec.model_key, "available": list(REGISTRY)},
        )
    requirements = REQUIREMENTS[spec.model_key]
    reason = requirement_reason(requirements, replace(shape, min_train_class_rows=None))
    if reason is not None:
        raise DataValidationError(
            f"Model '{spec.model_key}' is incompatible with this dataset: {reason}",
            details={"model_key": spec.model_key, "reason": reason},
        )
    return requirements


def _plain_failure(model_name: str, exc: Exception) -> str:
    """A model's own exception, as one sentence a person can act on."""
    text = " ".join(str(exc).split())
    if "more samples in every class than features" in text or "QDA covariance estimation" in text:
        return QDA_MESSAGE
    return f"{model_name} could not be trained on this data: {text}"


def _model_name(model_key: str) -> str:
    return display_name(model_key, REGISTRY[model_key]().get_metadata()["model_name"])


def _failed(spec: ModelTrainSpec, message: str, note: str | None) -> TrainedModelResult:
    cls = REGISTRY[spec.model_key]
    md = cls().get_metadata()
    return TrainedModelResult(
        model_key=spec.model_key,
        model=None,
        metrics={},
        metadata={
            "model_name": display_name(spec.model_key, md["model_name"]),
            "model_type": md["model_type"],
            "hyperparameters": spec.hyperparameters,
            "training_time_seconds": None,
            "n_features": 0,
            "feature_importance": None,
        },
        visualization_data=None,
        plot_data=None,
        note=note,
        error=message,
    )


def _train_one(
    spec: ModelTrainSpec,
    requirements: ModelRequirements,
    data_type: str,
    split: PreprocessingResult,
    note: str | None,
) -> TrainedModelResult:
    """Never raises for a model that cannot train: the failure comes back as a
    result with `error` set, so the other selected models still train."""
    X_train, X_test = split.X_train, split.X_test
    y_train, y_test = split.y_train, split.y_test
    name = _model_name(spec.model_key)

    shape = DataShape(
        data_type=data_type,
        n_features=X_train.shape[1],
        min_train_class_rows=_smallest_class(y_train) if data_type == "classification" else None,
        class_covariances_full_rank=(
            class_covariances_full_rank(X_train, y_train)
            if data_type == "classification" and requirements.rows_exceed_columns
            else None
        ),
    )
    reason = requirement_reason(requirements, shape)
    if reason is not None:
        return _failed(spec, reason, note)

    inner = _instantiate(spec.model_key, spec.hyperparameters)
    unsupervised = data_type == "clustering" or inner.get_metadata()["model_type"] in _UNSUPERVISED_MODEL_TYPES
    key_names, key_base = _key_names(requirements, split.feature_names, inner.hyperparams)
    model = AdaptedModel(
        inner,
        split.feature_names,
        key_names=key_names,
        key_base=key_base,
        display_name=display_name(spec.model_key, inner.get_metadata()["model_name"]),
        encode_labels=requirements.integer_labels and data_type == "classification",
        scale_target=requirements.scale_target and data_type == "regression",
    )
    fit_y = None if unsupervised else y_train
    if data_type == "regression" and fit_y is not None:
        fit_y = fit_y.astype(np.float64)
        y_test = y_test.astype(np.float64)

    try:
        model.fit(X_train, fit_y)
        predictions = model.predict(X_test)
        model.predict_proba(X_test)
        metadata = model.get_metadata()
        model_type = metadata["model_type"]
        visualization_data = model.get_visualization_data()
        y_true = y_test if model_type in ("classifier", "regressor") else None
        metrics = compute_metrics(model_type, X_test, y_true, predictions)
        plot_data = compute_plot_data(model_type, X_test, y_true, predictions)
    except Exception as exc:  # noqa: BLE001 -- any model failure becomes that model's own message
        # A model's own exception is caught at the route boundary and
        # returned as a clean message -- it never surfaces as a 500
        # (.claude/rules/backend.md "Errors").
        return _failed(spec, _plain_failure(name, exc), note)

    return TrainedModelResult(
        model_key=spec.model_key,
        model=model,
        metrics=metrics,
        metadata=metadata,
        visualization_data=visualization_data,
        plot_data=plot_data,
        note=note,
        feature_names=list(split.feature_names),
    )


def _key_names(
    requirements: ModelRequirements, feature_names: list[str], hyperparams: dict[str, Any],
) -> tuple[list[str], int]:
    """What a model's own 'feature_N' keys refer to, and where they start."""
    if not requirements.polynomial_terms:
        return feature_names, 0
    if len(feature_names) < 2:
        return feature_names, 1
    poly = PolynomialFeatures(degree=int(hyperparams.get("poly_degree", 2)), include_bias=False)
    poly.fit(np.zeros((1, len(feature_names))))
    return list(poly.get_feature_names_out(feature_names)), 1


def _smallest_class(y: np.ndarray | None) -> int | None:
    if y is None or len(y) == 0:
        return None
    _, counts = np.unique(y, return_counts=True)
    return int(counts.min())


def _to_response(result: TrainedModelResult) -> TrainedModelResponse:
    md = result.metadata
    return TrainedModelResponse(
        model_key=result.model_key,
        model_name=md["model_name"],
        model_type=md["model_type"],
        metrics=result.metrics,
        hyperparameters=md["hyperparameters"],
        training_time_seconds=md["training_time_seconds"],
        n_features=md["n_features"],
        feature_importance=md["feature_importance"],
        visualization_data=result.visualization_data,
        plot_data=result.plot_data,
        note=result.note,
        feature_names=result.feature_names,
        error=result.error,
    )


@router.post("/train", response_model=TrainResponse)
def train(request: TrainRequest) -> TrainResponse:
    record = storage.get_dataset(request.data_id)

    if record.pca_applied:
        split = split_with_fitted_pipeline(
            record.df,
            target_column=record.target_column,
            data_type=record.data_type,
            fitted=record.pca_fitted,
            test_size=request.test_size,
        )
        note = f"Trained on {split.X_train.shape[1]} principal components"
    else:
        split = fit_transform_split(
            record.df,
            target_column=record.target_column,
            data_type=record.data_type,
            test_size=request.test_size,
            plan=record.plan,
        )
        note = None
    if split.split_note:
        note = f"{note}. {split.split_note}" if note else split.split_note

    # Validate every requested model before fitting any of them.
    shape = DataShape(
        data_type=record.data_type,
        n_features=split.X_train.shape[1],
        pca_applied=record.pca_applied,
    )
    all_requirements = {
        spec.model_key: _check_known_and_compatible(spec, shape) for spec in request.models
    }
    for spec in request.models:
        _instantiate(spec.model_key, spec.hyperparameters)  # bad hyperparameters -> 400, up front

    results = [
        _train_one(spec, all_requirements[spec.model_key], record.data_type, split, note)
        for spec in request.models
    ]

    training_record = training_store.save_training(
        data_id=request.data_id,
        data_type=record.data_type,
        target_column=record.target_column,
        test_size=request.test_size,
        fitted=split.fitted,
        results=results,
        test_rows=split.X_test_raw,
        test_targets=split.y_test.tolist() if split.y_test is not None else None,
        class_labels=(
            [str(label) for label in sorted(set(split.y_train.tolist()))]
            if record.data_type == "classification" and split.y_train is not None
            else None
        ),
    )

    return TrainResponse(
        training_id=training_record.training_id,
        data_id=training_record.data_id,
        test_size=training_record.test_size,
        results=[_to_response(r) for r in results],
    )


@router.get("/{training_id}/results", response_model=TrainResponse)
def get_results(training_id: str) -> TrainResponse:
    record = training_store.get_training(training_id)
    return TrainResponse(
        training_id=record.training_id,
        data_id=record.data_id,
        test_size=record.test_size,
        results=[_to_response(r) for r in record.results],
    )


@router.get("/{training_id}/test-row", response_model=TestRowResponse)
def get_test_row(training_id: str, index: int = 0) -> TestRowResponse:
    """One real, untransformed row from this run's test split, keyed by the
    original feature columns, so a user can try Predict without typing every
    value. `index` wraps around the test split."""
    record = training_store.get_training(training_id)
    rows = record.test_rows
    if rows is None or len(rows) == 0:
        raise NotFoundError(
            f"Training run '{training_id}' has no test rows to show.",
            details={"training_id": training_id},
        )
    position = index % len(rows)
    values = json.loads(rows.iloc[position].to_json())
    actual = record.test_targets[position] if record.test_targets is not None else None
    return TestRowResponse(index=position, n_test_rows=len(rows), values=values, actual=actual)
