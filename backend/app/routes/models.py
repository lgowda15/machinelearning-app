"""Registry and compatibility endpoints (ARCHITECTURE.md SS6).

GET  /api/models/registry     -- list all registered models and metadata
POST /api/models/compatible   -- given a dataset, compatible/incompatible
                                  models with a reason per incompatible one
"""
import numpy as np
from fastapi import APIRouter

from app.core import storage
from app.core.compatibility import (
    DataShape,
    class_covariances_full_rank,
    requirement_reason,
)
from app.core.preprocessing import (
    count_model_features,
    fit_transform_split,
    split_with_fitted_pipeline,
)
from app.core.registry import REGISTRY, REQUIREMENTS, TASK_MODEL_TYPE, display_name
from app.schemas.errors import ErrorResponse
from app.schemas.models import (
    CompatibilityRequest,
    CompatibilityResponse,
    IncompatibleModelSummary,
    ModelSummary,
    RegistryResponse,
)

router = APIRouter(
    prefix="/api/models",
    tags=["models"],
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)


def _summarise(key: str, data_type: str | None = None) -> tuple[ModelSummary, str]:
    """A fresh instance's metadata and its own model_type -- same pattern
    test_conformance.py uses to parametrise over the registry. A model that
    serves several tasks (ANN) shows the type of the dataset's task."""
    instance = REGISTRY[key]()
    metadata = instance.get_metadata()
    model_type = metadata["model_type"]
    if data_type and len(REQUIREMENTS[key].tasks) > 1:
        model_type = TASK_MODEL_TYPE[data_type]
    summary = ModelSummary(
        key=key,
        model_name=display_name(key, metadata["model_name"]),
        model_type=model_type,
        default_hyperparameters=instance.hyperparams,
    )
    return summary, metadata["model_type"]


@router.get("/registry", response_model=RegistryResponse)
def get_registry() -> RegistryResponse:
    return RegistryResponse(models=[_summarise(key)[0] for key in REGISTRY])


def _data_shape(record) -> DataShape:
    """What the models would receive: columns after encoding / date conversion /
    PCA, and (classification) the smallest class in the training split."""
    if record.pca_applied:
        n_features = record.pca_metadata["n_components"]
    else:
        n_features = count_model_features(record.df, record.target_column, record.plan)
    min_rows = full_rank = None
    if record.data_type == "classification":
        split = (
            split_with_fitted_pipeline(
                record.df, record.target_column, record.data_type, record.pca_fitted,
            )
            if record.pca_applied
            else fit_transform_split(
                record.df, record.target_column, record.data_type, plan=record.plan,
            )
        )
        _, counts = np.unique(split.y_train, return_counts=True)
        min_rows = int(counts.min())
        full_rank = class_covariances_full_rank(split.X_train, split.y_train)
    return DataShape(
        data_type=record.data_type,
        n_features=n_features,
        min_train_class_rows=min_rows,
        class_covariances_full_rank=full_rank,
        pca_applied=record.pca_applied,
    )


@router.post("/compatible", response_model=CompatibilityResponse)
def get_compatible(request: CompatibilityRequest) -> CompatibilityResponse:
    record = storage.get_dataset(request.data_id)
    shape = _data_shape(record)

    compatible: list[ModelSummary] = []
    incompatible: list[IncompatibleModelSummary] = []
    for key in REGISTRY:
        summary, _ = _summarise(key, record.data_type)
        reason = requirement_reason(REQUIREMENTS[key], shape)
        if reason is None:
            compatible.append(summary)
        else:
            incompatible.append(IncompatibleModelSummary(**summary.model_dump(), reason=reason))

    return CompatibilityResponse(
        data_type=record.data_type, compatible=compatible, incompatible=incompatible,
    )
