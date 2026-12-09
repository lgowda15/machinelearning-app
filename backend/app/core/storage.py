"""In-memory dataset store.

Single-process demo app, no database anywhere in ARCHITECTURE.md, so
datasets uploaded or loaded from a sample live in a module-level dict for
the life of the process. Session 3/4 (training, prediction) look datasets
up by the same data_id.

Not persisted across restarts -- that's a deliberate scope limit, not an
oversight.
"""
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal

import pandas as pd

from app.core.columns import ColumnPlan
from app.core.errors import NotFoundError
from app.core.preprocessing import FittedPreprocessors

DataType = Literal["classification", "regression", "clustering"]


@dataclass
class DatasetRecord:
    data_id: str
    df: pd.DataFrame
    data_type: DataType
    target_column: str | None
    source: str  # original filename, or "sample:<id>"
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    # Dimensionality reduction (POST /api/data/{data_id}/reduce-dimensions).
    # pca_fitted is the actual fitted impute/encode/scale/PCA pipeline,
    # reused (transform-only) by every training run and by Stage 6
    # prediction on this dataset -- see app.core.preprocessing.
    pca_applied: bool = False
    pca_metadata: dict | None = None
    pca_fitted: FittedPreprocessors | None = None
    # Which columns are IDs (dropped) and dates (turned into days), decided
    # once at ingest and reused by every training run and Predict.
    plan: ColumnPlan = field(default_factory=ColumnPlan)
    # Plain-English notes about what was tidied at upload; shown on Explore.
    notes: list[str] = field(default_factory=list)


_STORE: dict[str, DatasetRecord] = {}


def save_dataset(
    df: pd.DataFrame,
    data_type: DataType,
    target_column: str | None,
    source: str,
    plan: ColumnPlan | None = None,
    notes: list[str] | None = None,
) -> DatasetRecord:
    data_id = str(uuid.uuid4())
    record = DatasetRecord(
        data_id=data_id,
        df=df,
        data_type=data_type,
        target_column=target_column,
        source=source,
        plan=plan or ColumnPlan(),
        notes=notes or [],
    )
    _STORE[data_id] = record
    return record


def get_dataset(data_id: str) -> DatasetRecord:
    record = _STORE.get(data_id)
    if record is None:
        raise NotFoundError(
            f"No dataset found for data_id '{data_id}'.",
            details={"data_id": data_id},
        )
    return record


def update_dataset(
    data_id: str,
    *,
    pca_applied: bool,
    pca_metadata: dict | None,
    pca_fitted: FittedPreprocessors | None,
) -> DatasetRecord:
    record = get_dataset(data_id)
    record.pca_applied = pca_applied
    record.pca_metadata = pca_metadata
    record.pca_fitted = pca_fitted
    return record


def clear() -> None:
    """Test-only: reset the store between tests."""
    _STORE.clear()
