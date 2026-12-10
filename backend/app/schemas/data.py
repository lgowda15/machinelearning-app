"""Pydantic schemas for the data upload / EDA endpoints.

These are the authoritative contract (.claude/rules/backend.md) -- the
frontend's TypeScript types mirror them, not the reverse.
"""
from typing import Annotated, Literal

from pydantic import BaseModel, Field

DataType = Literal["classification", "regression", "clustering"]
ColumnKind = Literal["numeric", "categorical"]


class NumericDistribution(BaseModel):
    kind: Literal["numeric"] = "numeric"
    bin_edges: list[float]
    counts: list[int]


class CategoricalDistribution(BaseModel):
    kind: Literal["categorical"] = "categorical"
    categories: list[str]
    counts: list[int]
    other_count: int = 0  # samples collapsed beyond the top N categories shown


Distribution = Annotated[
    NumericDistribution | CategoricalDistribution, Field(discriminator="kind")
]


class ColumnSummary(BaseModel):
    name: str
    dtype: ColumnKind
    # How the column is used: a feature, the target, an ID (dropped) or a
    # date (turned into days since the first date).
    role: Literal["feature", "target", "id", "date"] = Field(default_factory=lambda: "feature")
    is_target: bool
    missing_count: int
    missing_pct: float
    unique_count: int
    distribution: Distribution

    # Numeric columns only.
    mean: float | None = None
    std: float | None = None
    min: float | None = None
    max: float | None = None
    median: float | None = None

    # Categorical columns only.
    top_value: str | None = None
    top_value_freq: int | None = None

    # Date columns only: the distribution is rows per month (or per year when
    # the dates span more than 3 years), in date order.
    first_date: str | None = None
    last_date: str | None = None
    span_days: int | None = None
    period: Literal["month", "year"] | None = None


class ImbalanceInfo(BaseModel):
    is_imbalanced: bool
    class_counts: dict[str, int]
    message: str | None = None


class DataProfileResponse(BaseModel):
    data_id: str
    source: str
    n_rows: int
    n_columns: int
    data_type: DataType
    target_column: str | None = None
    columns: list[ColumnSummary]
    class_imbalance: ImbalanceInfo | None = None
    # Plain-English notes about what was tidied or set aside at upload.
    notes: list[str] = Field(default_factory=list)

    # Dimensionality reduction state. The server always sets these;
    # default_factory (not a plain default) keeps them optional in the
    # generated TypeScript types.
    # n_original_columns excludes the target (n_columns above includes it).
    n_original_columns: int | None = Field(default_factory=lambda: None)
    # Columns after encoding.
    n_model_features: int = Field(default_factory=lambda: 0)
    pca_offered: bool = Field(default_factory=lambda: False)
    pca_applied: bool = Field(default_factory=lambda: False)
    n_components: int | None = None
    # Cumulative explained variance at the chosen number of components.
    retained_variance: float | None = None


class SampleDatasetInfo(BaseModel):
    id: str
    name: str
    description: str
    data_type: DataType
    n_rows: int
    n_columns: int


class SampleListResponse(BaseModel):
    samples: list[SampleDatasetInfo]


class DimensionalityReduceRequest(BaseModel):
    apply: bool


class DimensionalityReduceResponse(BaseModel):
    reduction_applied: bool
    n_components: int | None = None
    explained_variance_ratio: list[float] | None = None
    cumulative_explained_variance: list[float] | None = None
    n_original_columns: int
    n_model_features: int
