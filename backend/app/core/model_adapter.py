"""Wraps a registered model so it can be trained on any dataset.

The integration layer, not the model groups, is responsible for what the data
looks like: models that need integer class labels get them (and predictions
are turned back into the original labels), and regression targets in the
thousands are standardised for training and converted back afterwards, so
metrics and Predict stay in the target's original units.

Everything else is passed straight through. The wrapper is itself a
BaseModel, so the routes treat it exactly like an unwrapped model.
"""
import re
from typing import Any

import numpy as np

from models.base_model import BaseModel

_FEATURE_REF = re.compile(r"\bfeature_(\d+)\b")


def rename_features(value: Any, names: list[str], base: int = 0) -> Any:
    """Replace every 'feature_N' in strings (nested in dicts/lists) with the
    real column name; an N outside the names is left alone. `base` is the
    number the model's first feature is called (0, or 1 for 1-based models)."""
    def sub(match: re.Match) -> str:
        i = int(match.group(1)) - base
        return names[i] if 0 <= i < len(names) else match.group(0)

    if isinstance(value, str):
        return _FEATURE_REF.sub(sub, value)
    if isinstance(value, list):
        return [rename_features(v, names, base) for v in value]
    if isinstance(value, dict):
        return {rename_features(k, names, base): rename_features(v, names, base) for k, v in value.items()}
    return value


class AdaptedModel(BaseModel):
    def __init__(
        self,
        inner: BaseModel,
        feature_names: list[str],
        *,
        encode_labels: bool = False,
        scale_target: bool = False,
        key_names: list[str] | None = None,
        key_base: int = 0,
        display_name: str | None = None,
    ):
        super().__init__(**inner.hyperparams)
        self.inner = inner
        self.feature_names = feature_names
        # What the model's own "feature_N" keys stand for (usually the columns).
        self.key_names = key_names if key_names is not None else feature_names
        self.key_base = key_base
        self.display_name = display_name
        self.encode_labels = encode_labels
        self.scale_target = scale_target
        self._label_classes: np.ndarray | None = None
        self._y_mean = 0.0
        self._y_std = 1.0
        self.classes_ = None

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "AdaptedModel":
        fit_y = y
        if y is not None and self.encode_labels:
            self._label_classes = np.unique(y)
            fit_y = np.searchsorted(self._label_classes, y).astype(np.int64)
        elif y is not None and self.scale_target:
            y = np.asarray(y, dtype=np.float64)
            self._y_mean = float(y.mean())
            self._y_std = float(y.std()) or 1.0
            fit_y = (y - self._y_mean) / self._y_std
        self.inner.fit(X, fit_y)
        self.is_fitted = True
        self.n_features = X.shape[1]
        if self._label_classes is not None:
            self.classes_ = self._label_classes
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = self.inner.predict(X)
        if self._label_classes is not None:
            return self._label_classes[np.asarray(out).astype(int)]
        if self.scale_target:
            return np.asarray(out, dtype=np.float64) * self._y_std + self._y_mean
        return out

    def predict_proba(self, X: np.ndarray) -> np.ndarray | None:
        return self.inner.predict_proba(X)

    def get_metadata(self) -> dict:
        md = dict(self.inner.get_metadata())
        if self.display_name:
            md["model_name"] = self.display_name
        importance = md.get("feature_importance")
        if importance:
            md["feature_importance"] = rename_features(importance, self.key_names, self.key_base)
        return md

    def get_visualization_data(self) -> dict | None:
        data = self.inner.get_visualization_data()
        if data is not None:
            data = rename_features(data, self.key_names, self.key_base)
        return data
