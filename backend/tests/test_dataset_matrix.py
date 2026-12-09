"""Dataset x model matrix (the rule this suite enforces).

For every dataset x model pair, exactly one of these must happen:
  (a) the model is marked incompatible, with a plain-English reason shown
      before training, and the train route refuses it; or
  (b) it trains, shows results and predicts a new row.
A 400 at training time for a model marked compatible is a bug.

No network: every dataset is generated in code or comes from scikit-learn
built-ins. Set MATRIX_REPORT=<path> to also write the dataset x model table
(markdown) -- used for the PR description.

Slow models (deep nets, oblique trees) carry the `slow` marker and train with
a few epochs here; run `pytest -m "not slow"` for a fast pass.
"""
import io
import json
import os
from pathlib import Path

import pytest

from app.core.registry import REGISTRY
from tests import datasets

SLOW_MODELS = {"cnn", "ann", "rnn", "lstm", "gru", "oblique_tree"}
FAST_PARAMS = {
    "cnn": {"epochs": 2},
    "ann": {"epochs": 25},
    "rnn": {"max_epochs": 25},
    "lstm": {"max_epochs": 25},
    "gru": {"max_epochs": 25},
}
_OUTCOMES: dict[tuple[str, str], str] = {}
_STATE: dict[str, dict] = {}


def _ingest(client, ds: datasets.Dataset) -> dict:
    if ds.name in _STATE:
        return _STATE[ds.name]
    files = {"file": (f"{ds.name}.csv", io.BytesIO(ds.csv()), "text/csv")}
    form = {"has_target": "true" if ds.target else "false"}
    if ds.target:
        form["target_column"] = ds.target
    up = client.post("/api/data/upload", files=files, data=form)
    assert up.status_code == 200, up.text
    data_id = up.json()["data_id"]
    if ds.pca:
        red = client.post(f"/api/data/{data_id}/reduce-dimensions", json={"apply": True})
        assert red.status_code == 200, red.text
    comp = client.post("/api/models/compatible", json={"data_id": data_id})
    assert comp.status_code == 200, comp.text
    body = comp.json()
    _STATE[ds.name] = {
        "data_id": data_id,
        "compatible": {m["key"] for m in body["compatible"]},
        "incompatible": {m["key"]: m["reason"] for m in body["incompatible"]},
        "profile": up.json(),
        "ds": ds,
    }
    return _STATE[ds.name]


def _params():
    out = []
    for builder in datasets.ALL:
        name = builder().name
        for key in REGISTRY:
            marks = [pytest.mark.slow] if key in SLOW_MODELS else []
            out.append(pytest.param(builder, key, id=f"{name}|{key}", marks=marks))
    return out


@pytest.mark.parametrize(("builder", "model_key"), _params())
def test_pair(client, builder, model_key):
    ds = builder()
    state = _ingest(client, ds)
    name = ds.name

    # Every registered model is in exactly one of the two lists.
    in_compat, in_incompat = model_key in state["compatible"], model_key in state["incompatible"]
    assert in_compat != in_incompat, f"{model_key} must be listed exactly once"

    body = {"data_id": state["data_id"],
            "models": [{"model_key": model_key, "hyperparameters": FAST_PARAMS.get(model_key, {})}]}

    if in_incompat:  # (a) refused up front with a reason a person can act on
        reason = state["incompatible"][model_key]
        assert len(reason) > 15 and reason[0].isupper(), reason
        assert "Traceback" not in reason and "Error(" not in reason
        refused = client.post("/api/training/train", json=body)
        if refused.status_code == 200:
            # Depends on the training split, so it comes back as this model's own
            # failure (the other models in a batch would still train) -- the same
            # words the compatibility list showed.
            assert refused.json()["results"][0]["error"] == reason
        else:
            assert refused.status_code == 400
        _OUTCOMES[(name, model_key)] = f"incompatible: {reason}"
        return

    # (b) trains, shows results, predicts a new row.
    resp = client.post("/api/training/train", json=body)
    assert resp.status_code == 200, f"400 at training time is a bug: {resp.text}"
    run = resp.json()
    result = run["results"][0]
    assert result.get("error") is None, result.get("error")
    assert result["metrics"], "no results to show"
    assert result["feature_importance"] is None or not any(
        k.startswith("feature_") for k in result["feature_importance"]), result["feature_importance"]

    row = client.get(f"/api/training/{run['training_id']}/test-row").json()
    csv = ",".join(row["values"]) + "\n" + ",".join(
        "" if v is None else str(v) for v in row["values"].values()) + "\n"
    pred = client.post(
        "/api/prediction/predict",
        data={"training_id": run["training_id"], "model_key": model_key},
        files={"file": ("row.csv", io.BytesIO(csv.encode()), "text/csv")},
    )
    assert pred.status_code == 200, pred.text
    value = pred.json()["predictions"][0]
    if result["model_type"] == "classifier":
        labels = {str(v) for v in ds.df[ds.target].unique()}
        assert str(value) in labels, f"predicted {value!r}, expected one of {labels}"
        assert set(result["metrics"]["labels"]) <= labels
    elif result["model_type"] == "regressor":
        assert isinstance(value, (int, float))
        # Predictions stay in the target's original units.
        lo, hi = ds.df[ds.target].min(), ds.df[ds.target].max()
        assert lo - 2 * (hi - lo) <= value <= hi + 2 * (hi - lo), (value, lo, hi)

    ref = {"training_id": run["training_id"], "model_key": model_key}
    first = state.setdefault("first_trained", ref)  # compare with the dataset's first trained model
    cmp = client.post("/api/results/comparison", json={"models": [first, ref]})
    assert cmp.status_code == 200, cmp.text
    _OUTCOMES[(name, model_key)] = "trained"


def teardown_module(module):
    path = os.environ.get("MATRIX_REPORT")
    if not path or not _OUTCOMES:
        return
    Path(path).write_text(json.dumps({f"{d}|{m}": o for (d, m), o in _OUTCOMES.items()}, indent=1))
