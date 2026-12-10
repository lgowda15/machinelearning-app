# Integration-team tests

API and integration tests owned by the integration team. Model groups do
not edit anything in this directory; your tests live in your own folder.

## Dataset x model matrix (`test_dataset_matrix.py`)

The rule: for every dataset x model pair, either the model is marked
**incompatible with a plain-English reason before training**, or it **trains,
shows results and predicts a new row**. A 400 at training time for a model
marked compatible is a bug. A model that fails mid-training (say, a class too
small for the chosen split) returns its own `error`; the others still train.

Datasets are generated in `tests/datasets.py` (no network). Slow models carry
`@pytest.mark.slow` and train a few epochs; the matrix takes about 75 s and CI
gives it 5 minutes. To add a model, declare its `ModelRequirements` in
`MODEL_MANIFEST` (`app/core/registry.py`); the matrix picks it up.

`test_csv_quirks.py` and `test_any_dataset.py` cover CSV oddities and the
label / QDA / date / ID / target-scale / feature-name behaviour.
