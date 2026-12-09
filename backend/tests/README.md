# Integration-team tests

API and integration tests owned by the integration team. Model groups do
not edit anything in this directory; your tests live in your own folder.

## The dataset × model matrix (`test_dataset_matrix.py`)

**The rule.** For every dataset × model pair, exactly one of these happens:

1. the model is marked **incompatible**, with a plain-English reason shown
   *before* training (`POST /api/models/compatible`), and the train route
   refuses it; or
2. it **trains**, shows results and predicts a new row.

A 400 at training time for a model marked compatible is a bug. If a model
fails while training (say, a class is too small for the chosen test split),
that model comes back with its own `error` message and the other models in the
request still train; Results shows its tab with the message.

**What it covers** (all generated in code or taken from scikit-learn; no
network): iris, diabetes (regression), blobs (clustering), breast_cancer with
and without PCA, three time-series layouts (`t, sales` / `date, sales` /
`date, promo, temp, sales`), a 3×2 sequence regression (6 columns), a 5×2
sequence classification (10 columns), 28×28 digits flattened to 784 columns,
and a messy business CSV (text yes/no target, an ID column, a date column,
missing values, mixed-case categories). Builders live in `tests/datasets.py`.

For each pair the test uploads, ingests (and applies PCA where listed), reads
the compatibility list, then either checks the refusal or trains the model,
checks Results (no `feature_N` names left), predicts one real test row
(classifiers must answer with an original label like `setosa`; regressors in
the target's original units) and compares against the dataset's first trained
model.

**Speed.** Deep nets and oblique trees carry `@pytest.mark.slow` and train a
few epochs here (`FAST_PARAMS`). The whole matrix runs in about 80 seconds
locally; CI gives it 5 minutes and its own step. For a quick pass:
`pytest -m "not slow"`.

**Report.** `MATRIX_REPORT=matrix.json pytest tests/test_dataset_matrix.py`
then `python -m tests.matrix_table matrix.json` prints the dataset × model
table (trained / incompatible, with each reason). CI appends it to the job
summary.

**Adding a model.** Declare what it needs in `MODEL_MANIFEST`
(`app/core/registry.py`, `ModelRequirements`): task types, exact column
count, integer labels, minimum rows per class, target scaling. The matrix
picks the model up automatically; nothing in `backend/models/group_*/`
changes.

## Other integration tests

- `test_csv_quirks.py`: BOM, `;` delimiter, `1,234`, `NA` / `-` / blank,
  duplicate and padded headers, empty and constant columns, single-class
  target, a class with one row. Each works with a note on Explore or is
  refused at upload with a plain message.
- `test_any_dataset.py`: text labels (ANN, CNN), QDA, batch isolation, date
  and ID columns, large regression targets, real feature names.
