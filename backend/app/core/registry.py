"""Model registry -- explicit manifest, never directory scanning.

Registers the conformance references (classifier, clusterer, regressor) plus
the group submissions that have been explicitly instructed for registration
(see CLAUDE.md "Current state" and GROUP_REMEDIATION.md). Group submissions
under backend/models/group_*/ are never imported here until so instructed.

group_03_rnn was the first group submission registered. It ships three
regressor architectures -- RNNModel, LSTMModel, GRUModel -- rather than the
single model.py entry point other groups use; all three are registered here
as separate manifest entries.

group_01_decision_trees ships four classifier algorithms (CART, CHAID, ID3,
oblique) in one folder, each registered under its own plain algorithm-name
key -- same convention as group_03's rnn/lstm/gru entries.

group_15_pca supplied a real PCA implementation and originally took over the
"pca" key from RefPCAModel (the dimensionality_reducer conformance
reference) the same way group_05/KMeansModel does below. At the user's
explicit instruction, PCA was later converted from a trainable model to a
backend preprocessing step (app/core/preprocessing.py's
fit_reduced_pipeline, exposed via POST /api/data/{data_id}/reduce-dimensions)
and its manifest entry was removed -- see DECISIONS.md. dimensionality_reducer
has no live registered model as a result; the metrics/plot_data switch branch
for that model_type (app/core/metrics.py) and the conformance suite still
exercise it via RefPCAModel directly, same precedent as
RefKMeansModel/RefLinearRegressionModel below. group_15_pca's own folder and
PCAModel class are untouched and still pass validate_submission.py -- only
the registry entry was removed.

group_11_lda_qda ships two classifier algorithms (LDA, QDA) in one folder,
each registered under its own plain algorithm-name key -- same convention
as group_01 and group_03. Its folder also exposes analyze_suitability and
compare_lda_qda helpers; those aren't part of the BaseModel contract and
are not registered here.

group_06_regression ships one RegressionModel that adapts its strategy to
input shape (a stationarity-driven differencing heuristic for a single
feature, polynomial expansion for two or more), materially different
behaviour from RefLinearRegressionModel's plain OLS fit -- registered
under its own "regression" key rather than taking over an existing one,
the same way rnn/lstm/gru are distinct regressor techniques from each
other. RefLinearRegressionModel's old "linear_regression" key was later
removed from the live manifest -- see the note below.

group_05_knn_kmeans_gmm ships three algorithms in one folder: KNNModel
(new "knn" key, classifier), KMeansModel, and GMMModel (new "gmm" key,
clusterer). KMeansModel is a real K-Means implementation of the same
algorithm RefKMeansModel stands in for, under the same clusterer
model_type -- same situation as group_15/PCA, so it takes over the
"kmeans" key from RefKMeansModel rather than getting a separate one.
RefKMeansModel's file is untouched in backend/tests/reference_models/
and can still be imported directly by anything that wants the reference
specifically -- it's just no longer in the live manifest.

group_02_random_forest_xgboost ships two classifier algorithms in one
folder -- RandomForestModel and XGBoostModel -- each registered under
its own plain algorithm-name key ("random_forest", "xgboost"), same
convention as group_01/group_03/group_11. Neither takes over a
conformance-reference key; there is no reference random forest or
XGBoost stand-in among the four reference models.

group_09_dbscan_hierarchical ships two clusterer algorithms in one
folder -- DBSCANModel ("dbscan") and HierarchicalClusteringModel
("hierarchical_clustering") -- same plain-algorithm-name convention as
group_01/group_02/group_03/group_11. Neither takes over a
conformance-reference key; RefKMeansModel's old "kmeans" slot already
went to group_05, and there is no reference DBSCAN or hierarchical
stand-in among the four reference models. Neither has a native
predict() on unseen data -- see DECISIONS.md Session E for the accepted
resolution (exact-match fast path, then a deterministic nearest-
neighbor-style fallback).

group_07_cnn ships one CNNModel (new "cnn" key, classifier) -- a small
two-conv-layer network for flattened 28x28-grayscale-image input
(EXPECTED_N_FEATURES = 784, per CODING_STANDARDS.md SS4's note on
sequence/image groups). No existing reference to take over; no reference
CNN stand-in exists among the four reference models.

RefLinearRegressionModel's "linear_regression" key was removed from the
live manifest at the user's explicit instruction, once group_06's
"regression" key gave the regressor model_type real, actively-registered
coverage of its own -- see DECISIONS.md for the full record. Its file is
untouched in backend/tests/reference_models/ and can still be imported
directly by anything that wants the reference specifically (e.g. the
conformance suite's four-reference baseline check); it's just no longer
in MODEL_MANIFEST, same as RefPCAModel and RefKMeansModel above.

group_04_ann ships one ANNModel (new "ann" key) -- a configurable
feed-forward MLP in PyTorch. Unlike every other registered model, its
model_type is decided dynamically from y's dtype at fit() time rather
than being a static property of the class (integer/boolean y ->
classifier, float y -> regressor); get_metadata() falls back to
"classifier" before fit() so the conformance suite's fixture-generation
step has a valid value to key off of. See GROUP_04_ANN_LOG.md for the
full submission history, including two closed PRs that were not part of
the real submission.

group_08_hmm_naive_bayes ships two classifier algorithms in one folder
-- HMMModel ("hmm") and NaiveBayesModel ("naive_bayes") -- same
plain-algorithm-name convention as group_01/02/03/09/11. The group's
code merged in PR #57 but was never added here, so it never appeared in
the registry or the UI until now. HMMModel declares
EXPECTED_N_FEATURES = 10 (a fixed 5-timestep, 2-feature-per-step
sequence schema, same precedent as group_07_cnn's fixed 784) -- the
conformance suite's fixture generator already honours any model's own
EXPECTED_N_FEATURES, so no suite change was needed. Compatibility is
still decided by model_type vs. data_type only (app/core/compatibility.py),
same as every other model with a fixed input shape: HMMModel shows as
compatible with any classification dataset and raises a clear
ValueError at fit()-time if that dataset doesn't have exactly 10
feature columns.
"""
import logging
from dataclasses import dataclass

from models.base_model import BaseModel
from models.example_logistic_regression.model import LogisticRegressionModel
from models.group_01_decision_trees.cart import CARTModel
from models.group_01_decision_trees.chaid import CHAIDModel
from models.group_01_decision_trees.id3 import ID3Model
from models.group_01_decision_trees.oblique_tree import ObliqueDecisionTreeModel
from models.group_02_random_forest_xgboost.random_forest import RandomForestModel
from models.group_02_random_forest_xgboost.xgboost_model import XGBoostModel
from models.group_03_rnn.gru import GRUModel
from models.group_03_rnn.lstm import LSTMModel
from models.group_03_rnn.rnn import RNNModel
from models.group_04_ann.model import ANNModel
from models.group_05_knn_kmeans_gmm.gmm import GMMModel
from models.group_05_knn_kmeans_gmm.kmeans import KMeansModel
from models.group_05_knn_kmeans_gmm.knn import KNNModel
from models.group_06_regression.model import RegressionModel
from models.group_07_cnn.model import CNNModel
from models.group_08_hmm_naive_bayes.hmm import HMMModel
from models.group_08_hmm_naive_bayes.naive_bayes import NaiveBayesModel
from models.group_09_dbscan_hierarchical.dbscan import DBSCANModel
from models.group_09_dbscan_hierarchical.hierarchical import (
    HierarchicalClusteringModel,
)
from models.group_11_lda_qda.lda import LDAModel
from models.group_11_lda_qda.qda import QDAModel
from models.group_13_svm.model import SVMModel

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelRequirements:
    """What a model needs from the data, checked after preprocessing (one-hot
    encoding, date conversion, PCA) so the counts are what the model will
    really receive. The compatibility endpoint and the train route read these;
    models themselves are never edited to say it.
    """

    # Data types (Stage 1) this model can work on.
    tasks: frozenset[str]
    # Exact number of columns the model accepts, with the sentence shown to
    # the person when the data has a different number ({n} = the data's count).
    exact_features: int | None = None
    features_reason: str | None = None
    # Labels must be integers (0..k-1): encoded before fit(), decoded after
    # predict(), so Results and Predict still show "setosa", not 0.
    integer_labels: bool = False
    # Smallest training class (rows) the model can fit.
    min_rows_per_class: int = 0
    # Each class needs more rows than there are columns (QDA).
    rows_exceed_columns: bool = False
    # Regression only: train on a standardised target, then convert
    # predictions back to the original units.
    scale_target: bool = False
    # The model reports importance per polynomial term ("feature_1" is the
    # first term, counting from 1), not per column: names come from the
    # expansion of the real column names ("age", "age^2", "age bmi").
    polynomial_terms: bool = False


@dataclass(frozen=True)
class ManifestEntry:
    cls: type
    requirements: ModelRequirements


_CLASSIFY = frozenset({"classification"})
_REGRESS = frozenset({"regression"})
_CLUSTER = frozenset({"clustering"})


def _classifier(cls: type, **kw) -> ManifestEntry:
    return ManifestEntry(cls, ModelRequirements(tasks=_CLASSIFY, **kw))


def _regressor(cls: type, **kw) -> ManifestEntry:
    return ManifestEntry(cls, ModelRequirements(tasks=_REGRESS, **kw))


def _clusterer(cls: type, **kw) -> ManifestEntry:
    return ManifestEntry(cls, ModelRequirements(tasks=_CLUSTER, **kw))


_SEQ_3x2 = "Needs exactly 6 columns (3 time steps \u00d7 2 values); this data has {n}."
_SEQ_5x2 = "Needs exactly 10 columns (5 time steps \u00d7 2 values); this data has {n}."
_IMAGE_28 = "Needs 28\u00d728 images as 784 pixel columns; this data has {n} columns."

# One import, one manifest entry, per model. Each entry also declares what the
# model needs from the data (ModelRequirements above).
MODEL_MANIFEST: dict[str, ManifestEntry] = {
    "logistic_regression": _classifier(LogisticRegressionModel),
    "kmeans": _clusterer(KMeansModel),
    "rnn": _regressor(RNNModel, exact_features=6, features_reason=_SEQ_3x2, scale_target=True),
    "lstm": _regressor(LSTMModel, exact_features=6, features_reason=_SEQ_3x2, scale_target=True),
    "gru": _regressor(GRUModel, exact_features=6, features_reason=_SEQ_3x2, scale_target=True),
    "cart": _classifier(CARTModel),
    "chaid": _classifier(CHAIDModel),
    "id3": _classifier(ID3Model),
    "oblique_tree": _classifier(ObliqueDecisionTreeModel),
    "svm": _classifier(SVMModel),
    "lda": _classifier(LDAModel, min_rows_per_class=2),
    "qda": _classifier(QDAModel, min_rows_per_class=2, rows_exceed_columns=True),
    "regression": _regressor(RegressionModel, polynomial_terms=True),
    "knn": _classifier(KNNModel),
    "gmm": _clusterer(GMMModel),
    "random_forest": _classifier(RandomForestModel),
    "xgboost": _classifier(XGBoostModel),
    "dbscan": _clusterer(DBSCANModel),
    "hierarchical_clustering": _clusterer(HierarchicalClusteringModel),
    "cnn": _classifier(
        CNNModel, exact_features=784, features_reason=_IMAGE_28, integer_labels=True,
    ),
    # ANN decides classifier vs regressor from y at fit() time, so it is the
    # one model registered for both task types.
    "ann": ManifestEntry(ANNModel, ModelRequirements(
        tasks=_CLASSIFY | _REGRESS, integer_labels=True, scale_target=True,
    )),
    "hmm": _classifier(
        HMMModel, exact_features=10, features_reason=_SEQ_5x2, min_rows_per_class=3,
    ),
    "naive_bayes": _classifier(NaiveBayesModel),
}


def build_registry(
    manifest: dict[str, ManifestEntry] = MODEL_MANIFEST,
) -> dict[str, type[BaseModel]]:
    """Validate the manifest and return the entries that pass.

    Confirms each entry subclasses BaseModel. A bad entry is logged and
    omitted, never raised -- one broken submission must not take the
    whole registry down.
    """
    registry: dict[str, type[BaseModel]] = {}
    for name, entry in manifest.items():
        cls = entry.cls if isinstance(entry, ManifestEntry) else entry
        if not (isinstance(cls, type) and issubclass(cls, BaseModel)):
            logger.error(
                "Registry entry '%s' (%r) does not subclass BaseModel; "
                "omitting.", name, cls,
            )
            continue
        registry[name] = cls
    return registry


REGISTRY: dict[str, type[BaseModel]] = build_registry()
# get_metadata() names that are class names rather than something to show a person.
DISPLAY_NAMES = {"regression": "Regression", "rnn": "RNN", "lstm": "LSTM", "gru": "GRU", "qda": "QDA"}


def display_name(key: str, metadata_name: str) -> str:
    return DISPLAY_NAMES.get(key, metadata_name)


# What a model that serves more than one task is called for each task.
TASK_MODEL_TYPE = {"classification": "classifier", "regression": "regressor", "clustering": "clusterer"}
REQUIREMENTS: dict[str, ModelRequirements] = {
    name: MODEL_MANIFEST[name].requirements for name in REGISTRY
}
