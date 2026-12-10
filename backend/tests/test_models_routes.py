"""API integration tests for the registry and compatibility endpoints
(ARCHITECTURE.md SS6, BUILD_SESSIONS.md Session 3).

Done-when criterion (compatibility half): a clusterer requested on
labelled data comes back as incompatible with a reason, not an error.
"""
import pytest

from app.core import storage

EXPECTED_TYPES = {
    "logistic_regression": "classifier",
    "kmeans": "clusterer",
    "rnn": "regressor",
    "lstm": "regressor",
    "gru": "regressor",
    "cart": "classifier",
    "chaid": "classifier",
    "id3": "classifier",
    "oblique_tree": "classifier",
    "svm": "classifier",
    "lda": "classifier",
    "qda": "classifier",
    "regression": "regressor",
    "knn": "classifier",
    "gmm": "clusterer",
    "random_forest": "classifier",
    "xgboost": "classifier",
    "dbscan": "clusterer",
    "hierarchical_clustering": "clusterer",
    "cnn": "classifier",
    "ann": "classifier",
    "hmm": "classifier",
    "naive_bayes": "classifier",
}


@pytest.fixture(autouse=True)
def _clean_storage():
    storage.clear()
    yield
    storage.clear()


def _load_sample(client, sample_id: str) -> str:
    response = client.post(f"/api/data/samples/{sample_id}")
    assert response.status_code == 200
    return response.json()["data_id"]


class TestRegistry:
    def test_lists_all_registered_models(self, client):
        response = client.get("/api/models/registry")
        assert response.status_code == 200
        models = {m["key"]: m["model_type"] for m in response.json()["models"]}
        assert models == EXPECTED_TYPES


class TestCompatibility:
    def test_classification_data_only_classifier_compatible(self, client):
        data_id = _load_sample(client, "iris")
        response = client.post("/api/models/compatible", json={"data_id": data_id})
        assert response.status_code == 200
        body = response.json()
        compatible_keys = {m["key"] for m in body["compatible"]}
        incompatible = {m["key"]: m["reason"] for m in body["incompatible"]}

        assert compatible_keys == {
            "logistic_regression", "cart", "chaid", "id3", "oblique_tree", "svm",
            "lda", "qda", "knn", "random_forest", "xgboost", "ann", "naive_bayes",
        }
        assert set(incompatible) == {
            "kmeans", "rnn", "lstm", "gru", "regression", "gmm",
            "dbscan", "hierarchical_clustering", "cnn", "hmm",
        }
        assert "classification" in incompatible["kmeans"]
        # Fixed-shape models say what shape they need and what this data has.
        assert incompatible["cnn"] == "Needs 28\u00d728 images as 784 pixel columns; this data has 4 columns."
        assert "10 columns (5 time steps" in incompatible["hmm"]

    def test_regression_data_only_regressor_compatible(self, client):
        data_id = _load_sample(client, "diabetes")
        response = client.post("/api/models/compatible", json={"data_id": data_id})
        body = response.json()
        compatible_keys = {m["key"] for m in body["compatible"]}
        # rnn/lstm/gru need exactly 6 columns; diabetes has 10.
        assert compatible_keys == {"regression", "ann"}
        incompatible = {m["key"]: m["reason"] for m in body["incompatible"]}
        assert incompatible["rnn"] == (
            "Needs exactly 6 columns (3 time steps \u00d7 2 values); this data has 10."
        )

    def test_clustering_data_clusterer_compatible(self, client):
        data_id = _load_sample(client, "blobs")
        response = client.post("/api/models/compatible", json={"data_id": data_id})
        body = response.json()
        compatible_keys = {m["key"] for m in body["compatible"]}
        assert compatible_keys == {"kmeans", "gmm", "dbscan", "hierarchical_clustering"}

    def test_clusterer_on_labelled_data_is_incompatible_with_reason_not_an_error(self, client):
        data_id = _load_sample(client, "iris")
        response = client.post("/api/models/compatible", json={"data_id": data_id})
        assert response.status_code == 200  # not an error response
        incompatible = {m["key"]: m for m in response.json()["incompatible"]}
        assert "kmeans" in incompatible
        assert isinstance(incompatible["kmeans"]["reason"], str) and incompatible["kmeans"]["reason"]

    def test_unknown_data_id_returns_404(self, client):
        response = client.post("/api/models/compatible", json={"data_id": "does-not-exist"})
        assert response.status_code == 404
        assert response.json()["code"] == "not_found"
