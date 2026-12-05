"""API integration tests for the upload/EDA endpoints
(ARCHITECTURE.md SS6, BUILD_SESSIONS.md Session 2).

Done-when criterion: a real CSV and a sample dataset both return an EDA
payload with the imbalance flag correct on a deliberately skewed target.
"""
import io

import numpy as np
import pandas as pd
import pytest

from app.core import storage


@pytest.fixture(autouse=True)
def _clean_storage():
    storage.clear()
    yield
    storage.clear()


def _csv_bytes(df: pd.DataFrame) -> io.BytesIO:
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return buf


def _skewed_df(n=100):
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "a": rng.standard_normal(n),
        "b": rng.standard_normal(n),
        "cat": rng.choice(["x", "y", "z"], size=n),
        "label": ["pos"] * 5 + ["neg"] * (n - 5),
    })


class TestUpload:
    def test_real_csv_returns_eda_payload_with_correct_imbalance_flag(self, client):
        df = _skewed_df()
        response = client.post(
            "/api/data/upload",
            files={"file": ("skewed.csv", _csv_bytes(df), "text/csv")},
            data={"target_column": "label"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["data_type"] == "classification"
        assert body["class_imbalance"]["is_imbalanced"] is True
        assert body["class_imbalance"]["message"] == "Class imbalance present; predictions may be biased."
        assert len(body["columns"]) == 4

    def test_defaults_target_to_last_column(self, client):
        df = pd.DataFrame({"a": range(60), "b": [0, 1] * 30})
        response = client.post(
            "/api/data/upload", files={"file": ("d.csv", _csv_bytes(df), "text/csv")},
        )
        assert response.status_code == 200
        assert response.json()["target_column"] == "b"

    def test_explicit_no_target_is_clustering(self, client):
        df = pd.DataFrame({"a": range(60), "b": range(60)})
        response = client.post(
            "/api/data/upload",
            files={"file": ("d.csv", _csv_bytes(df), "text/csv")},
            data={"has_target": "false"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["data_type"] == "clustering"
        assert body["target_column"] is None

    def test_rejects_wrong_format(self, client):
        response = client.post(
            "/api/data/upload",
            files={"file": ("bad.csv", io.BytesIO(b"\x00\x01\x02garbage"), "text/csv")},
        )
        assert response.status_code == 400
        assert response.json()["error"] is True
        assert response.json()["code"] == "data_validation_error"

    def test_rejects_fewer_than_50_rows(self, client):
        df = pd.DataFrame({"a": range(10), "b": range(10)})
        response = client.post(
            "/api/data/upload", files={"file": ("small.csv", _csv_bytes(df), "text/csv")},
        )
        assert response.status_code == 400

    def test_rejects_more_than_100_columns(self, client):
        df = pd.DataFrame(np.zeros((60, 101)))
        response = client.post(
            "/api/data/upload", files={"file": ("wide.csv", _csv_bytes(df), "text/csv")},
        )
        assert response.status_code == 400

    def test_rejects_no_numeric_columns(self, client):
        df = pd.DataFrame({"a": ["x"] * 60, "b": ["y"] * 60})
        response = client.post(
            "/api/data/upload", files={"file": ("str.csv", _csv_bytes(df), "text/csv")},
        )
        assert response.status_code == 400

    def test_error_shape_matches_contract(self, client):
        df = pd.DataFrame({"a": range(10)})
        response = client.post(
            "/api/data/upload", files={"file": ("small.csv", _csv_bytes(df), "text/csv")},
        )
        body = response.json()
        assert set(body.keys()) == {"error", "code", "message", "details"}


class TestGetData:
    def test_round_trips_through_storage(self, client):
        df = _skewed_df()
        upload_response = client.post(
            "/api/data/upload",
            files={"file": ("skewed.csv", _csv_bytes(df), "text/csv")},
            data={"target_column": "label"},
        )
        data_id = upload_response.json()["data_id"]

        get_response = client.get(f"/api/data/{data_id}")
        assert get_response.status_code == 200
        assert get_response.json() == upload_response.json()

    def test_unknown_id_returns_404_with_error_shape(self, client):
        response = client.get("/api/data/does-not-exist")
        assert response.status_code == 404
        body = response.json()
        assert body["error"] is True
        assert body["code"] == "not_found"


class TestSamples:
    def test_lists_samples(self, client):
        response = client.get("/api/data/samples")
        assert response.status_code == 200
        ids = {s["id"] for s in response.json()["samples"]}
        assert ids == {"iris", "diabetes", "blobs", "breast_cancer"}

    def test_load_sample_returns_eda_payload(self, client):
        response = client.post("/api/data/samples/iris")
        assert response.status_code == 200
        body = response.json()
        assert body["data_type"] == "classification"
        assert body["target_column"] == "species"
        assert body["class_imbalance"]["is_imbalanced"] is False

    def test_loaded_sample_is_retrievable_by_id(self, client):
        load_response = client.post("/api/data/samples/diabetes")
        data_id = load_response.json()["data_id"]
        get_response = client.get(f"/api/data/{data_id}")
        assert get_response.status_code == 200
        assert get_response.json()["data_type"] == "regression"

    def test_clustering_sample_has_no_target(self, client):
        response = client.post("/api/data/samples/blobs")
        body = response.json()
        assert body["data_type"] == "clustering"
        assert body["target_column"] is None
        assert body["class_imbalance"] is None

    def test_unknown_sample_id_returns_404(self, client):
        response = client.post("/api/data/samples/does-not-exist")
        assert response.status_code == 404
        assert response.json()["code"] == "not_found"


def _wide_low_rank_df(n=60, n_features=20, n_latent=3, seed=0):
    """A wide numeric dataset whose real structure is n_latent-dimensional,
    so 95%-variance PCA should keep far fewer than n_features components."""
    rng = np.random.default_rng(seed)
    latent = rng.standard_normal((n, n_latent))
    projection = rng.standard_normal((n_latent, n_features))
    X = latent @ projection + rng.standard_normal((n, n_features)) * 0.01
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(n_features)])
    df["label"] = rng.integers(0, 2, n)
    return df


class TestReduceDimensions:
    def _upload(self, client, df, **form):
        response = client.post(
            "/api/data/upload",
            files={"file": ("wide.csv", _csv_bytes(df), "text/csv")},
            data=form,
        )
        assert response.status_code == 200
        return response.json()["data_id"]

    def test_apply_true_fits_pca_and_returns_component_count(self, client):
        data_id = self._upload(client, _wide_low_rank_df(), target_column="label")
        response = client.post(f"/api/data/{data_id}/reduce-dimensions", json={"apply": True})
        assert response.status_code == 200
        body = response.json()
        assert body["reduction_applied"] is True
        assert body["n_original_columns"] == 20
        assert body["n_model_features"] == 20
        assert body["n_components"] < 20
        cumulative = body["cumulative_explained_variance"]
        assert len(cumulative) == body["n_components"]
        assert cumulative == sorted(cumulative)
        assert cumulative[-1] >= 0.95 - 1e-6
        assert len(body["explained_variance_ratio"]) == body["n_components"]
        assert sum(body["explained_variance_ratio"]) >= 0.95 - 1e-6

    def test_apply_false_returns_original_feature_count_only(self, client):
        data_id = self._upload(client, _wide_low_rank_df(), target_column="label")
        response = client.post(f"/api/data/{data_id}/reduce-dimensions", json={"apply": False})
        assert response.status_code == 200
        assert response.json() == {
            "reduction_applied": False,
            "n_components": None,
            "explained_variance_ratio": None,
            "cumulative_explained_variance": None,
            "n_original_columns": 20,
            "n_model_features": 20,
        }

    def test_no_target_dataset_counts_all_columns(self, client):
        df = _wide_low_rank_df().drop(columns=["label"])
        data_id = self._upload(client, df, has_target="false")
        response = client.post(f"/api/data/{data_id}/reduce-dimensions", json={"apply": False})
        assert response.json()["n_original_columns"] == 20

    def test_unknown_data_id_returns_404(self, client):
        response = client.post("/api/data/does-not-exist/reduce-dimensions", json={"apply": True})
        assert response.status_code == 404
        assert response.json()["code"] == "not_found"


class TestPcaProfile:
    def _profile(self, client, df, **form):
        response = client.post(
            "/api/data/upload",
            files={"file": ("d.csv", _csv_bytes(df), "text/csv")},
            data=form or {"target_column": "label"},
        )
        assert response.status_code == 200
        return response.json()

    @pytest.mark.parametrize(("n_features", "offered"), [(15, False), (16, True)])
    def test_offered_only_above_15_features(self, client, n_features, offered):
        body = self._profile(client, _wide_low_rank_df(n_features=n_features))
        assert body["n_model_features"] == n_features
        assert body["pca_offered"] is offered

    def test_threshold_counts_features_after_encoding(self, client):
        df = _wide_low_rank_df(n_features=12)
        df.insert(0, "colour", ["a", "b", "c", "d"] * 15)
        body = self._profile(client, df)
        assert body["n_original_columns"] == 13
        assert body["n_model_features"] == 16
        assert body["pca_offered"] is True

    @pytest.mark.parametrize(
        ("sample_id", "offered"),
        [("iris", False), ("diabetes", False), ("blobs", False), ("breast_cancer", True)],
    )
    def test_offer_on_samples(self, client, sample_id, offered):
        body = client.post(f"/api/data/samples/{sample_id}").json()
        assert body["pca_offered"] is offered

    def test_boolean_column_is_encoded_as_a_category(self, client):
        df = _wide_low_rank_df()
        df["flag"] = [True, False] * 30
        body = self._profile(client, df)
        assert body["n_model_features"] == 22
        assert body["pca_offered"] is True

    def test_get_reflects_applied_then_cleared_reduction(self, client):
        data_id = self._profile(client, _wide_low_rank_df())["data_id"]
        url = f"/api/data/{data_id}/reduce-dimensions"

        reduced = client.post(url, json={"apply": True}).json()
        body = client.get(f"/api/data/{data_id}").json()
        assert body["pca_applied"] is True
        assert body["n_components"] == reduced["n_components"]
        assert body["retained_variance"] == reduced["cumulative_explained_variance"][-1]

        client.post(url, json={"apply": False})
        body = client.get(f"/api/data/{data_id}").json()
        assert body["pca_applied"] is False
        assert body["n_components"] is None
        assert body["retained_variance"] is None

    def test_empty_column_beside_text_features_is_dropped(self, client):
        df = pd.DataFrame(
            {"empty": [None] * 60, "colour": ["a", "b"] * 30, "label": [0, 1] * 30},
        )
        body = self._profile(client, df)
        assert body["n_model_features"] == 2

        response = client.post(
            "/api/training/train",
            json={
                "data_id": body["data_id"],
                "models": [{"model_key": "logistic_regression"}],
            },
        )
        assert response.status_code == 200

    def test_no_usable_feature_column_is_a_clear_400(self, client):
        df = pd.DataFrame({"empty": [None] * 60, "label": [0, 1] * 30})
        response = client.post(
            "/api/data/upload",
            files={"file": ("d.csv", _csv_bytes(df), "text/csv")},
            data={"target_column": "label"},
        )
        assert response.status_code == 400
        assert "no columns" in response.json()["message"]
