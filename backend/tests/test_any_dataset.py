"""Integration-layer behaviour that lets Ensemble work on any reasonable
dataset: label encoding, QDA, batch isolation, dates, IDs, regression targets
and real feature names."""
import io

import numpy as np
import pandas as pd
import pytest

from tests import datasets


def _upload(client, ds, **form):
    r = client.post(
        "/api/data/upload",
        files={"file": ("d.csv", io.BytesIO(ds.csv()), "text/csv")},
        data={"target_column": ds.target, **form} if ds.target else {"has_target": "false"},
    )
    assert r.status_code == 200, r.text
    return r.json()


def _train(client, data_id, models, **extra):
    r = client.post("/api/training/train", json={"data_id": data_id, "models": models, **extra})
    assert r.status_code == 200, r.text
    return r.json()


def _predict(client, run, model_key, csv: str):
    return client.post(
        "/api/prediction/predict",
        data={"training_id": run["training_id"], "model_key": model_key},
        files={"file": ("r.csv", io.BytesIO(csv.encode()), "text/csv")},
    )


def _row_csv(client, run) -> str:
    row = client.get(f"/api/training/{run['training_id']}/test-row").json()["values"]
    return ",".join(row) + "\n" + ",".join("" if v is None else str(v) for v in row.values()) + "\n"


class TestStringLabels:
    def test_ann_trains_on_text_labels_and_shows_them_back(self, client):
        profile = _upload(client, datasets.iris())
        run = _train(client, profile["data_id"], [{"model_key": "ann", "hyperparameters": {"epochs": 20}}])
        result = run["results"][0]
        assert result["error"] is None
        assert set(result["metrics"]["labels"]) <= {"setosa", "versicolor", "virginica"}
        pred = _predict(client, run, "ann", _row_csv(client, run)).json()
        assert pred["predictions"][0] in {"setosa", "versicolor", "virginica"}
        assert pred["class_labels"] == ["setosa", "versicolor", "virginica"]
        assert len(pred["probabilities"][0]) == 3

    def test_cnn_trains_on_text_labels(self, client):
        ds = datasets.digits_28x28()
        ds.df["digit"] = ds.df["digit"].map(lambda d: f"digit_{d}")
        profile = _upload(client, ds)
        run = _train(client, profile["data_id"],
                     [{"model_key": "cnn", "hyperparameters": {"epochs": 1}}])
        assert run["results"][0]["error"] is None
        assert all(label.startswith("digit_") for label in run["results"][0]["metrics"]["labels"])


class TestQda:
    def _wide(self):
        rng = np.random.default_rng(1)
        df = pd.DataFrame(rng.normal(size=(60, 40)), columns=[f"c{i}" for i in range(40)])
        df["kind"] = np.where(df["c0"] > 0, "a", "b")
        return datasets.Dataset("wide", df, "kind")

    def test_flagged_before_training_when_rows_per_class_are_too_few(self, client):
        profile = _upload(client, self._wide())
        body = client.post("/api/models/compatible", json={"data_id": profile["data_id"]}).json()
        reason = {m["key"]: m["reason"] for m in body["incompatible"]}["qda"]
        assert reason.startswith(
            "QDA needs more rows in each class than columns. "
            "Try Reduce dimensions (step 2b) or fewer columns.")

    def test_failure_at_training_is_the_plain_message_and_others_still_train(self, client):
        ds = datasets.iris()
        profile = _upload(client, ds)
        # A big test share leaves ~15 training rows per class: fine for iris (4 columns), so
        # widen the data instead: 40 columns, default split, QDA unselected by the UI but
        # sent anyway in a batch.
        wide = _upload(client, self._wide())
        run = _train(client, wide["data_id"], [
            {"model_key": "logistic_regression"}, {"model_key": "qda"}, {"model_key": "cart"}])
        by_key = {r["model_key"]: r for r in run["results"]}
        assert by_key["qda"]["error"].startswith("QDA needs more rows in each class than columns.")
        assert by_key["qda"]["metrics"] == {}
        assert by_key["logistic_regression"]["error"] is None and by_key["logistic_regression"]["metrics"]
        assert by_key["cart"]["error"] is None and by_key["cart"]["metrics"]
        assert profile["data_id"]

    def test_failed_model_cannot_predict_or_compare_but_says_why(self, client):
        wide = _upload(client, self._wide())
        run = _train(client, wide["data_id"], [{"model_key": "logistic_regression"}, {"model_key": "qda"}])
        pred = _predict(client, run, "qda", _row_csv(client, run))
        assert pred.status_code == 400 and "QDA needs more rows" in pred.json()["message"]
        cmp = client.post("/api/results/comparison", json={"models": [
            {"training_id": run["training_id"], "model_key": "logistic_regression"},
            {"training_id": run["training_id"], "model_key": "qda"}]})
        assert cmp.status_code == 400 and "can't be compared" in cmp.json()["message"]
        again = client.get(f"/api/training/{run['training_id']}/results").json()
        assert [r["error"] is None for r in again["results"]] == [True, False]


class TestBatchIsolation:
    def test_one_bad_model_does_not_stop_the_others(self, client):
        profile = _upload(client, datasets.iris())
        run = _train(client, profile["data_id"], [
            {"model_key": "logistic_regression"},
            {"model_key": "logistic_regression", "hyperparameters": {}},
            {"model_key": "svm", "hyperparameters": {"C": -5}},  # fails inside fit()
            {"model_key": "knn"},
        ])
        errors = [r["error"] for r in run["results"]]
        assert errors[0] is None and errors[1] is None and errors[3] is None
        assert errors[2] and "could not be trained" in errors[2]


class TestDates:
    def test_date_column_becomes_days_and_is_noted(self, client):
        ds = datasets.ts_date_promo_temp_sales()
        profile = _upload(client, ds)
        date = next(c for c in profile["columns"] if c["name"] == "date")
        assert date["role"] == "date"
        assert any("'date' is a date: used as days since 2023-01-01" in n for n in profile["notes"])
        assert profile["n_model_features"] == 3  # days, promo, temp -- not label-encoded


class TestIdColumns:
    def _frame(self):
        ds = datasets.messy_business()
        return ds

    def test_id_is_dropped_noted_and_not_a_feature(self, client):
        profile = _upload(client, self._frame())
        ident = next(c for c in profile["columns"] if c["name"] == "customer_id")
        assert ident["role"] == "id"
        assert any("'customer_id' is different in every row" in n for n in profile["notes"])
        run = _train(client, profile["data_id"], [{"model_key": "cart"}])
        names = run["results"][0]["feature_names"]
        assert not any("customer_id" in n for n in names)
        assert "signup_date" in names

    def test_predict_accepts_rows_with_or_without_the_id(self, client):
        profile = _upload(client, self._frame())
        run = _train(client, profile["data_id"], [{"model_key": "cart"}])
        row = client.get(f"/api/training/{run['training_id']}/test-row").json()["values"]
        assert "customer_id" not in row
        with_id = {"customer_id": "C-new", **row}
        csv = ",".join(with_id) + "\n" + ",".join("" if v is None else str(v) for v in with_id.values()) + "\n"
        assert _predict(client, run, "cart", csv).status_code == 200

    def test_id_cannot_be_target(self, client):
        ds = self._frame()
        r = client.post("/api/data/upload",
                        files={"file": ("d.csv", io.BytesIO(ds.csv()), "text/csv")},
                        data={"target_column": "customer_id"})
        assert r.status_code == 400 and "looks like an ID" in r.json()["message"]


class TestRegressionTargetScale:
    @pytest.mark.parametrize("model_key", ["ann", "regression"])
    def test_large_targets_train_well_and_stay_in_original_units(self, client, model_key):
        ds = datasets.ts_date_promo_temp_sales()  # sales in the thousands
        profile = _upload(client, ds)
        params = {"epochs": 60} if model_key == "ann" else {}
        run = _train(client, profile["data_id"], [{"model_key": model_key, "hyperparameters": params}])
        metrics = run["results"][0]["metrics"]
        assert metrics["r2"] > 0.8, metrics  # unscaled, the ANN scored r2 < -50 here
        assert metrics["rmse"] < 500  # in sales units, not standard deviations
        value = _predict(client, run, model_key, _row_csv(client, run)).json()["predictions"][0]
        assert 2000 < value < 8000

    @pytest.mark.parametrize("model_key", ["rnn", "lstm", "gru"])
    def test_sequence_models_handle_large_targets(self, client, model_key):
        ds = datasets.seq_3x2_regression()
        ds.df[ds.target] = ds.df[ds.target] * 1000 + 5000
        profile = _upload(client, ds)
        run = _train(client, profile["data_id"],
                     [{"model_key": model_key, "hyperparameters": {"max_epochs": 40}}])
        assert run["results"][0]["metrics"]["r2"] > 0.5


class TestFeatureNames:
    def test_importance_uses_column_names(self, client):
        profile = _upload(client, datasets.iris())
        run = _train(client, profile["data_id"], [{"model_key": "cart"}, {"model_key": "random_forest"}])
        for result in run["results"]:
            assert set(result["feature_importance"]) == set(result["feature_names"])
            assert "sepal length (cm)" in result["feature_importance"]

    def test_pca_names_are_pc_numbers(self, client):
        profile = _upload(client, datasets.breast_cancer())
        client.post(f"/api/data/{profile['data_id']}/reduce-dimensions", json={"apply": True})
        run = _train(client, profile["data_id"], [{"model_key": "cart"}])
        result = run["results"][0]
        assert result["feature_names"][:2] == ["PC1", "PC2"]
        assert set(result["feature_importance"]) <= set(result["feature_names"])

    def test_one_hot_columns_read_as_column_equals_value(self, client):
        profile = _upload(client, datasets.messy_business())
        run = _train(client, profile["data_id"], [{"model_key": "cart"}])
        names = run["results"][0]["feature_names"]
        lowered = [n.lower() for n in names]
        # "Gold"/"gold" and "SILVER"/"silver" are one category each, not two.
        assert lowered.count("plan = gold") == 1 and lowered.count("plan = silver") == 1
        assert lowered.count("region = east") == 1 and "region = east " not in names
        assert set(run["results"][0]["feature_importance"]) == set(names)

    def test_polynomial_terms_are_named_from_columns(self, client):
        profile = _upload(client, datasets.diabetes())
        run = _train(client, profile["data_id"], [{"model_key": "regression"}])
        keys = set(run["results"][0]["feature_importance"])
        assert "bmi" in keys and "bmi^2" in keys and "age bmi" in keys
        assert not any(k.startswith("feature_") for k in keys)


class TestCaseVariants:
    def test_target_spellings_merge_into_one_class(self, client):
        rng = np.random.default_rng(0)
        df = pd.DataFrame({"x": rng.normal(size=100)})
        df["y"] = rng.choice(["Yes", "yes ", "YES", "no", "No"], 100)
        r = client.post("/api/data/upload",
                        files={"file": ("d.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")},
                        data={"target_column": "y"})
        assert r.status_code == 200, r.text
        assert len(r.json()["class_imbalance"]["class_counts"]) == 2
        assert any("Merged spellings of one class in 'y'" in n for n in r.json()["notes"])


class TestDefaultTarget:
    def test_last_column_being_an_id_falls_back_to_the_last_real_column(self, client):
        ds = datasets.messy_business()
        df = ds.df[["age", "plan", "monthly_spend", "churned", "customer_id"]]
        r = client.post("/api/data/upload",
                        files={"file": ("d.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")})
        assert r.status_code == 200, r.text
        assert r.json()["target_column"] == "churned"
        assert any("'customer_id' looks like an ID or a date" in n for n in r.json()["notes"])
