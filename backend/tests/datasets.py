"""Synthetic and scikit-learn datasets for the dataset x model matrix test.

Everything is generated in code (no network, no files). Each builder returns
a Dataset: the DataFrame to upload as a CSV, the target column (None for
clustering) and whether to apply PCA after ingest.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.datasets import (
    load_breast_cancer,
    load_diabetes,
    load_digits,
    load_iris,
    make_blobs,
)

SEED = 7


@dataclass
class Dataset:
    name: str
    df: pd.DataFrame
    target: str | None
    pca: bool = False

    def csv(self) -> bytes:
        return self.df.to_csv(index=False).encode()


def iris() -> Dataset:
    data = load_iris(as_frame=True)
    df = data.frame.rename(columns={"target": "species"})
    df["species"] = df["species"].map(dict(enumerate(data.target_names)))
    return Dataset("iris", df, "species")


def diabetes() -> Dataset:
    return Dataset("diabetes", load_diabetes(as_frame=True).frame, "target")


def blobs() -> Dataset:
    X, _ = make_blobs(n_samples=200, centers=3, n_features=4, random_state=SEED)
    return Dataset("blobs", pd.DataFrame(X, columns=[f"f{i}" for i in range(4)]), None)


def _breast_cancer(pca: bool) -> Dataset:
    data = load_breast_cancer(as_frame=True)
    df = data.frame.rename(columns={"target": "diagnosis"})
    df["diagnosis"] = df["diagnosis"].map(dict(enumerate(data.target_names)))
    return Dataset("breast_cancer+pca" if pca else "breast_cancer", df, "diagnosis", pca)


def breast_cancer() -> Dataset:
    return _breast_cancer(False)


def breast_cancer_pca() -> Dataset:
    return _breast_cancer(True)


def ts_t_sales() -> Dataset:
    rng = np.random.default_rng(SEED)
    t = np.arange(120)
    sales = 2000 + 15 * t + 300 * np.sin(t / 6) + rng.normal(0, 50, t.size)
    return Dataset("ts: t, sales", pd.DataFrame({"t": t, "sales": sales.round(0)}), "sales")


def ts_date_sales() -> Dataset:
    rng = np.random.default_rng(SEED)
    dates = pd.date_range("2023-01-01", periods=120, freq="D")
    sales = 3000 + 20 * np.arange(120) + rng.normal(0, 80, 120)
    return Dataset("ts: date, sales", pd.DataFrame(
        {"date": dates.strftime("%Y-%m-%d"), "sales": sales.round(0)}), "sales")


def ts_date_promo_temp_sales() -> Dataset:
    rng = np.random.default_rng(SEED)
    dates = pd.date_range("2023-01-01", periods=150, freq="D")
    promo = rng.integers(0, 2, 150)
    temp = 15 + 10 * np.sin(np.arange(150) / 20) + rng.normal(0, 1, 150)
    sales = 4000 + 900 * promo + 40 * temp + rng.normal(0, 60, 150)
    return Dataset("ts: date, promo, temp, sales", pd.DataFrame({
        "date": dates.strftime("%d/%m/%Y"), "promo": promo,
        "temp": temp.round(1), "sales": sales.round(0)}), "sales")


def seq_3x2_regression() -> Dataset:
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(150, 6))
    y = 3 * X[:, 4] + 2 * X[:, 5] + X[:, 0] + rng.normal(0, 0.1, 150)
    df = pd.DataFrame(X, columns=[f"t{t}_v{v}" for t in range(3) for v in range(2)])
    df["next_value"] = y
    return Dataset("sequence 3x2 regression", df, "next_value")


def seq_5x2_classification() -> Dataset:
    rng = np.random.default_rng(SEED)
    n = 180
    labels = rng.integers(0, 3, n)
    X = rng.normal(size=(n, 10)) + labels[:, None] * 0.8
    df = pd.DataFrame(X, columns=[f"t{t}_v{v}" for t in range(5) for v in range(2)])
    df["regime"] = np.array(["calm", "trend", "spike"])[labels]
    return Dataset("sequence 5x2 classification", df, "regime")


def digits_28x28() -> Dataset:
    data = load_digits()
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(data.target), 400, replace=False)
    # 8x8 -> 28x28: nearest-neighbour upscale to 32x32, then centre-crop.
    imgs = np.kron(data.images[pick], np.ones((4, 4)))[:, 2:30, 2:30]
    X = (imgs / 16.0).reshape(len(pick), 784)
    df = pd.DataFrame(X, columns=[f"px{i}" for i in range(784)])
    df["digit"] = data.target[pick]
    return Dataset("digits 28x28 (784 cols)", df, "digit")


def messy_business() -> Dataset:
    rng = np.random.default_rng(SEED)
    n = 300
    plan = rng.choice(["Gold", "gold", "SILVER", "silver", "Bronze"], n)
    region = rng.choice(["North", "south", "East ", "west"], n)
    age = rng.integers(18, 80, n).astype(float)
    spend = rng.gamma(2.0, 40.0, n).round(2)
    churn = (spend + rng.normal(0, 20, n) < 60) | (age > 70)
    df = pd.DataFrame({
        "customer_id": [f"CUST-{i:05d}" for i in range(n)],
        "signup_date": pd.to_datetime("2021-01-01")
        + pd.to_timedelta(rng.integers(0, 900, n), unit="D"),
        "age": age, "plan": plan, "region": region, "monthly_spend": spend,
        "churned": np.where(churn, rng.choice(["yes"] * 4 + ["Yes"], n), rng.choice(["no"] * 4 + ["NO "], n)),
    })
    df["signup_date"] = df["signup_date"].dt.strftime("%Y-%m-%d")
    df["price"] = [f"${v:,.0f}" for v in rng.integers(900, 9000, n)]
    df["discount"] = [f"{v}%" for v in rng.integers(0, 30, n)]
    df.loc[rng.choice(n, 25, replace=False), "age"] = np.nan
    df.loc[rng.choice(n, 20, replace=False), "monthly_spend"] = np.nan
    df.loc[rng.choice(n, 15, replace=False), "plan"] = None
    return Dataset("messy business CSV", df, "churned")


ALL = [iris, diabetes, blobs, breast_cancer, breast_cancer_pca, ts_t_sales,
       ts_date_sales, ts_date_promo_temp_sales, seq_3x2_regression,
       seq_5x2_classification, digits_28x28, messy_business]
