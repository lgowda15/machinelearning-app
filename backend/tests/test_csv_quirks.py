"""Real-world CSV quirks. Each one either works (with a plain note on Explore)
or is refused at upload with a message a person can act on. None may crash."""
import io

import numpy as np
import pandas as pd
import pytest

N = 80
RNG = np.random.default_rng(3)


def _base(n: int = N) -> pd.DataFrame:
    x = RNG.normal(size=n)
    return pd.DataFrame({
        "height": x.round(3),
        "weight": (2 * x + RNG.normal(size=n)).round(3),
        "colour": RNG.choice(["red", "green", "blue"], n),
        "label": np.where(x > 0, "yes", "no"),
    })


def _upload(client, raw: bytes, target="label"):
    return client.post(
        "/api/data/upload",
        files={"file": ("q.csv", io.BytesIO(raw), "text/csv")},
        data={"target_column": target} if target else {"has_target": "false"},
    )


def _csv(df: pd.DataFrame, **kw) -> bytes:
    return df.to_csv(index=False, **kw).encode()


def _assert_refused_plainly(response):
    assert response.status_code == 400, response.text
    body = response.json()
    assert body["error"] is True and body["message"]
    assert "Traceback" not in body["message"] and "Error(" not in body["message"]
    return body["message"]


def _trains(client, profile: dict, model_key="logistic_regression"):
    r = client.post("/api/training/train", json={
        "data_id": profile["data_id"], "models": [{"model_key": model_key}]})
    assert r.status_code == 200, r.text
    assert r.json()["results"][0]["error"] is None
    return r.json()


def test_utf8_bom_is_ignored_and_first_column_name_is_clean(client):
    r = _upload(client, b"\xef\xbb\xbf" + _csv(_base()))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["columns"][0]["name"] == "height"
    assert any("byte-order mark" in n for n in body["notes"])
    _trains(client, body)


def test_semicolon_delimiter_with_decimal_commas(client):
    df = _base()
    raw = df.to_csv(index=False, sep=";", decimal=",").encode()
    r = _upload(client, raw)
    assert r.status_code == 200, r.text
    body = r.json()
    cols = {c["name"]: c for c in body["columns"]}
    assert cols["height"]["dtype"] == "numeric"
    assert cols["height"]["mean"] == pytest.approx(df["height"].mean(), abs=1e-6)
    assert any("semicolons" in n for n in body["notes"])
    _trains(client, body)


def test_thousands_separators_are_numbers(client):
    df = _base()
    df["revenue"] = [f"{v:,}" for v in RNG.integers(1_000, 9_999_999, N)]
    r = _upload(client, _csv(df, quoting=1))  # every field quoted: "1,234"
    assert r.status_code == 200, r.text
    body = r.json()
    revenue = next(c for c in body["columns"] if c["name"] == "revenue")
    assert revenue["dtype"] == "numeric" and revenue["min"] >= 1000
    assert any("thousands separators" in n for n in body["notes"])
    _trains(client, body)


def test_cp1252_file_is_read_with_accents(client):
    df = _base()
    df["shop"] = ["Café" if i % 2 else "Bar" for i in range(N)]
    r = _upload(client, _csv(df).decode().encode("cp1252"))
    assert r.status_code == 200, r.text
    assert "Café" in next(c for c in r.json()["columns"] if c["name"] == "shop")["distribution"]["categories"]


def test_currency_and_percent_are_numbers_not_ids(client):
    df = _base()
    df["price"] = [f"${v:,}" for v in RNG.permutation(np.arange(1000, 1000 + N) * 7)]  # unique
    df["cost"] = [f"₹{v:,}" for v in RNG.integers(1_000, 99_999, N)]
    df["discount"] = [f"{v}%" for v in RNG.integers(0, 30, N)]
    r = _upload(client, _csv(df))
    assert r.status_code == 200, r.text
    body = r.json()
    by_name = {c["name"]: c for c in body["columns"]}
    for name in ("price", "cost", "discount"):
        assert by_name[name]["dtype"] == "numeric" and by_name[name].get("role") != "id"
    assert by_name["price"]["min"] >= 7000
    assert any("'price' had currency symbols" in n for n in body["notes"])
    assert any("'discount' read as percent" in n for n in body["notes"])
    _trains(client, body)


def test_na_dash_and_blank_are_missing(client):
    df = _base().astype(object)
    df.loc[0:3, "height"] = "NA"
    df.loc[4:7, "height"] = "-"
    df.loc[8:11, "height"] = ""
    df.loc[12:14, "colour"] = "N/A"
    r = _upload(client, _csv(df))
    assert r.status_code == 200, r.text
    body = r.json()
    height = next(c for c in body["columns"] if c["name"] == "height")
    assert height["dtype"] == "numeric" and height["missing_count"] == 12
    colour = next(c for c in body["columns"] if c["name"] == "colour")
    assert colour["missing_count"] == 3
    assert any("as missing" in n for n in body["notes"])
    _trains(client, body)


def test_duplicate_headers_are_renamed_with_a_note(client):
    raw = _csv(_base()).replace(b"height,weight", b"height,height", 1)
    r = _upload(client, raw)
    assert r.status_code == 200, r.text
    body = r.json()
    names = [c["name"] for c in body["columns"]]
    assert names.count("height") == 1 and "height_2" in names
    assert any("appears more than once" in n for n in body["notes"])
    _trains(client, body)


def test_header_whitespace_is_trimmed(client):
    raw = _csv(_base()).replace(b"height,weight,colour,label", b" height , weight,colour ,label ", 1)
    r = _upload(client, raw)
    assert r.status_code == 200, r.text
    body = r.json()
    assert [c["name"] for c in body["columns"]] == ["height", "weight", "colour", "label"]
    assert body["target_column"] == "label"
    assert any("extra spaces" in n for n in body["notes"])


def test_all_empty_column_is_dropped_with_a_note(client):
    df = _base()
    df["nothing"] = np.nan
    r = _upload(client, _csv(df))
    assert r.status_code == 200, r.text
    body = r.json()
    assert "nothing" not in [c["name"] for c in body["columns"]]
    assert any("empty columns" in n and "nothing" in n for n in body["notes"])
    _trains(client, body)


def test_constant_column_is_kept_and_noted(client):
    df = _base()
    df["version"] = 7
    r = _upload(client, _csv(df))
    assert r.status_code == 200, r.text
    body = r.json()
    assert any("'version'" in n and "the same in every row" in n for n in body["notes"])
    for model in ("logistic_regression", "lda", "xgboost"):
        _trains(client, body, model)


def test_single_class_target_is_refused_plainly(client):
    df = _base()
    df["label"] = "yes"
    message = _assert_refused_plainly(_upload(client, _csv(df)))
    assert "same value" in message and "'label'" in message and "Choose a different target" in message


def test_class_with_one_row_is_refused_plainly(client):
    df = _base()
    df.loc[0, "label"] = "rare"
    message = _assert_refused_plainly(_upload(client, _csv(df)))
    assert "'rare'" in message and "only 1 row" in message


def test_text_target_with_too_many_values_is_refused_plainly(client):
    df = _base()
    df["city"] = [f"city{i % 15}" for i in range(N)]
    message = _assert_refused_plainly(_upload(client, _csv(df), target="city"))
    assert "at most 10 classes" in message


@pytest.mark.parametrize(("raw", "fragment"), [
    (b"", "empty"),
    (b"just one line, no rows\n", None),
    (b"a,b\n1,2,3,4\n5,6\n", None),
])
def test_unreadable_files_are_refused_plainly(client, raw, fragment):
    r = _upload(client, raw)
    message = _assert_refused_plainly(r)
    if fragment:
        assert fragment in message


def test_id_column_cannot_be_the_target(client):
    df = _base()
    df["customer_id"] = [f"C{i:04d}" for i in range(N)]
    message = _assert_refused_plainly(_upload(client, _csv(df), target="customer_id"))
    assert "looks like an ID" in message


def test_rows_without_a_target_are_dropped_with_a_note(client):
    df = _base(100)
    df.loc[:9, "label"] = np.nan
    r = _upload(client, _csv(df))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["n_rows"] == 90
    assert any("Dropped 10 rows" in n for n in body["notes"])
    _trains(client, body)


def test_target_classes_keep_the_most_common_casing(client):
    df = _base()
    df["label"] = ["yes"] * 30 + ["Yes"] * 5 + ["YES "] * 5 + ["no"] * 5 + ["NO"] * 30 + ["No"] * 5
    body = _upload(client, _csv(df)).json()
    assert set(body["class_imbalance"]["class_counts"]) == {"yes", "NO"}
