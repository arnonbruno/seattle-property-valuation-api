import math
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st

from create_model import SALES_COLUMN_SELECTION, load_data
from utils.loader import (
    DEFAULT_DEMOGRAPHICS_PATH,
    DEFAULT_SALES_PATH,
    HOUSE_FEATURES,
    get_demographics,
    get_resources,
)

VALID_ZIPCODES = list(get_resources().demographics.keys())


def test_health_endpoint(test_client):
    response = test_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_predict_endpoint_valid_input(test_client, sample_home_features):
    response = test_client.post("/predict", json=sample_home_features)
    assert response.status_code == 200
    data = response.json()
    assert "predicted_price" in data
    assert isinstance(data["predicted_price"], float)
    assert math.isfinite(data["predicted_price"])
    assert data["predicted_price"] > 0


def test_predict_strips_zipcode_whitespace(test_client, sample_home_features):
    clean_resp = test_client.post("/predict", json=sample_home_features)
    padded_payload = {**sample_home_features, "zipcode": f"  {sample_home_features['zipcode']}  "}
    padded_resp = test_client.post("/predict", json=padded_payload)
    assert padded_resp.status_code == 200
    assert padded_resp.json() == clean_resp.json()


def test_predict_with_missing_values(test_client):
    complete_payload = {
        "bedrooms": 3,
        "bathrooms": 2.5,
        "sqft_living": 2000,
        "sqft_lot": 5000,
        "floors": 2,
        "sqft_above": 1500,
        "sqft_basement": 500,
        "zipcode": "98125",
    }
    missing_payload = {
        **complete_payload,
        "bathrooms": None,
        "sqft_lot": None,
    }

    complete_resp = test_client.post("/predict", json=complete_payload)
    missing_resp = test_client.post("/predict", json=missing_payload)

    assert complete_resp.status_code == 200
    assert missing_resp.status_code == 200

    complete_price = complete_resp.json()["predicted_price"]
    imputed_price = missing_resp.json()["predicted_price"]
    assert math.isfinite(imputed_price)
    assert imputed_price > 0
    assert abs(imputed_price - complete_price) / complete_price < 0.25


def test_predict_with_only_zipcode(test_client):
    response = test_client.post("/predict", json={"zipcode": "98125"})
    assert response.status_code == 200
    price = response.json()["predicted_price"]
    assert isinstance(price, float)
    assert math.isfinite(price)
    assert price > 0


@pytest.mark.parametrize(
    "override,expected_detail_substring",
    [
        ({"zipcode": "00000"}, "00000"),
        ({"zipcode": "123"}, "string_too_short"),
        ({"bedrooms": -1}, "greater_than_equal"),
        ({"sqft_living": 0}, "greater_than"),
        ({"sqft_lot": -500}, "greater_than"),
        ({"floors": 0}, "greater_than"),
        ({"sqft_above": 0}, "greater_than"),
        ({"sqft_basement": -10}, "greater_than_equal"),
    ],
)
def test_predict_invalid_inputs_return_422(
    test_client, sample_home_features, override, expected_detail_substring
):
    payload = {**sample_home_features, **override}
    response = test_client.post("/predict", json=payload)
    assert response.status_code == 422
    assert expected_detail_substring in response.text


def test_predict_missing_zipcode_returns_422(test_client, sample_home_features):
    payload = {k: v for k, v in sample_home_features.items() if k != "zipcode"}
    response = test_client.post("/predict", json=payload)
    assert response.status_code == 422


@settings(max_examples=25, deadline=None)
@given(
    bedrooms=st.none() | st.integers(min_value=0, max_value=10),
    bathrooms=st.none() | st.floats(min_value=0.0, max_value=8.0, allow_nan=False, allow_infinity=False),
    sqft_living=st.none() | st.floats(min_value=300.0, max_value=10000.0, allow_nan=False, allow_infinity=False),
    sqft_lot=st.none() | st.floats(min_value=500.0, max_value=500000.0, allow_nan=False, allow_infinity=False),
    floors=st.none() | st.floats(min_value=1.0, max_value=4.0, allow_nan=False, allow_infinity=False),
    sqft_above=st.none() | st.floats(min_value=300.0, max_value=9000.0, allow_nan=False, allow_infinity=False),
    sqft_basement=st.none() | st.floats(min_value=0.0, max_value=4000.0, allow_nan=False, allow_infinity=False),
    zipcode=st.sampled_from(VALID_ZIPCODES),
)
def test_predict_property_arbitrary_missing_subsets(
    bedrooms,
    bathrooms,
    sqft_living,
    sqft_lot,
    floors,
    sqft_above,
    sqft_basement,
    zipcode,
):
    from fastapi.testclient import TestClient
    from src.main import app

    payload = {
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "sqft_living": sqft_living,
        "sqft_lot": sqft_lot,
        "floors": floors,
        "sqft_above": sqft_above,
        "sqft_basement": sqft_basement,
        "zipcode": zipcode,
    }
    client = TestClient(app)
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    price = resp.json()["predicted_price"]
    assert isinstance(price, float)
    assert math.isfinite(price)
    assert price > 0


def test_predict_future_unseen_examples(test_client):
    unseen_path = DEFAULT_SALES_PATH.parent / "future_unseen_examples.csv"
    df = pd.read_csv(unseen_path, dtype={"zipcode": str}).head(20)
    cols = HOUSE_FEATURES + ["zipcode"]

    for _, row in df[cols].iterrows():
        payload = row.to_dict()
        resp = test_client.post("/predict", json=payload)
        assert resp.status_code == 200
        price = resp.json()["predicted_price"]
        assert math.isfinite(price) and price > 0

        masked_payload = {**payload, "bathrooms": None, "sqft_above": None}
        masked_resp = test_client.post("/predict", json=masked_payload)
        assert masked_resp.status_code == 200
        masked_price = masked_resp.json()["predicted_price"]
        assert math.isfinite(masked_price) and masked_price > 0


def test_loader_and_training_data_helpers():
    resources = get_resources()
    assert len(resources.model_features) == 33
    assert "98125" in resources.demographics
    assert get_demographics("98125") == resources.demographics["98125"]
    assert get_demographics("00000") == {}

    x, y = load_data(
        str(DEFAULT_SALES_PATH),
        str(DEFAULT_DEMOGRAPHICS_PATH),
        SALES_COLUMN_SELECTION,
    )
    assert len(x) == len(y) == 21613
    assert list(x.columns) == resources.model_features
