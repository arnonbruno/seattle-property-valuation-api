import math
import time
import pytest


@pytest.mark.integration
def test_health_endpoint_integration(http_client):
    response = http_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


@pytest.mark.integration
def test_predict_endpoint_integration(http_client, sample_home_features):
    response = http_client.post("/predict", json=sample_home_features)
    assert response.status_code == 200
    response_data = response.json()
    assert "predicted_price" in response_data
    assert isinstance(response_data["predicted_price"], float)
    assert response_data["predicted_price"] > 0


@pytest.mark.integration
def test_predict_missing_values_integration(http_client):
    payload = {
        "bedrooms": 3,
        "bathrooms": None,
        "sqft_living": 2000,
        "sqft_lot": None,
        "floors": 2,
        "sqft_above": 1500,
        "sqft_basement": 500,
        "zipcode": "98125",
    }
    response = http_client.post("/predict", json=payload)
    assert response.status_code == 200
    price = response.json()["predicted_price"]
    assert isinstance(price, float)
    assert math.isfinite(price)
    assert price > 0


@pytest.mark.integration
def test_predict_unknown_zipcode_integration(http_client, sample_home_features):
    payload = {**sample_home_features, "zipcode": "00000"}
    response = http_client.post("/predict", json=payload)
    assert response.status_code == 422


@pytest.mark.integration
def test_predict_latency_integration(http_client, sample_home_features):
    http_client.post("/predict", json=sample_home_features)
    latencies_ms = []
    for _ in range(25):
        start = time.perf_counter()
        resp = http_client.post("/predict", json=sample_home_features)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
        assert resp.status_code == 200

    mean_latency = sum(latencies_ms) / len(latencies_ms)
    assert mean_latency < 25.0
