import argparse
import math
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from utils.loader import HOUSE_FEATURES


def get_client(base_url: str | None):
    if base_url:
        try:
            resp = httpx.get(f"{base_url.rstrip('/')}/health", timeout=2.0)
            if resp.status_code == 200:
                print(f"Connected to running API at {base_url}")
                return httpx.Client(base_url=base_url, timeout=10.0)
        except httpx.HTTPError:
            pass
    from fastapi.testclient import TestClient
    from src.main import app

    print("Using in-process FastAPI TestClient")
    return TestClient(app)


def run_verification(base_url: str | None, data_path: Path) -> None:
    df = pd.read_csv(data_path, dtype={"zipcode": str})
    columns = HOUSE_FEATURES + ["zipcode"]
    records = df[columns].to_dict(orient="records")

    with get_client(base_url) as client:
        health = client.get("/health")
        assert health.status_code == 200, f"Health check failed: {health.text}"

        complete_latencies = []
        complete_preds = []
        for row in records:
            t0 = time.perf_counter()
            resp = client.post("/predict", json=row)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert resp.status_code == 200, f"Request failed: {resp.text}"
            price = resp.json()["predicted_price"]
            assert isinstance(price, float) and math.isfinite(price) and price > 0
            complete_latencies.append(elapsed_ms)
            complete_preds.append(price)

        missing_latencies = []
        imputed_preds = []
        for row in records:
            partial_row = {**row, "bathrooms": None, "sqft_lot": None}
            t0 = time.perf_counter()
            resp = client.post("/predict", json=partial_row)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert resp.status_code == 200, f"Imputed request failed: {resp.text}"
            price = resp.json()["predicted_price"]
            assert isinstance(price, float) and math.isfinite(price) and price > 0
            missing_latencies.append(elapsed_ms)
            imputed_preds.append(price)

    c_lat = np.array(complete_latencies)
    m_lat = np.array(missing_latencies)
    c_pred = np.array(complete_preds)
    i_pred = np.array(imputed_preds)
    mape = np.mean(np.abs(i_pred - c_pred) / c_pred) * 100.0

    print(f"Verified {len(records)} unseen property records from {data_path.name}")
    print(
        f"Complete inputs latency (ms): mean={c_lat.mean():.2f}, "
        f"p50={np.percentile(c_lat, 50):.2f}, p95={np.percentile(c_lat, 95):.2f}"
    )
    print(
        f"Missing inputs latency  (ms): mean={m_lat.mean():.2f}, "
        f"p50={np.percentile(m_lat, 50):.2f}, p95={np.percentile(m_lat, 95):.2f}"
    )
    print(
        f"Prediction shift when masking bathrooms & sqft_lot: "
        f"mean relative difference = {mape:.2f}%"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify Sound Realty prediction API")
    parser.add_argument(
        "--url",
        default="http://localhost:8000",
        help="Base URL of running API (falls back to TestClient if unreachable)",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT_DIR / "src" / "data" / "future_unseen_examples.csv",
        help="Path to CSV containing unseen test examples",
    )
    args = parser.parse_args()
    run_verification(args.url, args.data)
