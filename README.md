# Seattle Property Valuation API

FastAPI service that predicts residential home prices in the Seattle area by combining property attributes from the request payload with zip code census demographics (`src/data/zipcode_demographics.csv`) and scoring them with a `scikit-learn` pipeline (`RobustScaler` + `KNeighborsRegressor`).

## Project Structure

```
.
├── src/
│   ├── main.py                      # FastAPI application entry point and lifespan startup
│   ├── api/
│   │   └── endpoints.py             # /health and /predict routes and Pydantic request schema
│   ├── model/
│   │   ├── create_model.py          # Model training script
│   │   ├── Dockerfile               # Container definition for retraining the model
│   │   ├── model.pkl                # Serialized scikit-learn pipeline (scikit-learn 1.7.2)
│   │   └── model_features.json      # Ordered list of 33 features expected by model.pkl
│   ├── data/
│   │   ├── kc_house_data.csv        # Historical King County home sales (21,613 rows)
│   │   ├── zipcode_demographics.csv # Demographic features keyed by zipcode (70 zipcodes)
│   │   └── future_unseen_examples.csv # Holdout examples for API verification (100 rows)
│   └── utils/
│       └── loader.py                # Startup loader for model, demographics map, and KNNImputer
├── scripts/
│   └── verify_api.py                # Verification and latency benchmark script
├── notebooks/
│   └── imputation_experiment.ipynb  # Comparison of mean, median, and KNN imputation
├── test/
│   ├── conftest.py                  # Shared pytest fixtures
│   ├── unit/
│   │   └── test_api_unit.py         # In-process unit tests
│   └── integration/
│       └── test_api_integration.py  # End-to-end HTTP integration tests
├── Dockerfile                       # Production API container definition
├── Dockerfile.test                  # Test runner container definition
├── docker-compose.test.yml          # Docker Compose stack for integration tests
├── Makefile                         # Test automation targets
├── requirements.txt                 # Pinned runtime dependencies
└── requirements-test.txt            # Test dependencies
```

## Summary of Changes

### 1. Missing Data Imputation (`KNNImputer`)

Following the evaluation in `notebooks/imputation_experiment.ipynb`, missing property attributes are imputed using `sklearn.impute.KNNImputer(n_neighbors=5, weights="distance")`:

- **Schema (`src/api/endpoints.py`)**: All seven property fields (`bedrooms`, `bathrooms`, `sqft_living`, `sqft_lot`, `floors`, `sqft_above`, `sqft_basement`) are optional (`Optional[float] = None`, constrained to `>= 0`). `zipcode` remains required (`str`, 5–10 characters).
- **Startup Fitting (`src/utils/loader.py`)**: Because `/predict` scores single-record payloads, `KNNImputer` cannot be fitted on the incoming request row. Instead, `build_imputer()` fits `KNNImputer(n_neighbors=5, weights="distance")` once at application startup against the 21,613 historical records in `src/data/kc_house_data.csv` across the seven property features (~1.5 ms startup cost).
- **Inference Execution (`src/api/endpoints.py`)**: When all seven property fields are present in a request, imputation is bypassed and the request proceeds directly to demographic joining and scoring. When one or more property fields are `null` or omitted, `imputer.transform()` fills only the missing fields using distance-weighted averages from the 5 nearest historical properties before joining the 26 demographic features for `zipcode`. If all seven property fields are omitted (`{"zipcode": "98125"}`), `KNNImputer` falls back to historical feature means for that column set.

### 2. API Performance Improvements

Profiling the baseline `POST /predict` implementation across the 100 records in `src/data/future_unseen_examples.csv` showed a mean latency of **15.54 ms** per request, with over 90% of request time spent outside `model.predict()`:

| Baseline Operation per Request | Mean Time (ms) | Share of Request | Fix Applied |
| :--- | ---: | ---: | :--- |
| `print(input_data)` to stdout | 7.56 ms | 48.6% | Removed stdout DataFrame printing |
| `pickle.load("model/model.pkl")` (4.4 MB) | 5.08 ms | 32.7% | Preloaded once at startup via `get_resources()` |
| `pd.read_csv("data/zipcode_demographics.csv")` + filter | 1.49 ms | 9.6% | Pre-indexed in memory as `dict[str, dict[str, float]]` ($O(1)$ lookup) |
| `pd.DataFrame` creation + `pd.concat` + slice | 0.43 ms | 2.8% | Constructed single row directly in `model_features` order |
| `json.load("model/model_features.json")` | 0.06 ms | 0.4% | Preloaded once at startup |
| `model.predict(input_data)` | 1.11 ms | 7.1% | Unchanged (`KNeighborsRegressor` scoring) |

Additional concurrency and runtime fixes:
- Changed `async def predict` to synchronous `def predict` in `src/api/endpoints.py` so FastAPI executes CPU-bound `numpy`/`pandas`/`scikit-learn` work in its threadpool rather than blocking the main asyncio event loop.
- Removed `--reload` from `Dockerfile` `CMD`.

#### Measured Latency Before vs. After (100 Unseen Examples)

| Scenario | Mean (ms) | p50 (ms) | p95 (ms) | Prediction Parity |
| :--- | ---: | ---: | ---: | :--- |
| Baseline (complete inputs, `TestClient`) | 15.54 ms | 15.48 ms | 17.91 ms | Baseline reference |
| Updated (complete inputs, `TestClient`) | 2.53 ms | 2.46 ms | 3.58 ms | `0.0` max diff across 100 rows |
| Updated (complete inputs, live `uvicorn` HTTP) | 2.06 ms | 1.97 ms | 2.97 ms | `0.0` max diff across 100 rows |
| Updated (`bathrooms` & `sqft_lot` `null`, live HTTP) | 5.00 ms | 4.77 ms | 6.49 ms | 5.16% mean relative shift vs. complete |

### 3. Code Quality and Dependency Management

- **Error Handling**: Requests with an unknown `zipcode` previously concatenated an empty DataFrame (producing `NaN` demographic columns) and crashed inside `model.predict()` with an unhandled HTTP 500 `ValueError`. Unknown zipcodes now return HTTP `422 Unprocessable Content` with `"Zipcode '<zipcode>' not found in demographics data."`
- **Input Validation**: Replaced deprecated Pydantic v1 `.dict()` with `.model_dump()`, added `ge=0` constraints on numeric home features to reject negative square footage or room counts, and enforced `zipcode` length constraints.
- **Module Consolidation (`src/utils/loader.py`)**: Connected `src/utils/loader.py` to the API, fixed `get_demographics()` to read `zipcode` as `str` instead of `int64`, and anchored default file paths to `Path(__file__).resolve().parent.parent` so the application runs from either the repository root or `src/` without working-directory symlinks.
- **Dependencies (`requirements.txt`)**: Pinned `scikit-learn==1.7.2` and `numpy>=2.0.0,<3.0.0` to match the exact version metadata embedded in `src/model/model.pkl`, preventing `InconsistentVersionWarning` or pickle deserialization failures.

## Running the System

### Option 1: Docker

Build and start the API container:

```bash
docker build -t seattle-property-valuation-api .
docker run -d -p 8000:8000 --name housing-api seattle-property-valuation-api
```

Interactive OpenAPI documentation is available at `http://localhost:8000/docs`.

Stop and remove the container:

```bash
docker stop housing-api && docker rm housing-api
```

### Option 2: Local Python Environment

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-test.txt
.venv/bin/uvicorn src.main:app --host 0.0.0.0 --port 8000
```

## Example Requests

Complete request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "bedrooms": 3,
    "bathrooms": 2.5,
    "sqft_living": 2000,
    "sqft_lot": 5000,
    "floors": 2,
    "sqft_above": 1500,
    "sqft_basement": 500,
    "zipcode": "98125"
  }'
```

Request with missing fields (`null` or omitted):

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "bedrooms": 3,
    "bathrooms": null,
    "sqft_living": 2000,
    "sqft_lot": null,
    "floors": 2,
    "sqft_above": 1500,
    "sqft_basement": 500,
    "zipcode": "98125"
  }'
```

## Testing and Verification

### Verification Script (`scripts/verify_api.py`)

Sends all 100 records from `src/data/future_unseen_examples.csv` (both complete and with `bathrooms` and `sqft_lot` masked to `null`) to `/predict`, validates predictions, and prints latency percentiles. Connects to `http://localhost:8000` if running, or falls back to in-process `TestClient`:

```bash
.venv/bin/python3 scripts/verify_api.py
```

### Automated Test Suite

Run unit and integration tests via Docker:

```bash
make test-unit
make test-integration
make test-all
```

Or directly with `pytest`:

```bash
.venv/bin/pytest test/unit -v
```

## Reproducibility and data provenance

For the tested Linux/Python 3.11 environment, install the pinned dependency
snapshot and run the unit suite:

```bash
python -m pip install -r requirements-lock.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest test/unit -q
```

This verifies the local API and model-loading tests. The Docker integration
suite and historical latency measurements have not been independently
reproduced by this check. The repository does not yet document the source
licenses and redistribution permissions for all included housing and demographic
data, or a repository-wide code license; those should be established before
reuse or redistribution. Load the serialized model only from a trusted source.

Repository citation metadata is in [`CITATION.cff`](CITATION.cff).

## Production Deployment Architecture

In a production environment, the training and serving lifecycle separates offline artifact generation (model + fitted `KNNImputer` registered together as a single versioned pipeline artifact) from stateless horizontal API serving:

```mermaid
flowchart LR
    subgraph Offline["Offline Training & Artifact Pipeline"]
        Sales[("Historical Sales\n(Data Warehouse)")]
        DemoOffline[("Census Demographics\n(Feature Store)")]
        Train["Training & Evaluation Job\n(KNNImputer + RobustScaler + KNeighborsRegressor)"]
        Registry[("Model Registry\n(MLflow / S3)")]
        Sales --> Train
        DemoOffline --> Train
        Train -->|"Versioned Pipeline + Schema"| Registry
    end

    subgraph Online["Online Inference Service (ECS / EKS)"]
        ALB["Load Balancer / API Gateway"]
        API1["FastAPI Worker Replica 1\n(Preloaded Model + Imputer)"]
        API2["FastAPI Worker Replica N\n(Preloaded Model + Imputer)"]
        OnlineFS[("Low-Latency Demographic Cache\n(In-Memory / Redis)")]
        ALB --> API1
        ALB --> API2
        API1 --> OnlineFS
        API2 --> OnlineFS
    end

    subgraph Observability["Monitoring & Governance"]
        Logs["Structured Inference Logs\n(Missing-Field Rates, Latency)"]
        Drift["Data & Prediction Drift Monitor\n(Evidently / Prometheus)"]
        API1 -.-> Logs
        API2 -.-> Logs
        Logs --> Drift
        Drift -.->|"Retrain Trigger"| Train
    end

    Registry -->|"Immutable Image / Startup Pull"| API1
    Registry -->|"Immutable Image / Startup Pull"| API2
```
