"""Smoke tests: call the running container's API over HTTP.

These prove the built image actually works: the server starts, loads the
champion model, and answers ``/health`` and ``/predict`` correctly.

They need a running container, so they are skipped unless
``CHURNGUARD_SMOKE_URL`` is set (CI sets it after starting the container)::

    CHURNGUARD_SMOKE_URL=http://127.0.0.1:8000 pytest tests/smoke --no-cov
"""

import os
from collections.abc import Iterator
from typing import Any, Final

import httpx
import pytest

from churnguard.api.schemas import EXAMPLE_REQUEST

SMOKE_URL_VARIABLE: Final = "CHURNGUARD_SMOKE_URL"
REQUEST_TIMEOUT_SECONDS: Final = 30.0

# A customer the model should see as much less likely to leave than the
# example request: long tenure, two-year contract, low bill.
LOYAL_CUSTOMER: Final[dict[str, Any]] = {
    "tenure": 60,
    "Contract": "Two year",
    "MonthlyCharges": 25.0,
}

pytestmark = pytest.mark.skipif(
    not os.environ.get(SMOKE_URL_VARIABLE),
    reason=f"{SMOKE_URL_VARIABLE} not set; smoke tests need a running container",
)


@pytest.fixture(scope="module")
def client() -> Iterator[httpx.Client]:
    """HTTP client pointed at the running container."""
    with httpx.Client(
        base_url=os.environ[SMOKE_URL_VARIABLE], timeout=REQUEST_TIMEOUT_SECONDS
    ) as http_client:
        yield http_client


def test_health_reports_loaded_model(client: httpx.Client) -> None:
    """GET /health answers 200 "ok" with the champion's version once the model loaded."""
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_version"]


def test_predict_returns_valid_probability(client: httpx.Client) -> None:
    """POST /predict with valid details answers 200 with a 0-1 probability and a decision."""
    response = client.post("/predict", json=EXAMPLE_REQUEST)

    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert isinstance(body["will_churn"], bool)
    assert body["model_version"]


def test_risky_customer_scores_higher_than_loyal_one(client: httpx.Client) -> None:
    """The model behaves sensibly: a new month-to-month customer is riskier than a loyal one."""
    risky = client.post("/predict", json=EXAMPLE_REQUEST).json()
    loyal = client.post("/predict", json=LOYAL_CUSTOMER).json()

    assert risky["churn_probability"] > loyal["churn_probability"]


def test_invalid_input_is_rejected(client: httpx.Client) -> None:
    """POST /predict with out-of-range or unknown values answers 422 before any model code runs."""
    response = client.post("/predict", json={"tenure": 500, "Contract": "Weekly"})

    assert response.status_code == 422
