"""Tests for the prediction API."""

import json
from collections.abc import Iterator
from typing import Any, Literal, cast, get_args, get_origin

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from mlflow.data.pandas_dataset import from_pandas

from churnguard.api.main import create_app
from churnguard.api.schemas import EXAMPLE_REQUEST, CustomerFeatures
from churnguard.config import MlflowSettings, Params, TrainParams, load_settings
from churnguard.data.columns import TARGET_COLUMN
from churnguard.data.contracts import ALLOWED_VALUES
from churnguard.exceptions import ModelNotFoundError
from churnguard.features.build_features import FEATURE_COLUMNS
from churnguard.models.predict import ServingModel, predict_proba_serving
from churnguard.models.register import register_model
from churnguard.models.train import train_and_track


@pytest.fixture
def client(
    processed_split: tuple[pd.DataFrame, pd.DataFrame],
    fast_train_params: TrainParams,
    mlflow_settings: MlflowSettings,
    params: Params,
) -> Iterator[TestClient]:
    """An API client backed by a real champion model in a throw-away registry."""
    train, _ = processed_split
    dataset = from_pandas(train, targets=TARGET_COLUMN, name="processed_train")
    result = train_and_track(
        train[list(FEATURE_COLUMNS)], train[TARGET_COLUMN], fast_train_params, 0, dataset, {}
    )
    register_model(
        result.best.run_id,
        result.best.model_uri,
        {"roc_auc": 0.9, "recall": 0.8},
        mlflow_settings,
        params.register_,
    )
    settings = load_settings("dev").model_copy(update={"mlflow": mlflow_settings})
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture
def client_without_model() -> Iterator[TestClient]:
    """An API client whose model failed to load at startup."""

    def failing_loader(_: MlflowSettings) -> ServingModel:
        raise ModelNotFoundError("registry is empty")

    with TestClient(create_app(load_settings("dev"), failing_loader)) as test_client:
        yield test_client


def test_health_with_model_returns_ok_and_version(client: TestClient) -> None:
    """A loaded model makes the service healthy."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_version": "1"}


def test_predict_example_request_returns_probability(client: TestClient) -> None:
    """The six-field example request is scored."""
    response = client.post("/predict", json=EXAMPLE_REQUEST)

    body = response.json()
    assert response.status_code == 200
    assert 0 <= body["churn_probability"] <= 1
    assert body["will_churn"] == (body["churn_probability"] >= 0.5)
    assert body["model_version"] == "1"


def test_predict_full_customer_record_is_accepted(
    client: TestClient, clean_customers: pd.DataFrame
) -> None:
    """A request with every dataset field is scored."""
    row = clean_customers.drop(columns=["customerID", TARGET_COLUMN]).iloc[[0]]
    payload = json.loads(row.to_json(orient="records"))[0]

    response = client.post("/predict", json=payload)

    assert response.status_code == 200


@pytest.mark.parametrize(
    "bad_fields",
    [
        {"Contract": "Three year"},
        {"tenure": -1},
        {"tenure": 100},
        {"MonthlyCharges": 0},
        {"tenure": "two"},
        {"favourite_colour": "blue"},
    ],
)
def test_predict_invalid_input_returns_422(client: TestClient, bad_fields: dict[str, Any]) -> None:
    """Unknown categories, out-of-range numbers, wrong types and extra fields are rejected."""
    response = client.post("/predict", json={**EXAMPLE_REQUEST, **bad_fields})

    assert response.status_code == 422


def test_predict_missing_required_field_returns_422(client: TestClient) -> None:
    """tenure, MonthlyCharges and Contract are required."""
    payload = {key: value for key, value in EXAMPLE_REQUEST.items() if key != "Contract"}

    assert client.post("/predict", json=payload).status_code == 422


def test_health_without_model_returns_503(client_without_model: TestClient) -> None:
    """A service that could not load its model reports itself unavailable."""
    response = client_without_model.get("/health")

    assert response.status_code == 503
    assert response.json()["status"] == "unavailable"


def test_predict_without_model_returns_503(client_without_model: TestClient) -> None:
    """Predictions are refused, not guessed, when no model is loaded."""
    response = client_without_model.post("/predict", json=EXAMPLE_REQUEST)

    assert response.status_code == 503


def test_train_serve_api_request_gives_same_probability_as_batch_scoring(
    client: TestClient, clean_customers: pd.DataFrame
) -> None:
    """Scoring a customer through the API matches scoring the same row as a batch.

    Training and evaluation score whole data frames. The API instead builds a
    one-row frame from the validated request model (``CustomerFeatures``). If the
    request model dropped, renamed or re-typed a field, the two paths would
    disagree: that is train/serve skew. Rows include ``tenure == 0``, whose
    blank ``TotalCharges`` must be handled the same way on both paths.
    """
    rows = clean_customers.drop(columns=["customerID", TARGET_COLUMN])
    rows = pd.concat([rows[rows["tenure"] == 0].head(2), rows.head(20)])
    serving: ServingModel = cast(FastAPI, client.app).state.serving
    batch_probabilities = predict_proba_serving(serving, rows)

    api_probabilities = []
    for payload in json.loads(rows.to_json(orient="records")):
        # What the API does with a request body, step by step.
        request_model = CustomerFeatures.model_validate(payload)
        assert set(request_model.to_record()) <= set(rows.columns)
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        api_probabilities.append(response.json()["churn_probability"])

    # The API rounds to 4 decimals, so compare to that precision.
    assert api_probabilities == pytest.approx(batch_probabilities.round(4), abs=1e-4)


def test_request_model_keeps_every_model_input_column(clean_customers: pd.DataFrame) -> None:
    """No model input is silently lost between a request body and the data frame."""
    row = clean_customers.drop(columns=["customerID", TARGET_COLUMN]).dropna(axis=1).iloc[[0]]
    payload = json.loads(row.to_json(orient="records"))[0]

    record = CustomerFeatures.model_validate(payload).to_record()

    assert record == pytest.approx(payload)


def test_schema_allowed_values_match_data_contract() -> None:
    """The API accepts exactly the categories the data contract allows."""
    fields_by_column = {
        (field.alias or name): field for name, field in CustomerFeatures.model_fields.items()
    }
    for column, allowed in ALLOWED_VALUES.items():
        if column == TARGET_COLUMN:
            continue
        annotation = fields_by_column[column].annotation
        literal = annotation if get_origin(annotation) is Literal else get_args(annotation)[0]
        assert set(get_args(literal)) == set(allowed), column
