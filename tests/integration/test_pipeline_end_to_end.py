"""Integration test: every pipeline stage in order, then serve the result.

Unit tests check one function at a time. This test checks that the stages fit
together: the files each stage writes are the files the next stage reads, the
model the train stage picks is the one the evaluate stage scores, and the
version the register stage promotes is the one the API serves.

It runs the same ``run_*`` functions as ``dvc repro`` on small synthetic
customers and a throw-away MLflow store, so it needs no data download and no
running MLflow server.
"""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from churnguard.api.main import create_app
from churnguard.api.schemas import EXAMPLE_REQUEST
from churnguard.config import MlflowSettings, Params, RegisterParams, TrainParams, load_settings
from churnguard.data.ingest import run_ingest
from churnguard.data.validate import run_validate
from churnguard.features.build_features import run_featurize
from churnguard.models.evaluate import run_evaluate
from churnguard.models.register import run_register
from churnguard.models.train import run_train
from tests.conftest import make_raw_customers

pytestmark = pytest.mark.integration

# This test checks the wiring between stages, not model quality, so the bar is
# low enough that a small synthetic dataset always clears it.
EASY_BAR = RegisterParams(min_roc_auc=0.5, min_recall=0.1)


def test_pipeline_stages_hand_over_to_each_other_and_the_api_serves_the_champion(
    tmp_path: Path,
    params: Params,
    fast_train_params: TrainParams,
    mlflow_settings: MlflowSettings,
) -> None:
    """Raw CSV in, champion model out, and the API answers with that version."""
    # PSI (the drift check) is noisy on tiny samples, so use a realistic size.
    raw_csv = tmp_path / "raw.csv"
    make_raw_customers(n_rows=3000).to_csv(raw_csv, index=False)
    interim, processed, reports = tmp_path / "interim", tmp_path / "processed", tmp_path / "reports"
    seed = params.base.random_seed

    # ingest -> validate -> featurize
    run_ingest(
        raw_csv, interim / "train.csv", interim / "scoring.csv", "unused", params.ingest, seed
    )
    run_validate(
        interim / "train.csv",
        interim / "scoring.csv",
        reports / "data_quality.json",
        params.validate_,
    )
    run_featurize(
        interim / "train.csv", processed / "train.csv", processed / "test.csv", params.split, seed
    )

    # train -> evaluate (the evaluate stage logs its scores onto the train stage's run)
    model_path = tmp_path / "models" / "model.joblib"
    summary_path = reports / "train_summary.json"
    run_train(processed / "train.csv", model_path, summary_path, fast_train_params, seed, {})
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    run_evaluate(
        model_path,
        processed / "test.csv",
        reports / "metrics.json",
        reports / "figures",
        fast_train_params.decision_threshold,
        run_id=summary["best_run_id"],
    )

    # register: the first model that clears the bar becomes champion
    decision = run_register(
        summary_path,
        reports / "metrics.json",
        reports / "registration.json",
        mlflow_settings,
        EASY_BAR,
    )
    assert decision.promoted_to_champion
    assert json.loads((reports / "registration.json").read_text())["champion_version"] == "1"

    # serve: the API loads whatever holds the champion alias
    settings = load_settings("dev").model_copy(update={"mlflow": mlflow_settings})
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").json() == {"status": "ok", "model_version": "1"}
        response = client.post("/predict", json=EXAMPLE_REQUEST)

    assert response.status_code == 200
    assert response.json()["model_version"] == decision.champion_version
