"""Put a small champion model into an empty MLflow registry for the smoke test.

CI has no access to the real data or to the team's MLflow server, but the
container needs ``models:/churnguard@champion`` to start. This script trains
a quick model on synthetic customers with the project's own training code
(same features, same pipeline, same signature and threshold metadata), logs it
to the MLflow server named in the settings, and gives it the champion alias.

The model is only good enough to prove the container works; it is never used
for real predictions.

Run with the target server set, e.g.::

    CHURNGUARD_MLFLOW__TRACKING_URI=http://127.0.0.1:5000 \
        python -m tests.smoke.seed_registry
"""

import logging
from typing import Final

import mlflow
from mlflow.data.pandas_dataset import from_pandas

from churnguard.config import load_params, load_settings
from churnguard.data.columns import TARGET_COLUMN
from churnguard.data.ingest import clean_raw_data
from churnguard.features.build_features import FEATURE_COLUMNS, split_and_featurize
from churnguard.logging_utils import configure_logging
from churnguard.models.tracking import configure_mlflow
from churnguard.models.train import train_and_track
from tests.conftest import make_raw_customers

logger = logging.getLogger(__name__)

SYNTHETIC_ROWS: Final = 1000
SEED: Final = 0
SMOKE_MODEL: Final = "logistic_regression"


def seed_champion() -> str:
    """Train a small model, register it and point the champion alias at it.

    Returns:
        The registered model version.
    """
    settings = load_settings()
    params = load_params()
    configure_logging(settings.log_level)
    configure_mlflow(settings.mlflow)

    customers = clean_raw_data(make_raw_customers(n_rows=SYNTHETIC_ROWS, seed=SEED))
    train, _ = split_and_featurize(customers, params.split, random_seed=SEED)
    train_params = params.train.model_copy(
        update={"cv_folds": 2, "models": {SMOKE_MODEL: params.train.models[SMOKE_MODEL]}}
    )
    dataset = from_pandas(train, source="synthetic", targets=TARGET_COLUMN, name="smoke_train")
    result = train_and_track(
        train[list(FEATURE_COLUMNS)],
        train[TARGET_COLUMN],
        train_params,
        SEED,
        dataset,
        tags={"run_type": "smoke-test"},
    )

    name = settings.mlflow.registered_model_name
    version = mlflow.register_model(result.best.model_uri, name).version
    mlflow.MlflowClient().set_registered_model_alias(name, settings.mlflow.champion_alias, version)
    logger.info("Registered %s version %s as %s", name, version, settings.mlflow.champion_alias)
    return str(version)


if __name__ == "__main__":
    seed_champion()
