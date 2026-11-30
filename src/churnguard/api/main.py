"""FastAPI prediction service.

Endpoints:

* ``GET /health``: ``200 {"status": "ok"}`` when a model is loaded, otherwise
  ``503 {"status": "unavailable"}``. Used by the Docker ``HEALTHCHECK``.
* ``POST /predict``: takes one customer's details and returns the churn
  probability, the yes/no decision and the model version that answered.

The champion model (``models:/churnguard@champion``) is loaded once at
startup, not on every request. The MLflow address comes from settings, so in
Docker it is passed as ``CHURNGUARD_MLFLOW__TRACKING_URI`` when the container
starts; nothing environment-specific is baked into the image.

If the model cannot be loaded at startup, the service still starts and reports
itself unhealthy, so the problem is visible in ``/health`` and the logs instead
of as a crash loop.

Run locally with ``uvicorn churnguard.api.main:app``.

Exported API:
    create_app: Build the FastAPI application.
    app: The application used by uvicorn.
"""

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from mlflow.exceptions import MlflowException

from churnguard import __version__
from churnguard.api.schemas import CustomerFeatures, HealthResponse, PredictionResponse
from churnguard.config import MlflowSettings, Settings, load_settings
from churnguard.exceptions import ModelNotFoundError
from churnguard.logging_utils import configure_logging
from churnguard.models.predict import ServingModel, load_champion, predict_proba_serving

logger = logging.getLogger(__name__)

ModelLoader = Callable[[MlflowSettings], ServingModel]


def create_app(
    settings: Settings | None = None, model_loader: ModelLoader = load_champion
) -> FastAPI:
    """Build the FastAPI application.

    Args:
        settings: Settings to use; loaded from ``APP_ENV`` and the environment
            if not given.
        model_loader: Function that loads the serving model. Tests can pass a
            different one.

    Returns:
        The configured application.
    """
    resolved_settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        """Load the model once when the service starts."""
        configure_logging(resolved_settings.log_level)
        application.state.serving = None
        try:
            application.state.serving = model_loader(resolved_settings.mlflow)
        except ModelNotFoundError as error:
            logger.error("Starting without a model: %s", error)
        yield

    application = FastAPI(
        title="ChurnGuard",
        description="Predicts the probability that a telecom customer will churn.",
        version=__version__,
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse | JSONResponse:
        """Report whether the service can make predictions."""
        serving: ServingModel | None = request.app.state.serving
        if serving is None:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=HealthResponse(status="unavailable").model_dump(),
            )
        return HealthResponse(status="ok", model_version=serving.version)

    @application.post("/predict", response_model=PredictionResponse)
    def predict(
        customer: CustomerFeatures,
        serving: Annotated[ServingModel, Depends(_get_serving)],
    ) -> PredictionResponse:
        """Return the churn probability for one customer."""
        try:
            probability = float(
                predict_proba_serving(serving, pd.DataFrame([customer.to_record()]))[0]
            )
        except MlflowException as error:
            # The model signature rejected the input. Log details, return a
            # generic message so internals are not exposed to clients.
            logger.warning("Input rejected by model signature: %s", error)
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Input does not match the model's expected schema.",
            ) from error
        return PredictionResponse(
            churn_probability=round(probability, 4),
            will_churn=probability >= serving.threshold,
            model_version=serving.version,
        )

    return application


def _get_serving(request: Request) -> ServingModel:
    """Provide the loaded model to an endpoint, or answer 503 if there is none.

    Args:
        request: The incoming request, used to reach the application state.

    Returns:
        The loaded serving model.

    Raises:
        HTTPException: 503 if no model was loaded at startup.
    """
    serving: ServingModel | None = request.app.state.serving
    if serving is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded; check /health and the service logs.",
        )
    return serving


app = create_app()
