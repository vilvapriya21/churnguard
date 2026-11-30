"""Request and response models for the prediction API.

The request model is the API's first line of defence: FastAPI rejects a
request with a ``422`` response before any model code runs if a field has the
wrong type, an out-of-range number, a category the model has never seen, or an
unknown field name. The model signature in MLflow is the second check.

Field names are snake_case in Python and use the dataset's column names in
JSON (``"MonthlyCharges"``, ``"Contract"``, ...) through aliases, so clients
send the same names as the CSV. Only ``tenure``, ``MonthlyCharges`` and
``Contract`` are required; any other field left out is filled by the model's
fitted imputers.

The allowed category values must stay identical to the data contract in
``churnguard.data.contracts``; a unit test enforces this.

Exported API:
    CustomerFeatures: Body of ``POST /predict``.
    PredictionResponse: Body returned by ``POST /predict``.
    HealthResponse: Body returned by ``GET /health``.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from churnguard.data.columns import MAX_TENURE_MONTHS

YesNo = Literal["Yes", "No"]
InternetAddon = Literal["Yes", "No", "No internet service"]

EXAMPLE_REQUEST: dict[str, Any] = {
    "tenure": 2,
    "Contract": "Month-to-month",
    "MonthlyCharges": 85.5,
    "TotalCharges": 171.0,
    "InternetService": "Fiber optic",
    "PaymentMethod": "Electronic check",
}


class CustomerFeatures(BaseModel):
    """Details of one customer to score."""

    model_config = ConfigDict(
        extra="forbid",
        populate_by_name=True,
        json_schema_extra={"examples": [EXAMPLE_REQUEST]},
    )

    tenure: int = Field(ge=0, le=MAX_TENURE_MONTHS, description="Months as a customer")
    monthly_charges: float = Field(alias="MonthlyCharges", gt=0, description="Current bill")
    contract: Literal["Month-to-month", "One year", "Two year"] = Field(alias="Contract")

    total_charges: float | None = Field(default=None, alias="TotalCharges", ge=0)
    gender: Literal["Female", "Male"] | None = None
    senior_citizen: Literal[0, 1] | None = Field(default=None, alias="SeniorCitizen")
    partner: YesNo | None = Field(default=None, alias="Partner")
    dependents: YesNo | None = Field(default=None, alias="Dependents")
    phone_service: YesNo | None = Field(default=None, alias="PhoneService")
    multiple_lines: Literal["Yes", "No", "No phone service"] | None = Field(
        default=None, alias="MultipleLines"
    )
    internet_service: Literal["DSL", "Fiber optic", "No"] | None = Field(
        default=None, alias="InternetService"
    )
    online_security: InternetAddon | None = Field(default=None, alias="OnlineSecurity")
    online_backup: InternetAddon | None = Field(default=None, alias="OnlineBackup")
    device_protection: InternetAddon | None = Field(default=None, alias="DeviceProtection")
    tech_support: InternetAddon | None = Field(default=None, alias="TechSupport")
    streaming_tv: InternetAddon | None = Field(default=None, alias="StreamingTV")
    streaming_movies: InternetAddon | None = Field(default=None, alias="StreamingMovies")
    paperless_billing: YesNo | None = Field(default=None, alias="PaperlessBilling")
    payment_method: (
        Literal[
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ]
        | None
    ) = Field(default=None, alias="PaymentMethod")

    def to_record(self) -> dict[str, Any]:
        """Return the fields under the dataset's column names.

        Returns:
            Only the fields the client sent, keyed by dataset column name,
            ready to become one row of a data frame.
        """
        return self.model_dump(by_alias=True, exclude_none=True)


class PredictionResponse(BaseModel):
    """Churn prediction for one customer."""

    churn_probability: float = Field(ge=0, le=1, description="Probability of churn")
    will_churn: bool = Field(description="True if the probability reaches the threshold")
    model_version: str = Field(description="Registry version that made the prediction")


class HealthResponse(BaseModel):
    """Service health."""

    status: Literal["ok", "unavailable"]
    model_version: str | None = None
