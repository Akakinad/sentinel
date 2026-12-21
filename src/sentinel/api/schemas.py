"""Request and response shapes for the API."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from sentinel.agent.schema import RiskReport
from sentinel.features.pipeline import CATEGORIES


class Transaction(BaseModel):
    """An incoming card transaction, validated before it reaches the model."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "trans_num": "demo-0001",
                "cc_num": 2703186189652095,
                "trans_date_trans_time": "2020-07-02T23:14:00",
                "amt": 390.0,
                "category": "shopping_net",
                "merchant": "fraud_Kilback LLC",
                "city_pop": 3495,
                "lat": 36.0788,
                "long": -81.1781,
                "merch_lat": 36.5,
                "merch_long": -81.6,
            }
        }
    )

    trans_num: str = Field(min_length=1, max_length=64)
    cc_num: int = Field(gt=0)
    trans_date_trans_time: datetime
    amt: float = Field(gt=0, le=100_000)
    category: str
    merchant: str = Field(max_length=200)
    city_pop: int = Field(ge=0)
    lat: float = Field(ge=-90, le=90)
    long: float = Field(ge=-180, le=180)
    merch_lat: float = Field(ge=-90, le=90)
    merch_long: float = Field(ge=-180, le=180)

    @field_validator("category")
    @classmethod
    def known_category(cls, value: str) -> str:
        """Only the categories the model was trained on."""
        if value not in CATEGORIES:
            raise ValueError(f"unknown category, expected one of {CATEGORIES}")
        return value


class FeatureContribution(BaseModel):
    """How much one feature pushed this score: + toward fraud, - away (log-odds)."""

    feature: str
    value: float | int | str | None = None
    shap: float


class Explanation(BaseModel):
    """SHAP values: the base value plus every feature's push add up to the raw score."""

    base_value: float
    top: list[FeatureContribution]


class ScoreResponse(BaseModel):
    """The model's verdict, plus the agent's report for the investigate band."""

    trans_num: str
    score: float
    zone: str
    rule: str | None = None
    features: dict
    explanation: Explanation | None = None
    report: RiskReport | None = None
    investigation_error: str | None = None


class Decision(BaseModel):
    """One stored decision, as recorded by the replay."""

    trans_num: str
    cc_num: int
    trans_date_trans_time: str
    amt: float
    score: float
    zone: str
    scored_at: str
    rule: str | None = None
    investigated: bool = False
