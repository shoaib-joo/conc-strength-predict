"""REST API serving the trained models.

    uvicorn app.api:app --reload

Interactive docs at http://127.0.0.1:8000/docs
"""

from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from concrete_strength import __version__
from concrete_strength.registry import DATASETS, available_models, load_bundle

app = FastAPI(
    title="Concrete Compressive Strength API",
    description="Predict compressive strength (MPa) of a concrete mix, "
                "with a split-conformal prediction interval.",
    version=__version__,
)


class PredictRequest(BaseModel):
    instances: list[dict[str, Any]] = Field(
        min_length=1,
        description="One object per mix, keyed by feature name (see GET /models/{dataset}).",
        examples=[[{
            "cement": 540, "slag": 0, "fly_ash": 0, "water": 162, "superplasticizer": 2.5,
            "coarse_agg": 1040, "fine_agg": 676, "age": 28,
        }]],
    )


class Prediction(BaseModel):
    strength_mpa: float
    lower_mpa: float
    upper_mpa: float


class PredictResponse(BaseModel):
    dataset: str
    model: str
    interval_coverage: float
    predictions: list[Prediction]


@lru_cache
def _bundle(dataset: str):
    return load_bundle(dataset)


def get_bundle(dataset: str):
    if dataset not in DATASETS:
        raise HTTPException(404, f"Unknown dataset '{dataset}'. Choose from {list(DATASETS)}.")
    try:
        return _bundle(dataset)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")

@app.get("/health")
def health():
    return {"status": "ok", "models": available_models()}


@app.get("/models/{dataset}")
def model_card(dataset: str):
    """Feature schema, hyperparameters and evaluation metrics of the served model."""
    return get_bundle(dataset).card


@app.post("/predict/{dataset}", response_model=PredictResponse)
def predict(dataset: str, request: PredictRequest):
    bundle = get_bundle(dataset)
    try:
        result = bundle.predict(request.instances)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return PredictResponse(
        dataset=dataset,
        model=bundle.card["model"],
        interval_coverage=bundle.card["conformal"]["coverage_target"],
        predictions=[
            Prediction(strength_mpa=row.prediction, lower_mpa=row.lower, upper_mpa=row.upper)
            for row in result.itertuples()
        ],
    )
