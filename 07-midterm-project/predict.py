from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field


MODEL_PATH = Path(os.getenv("MODEL_PATH", Path(__file__).with_name("pipeline.bin")))
DEFAULTS_PATH = Path(os.getenv("DEFAULTS_PATH", MODEL_PATH.with_name("feature_defaults.json")))

with MODEL_PATH.open("rb") as model_file:
    model = pickle.load(model_file)

DEFAULTS: dict[str, float] = json.loads(DEFAULTS_PATH.read_text(encoding="utf-8"))
MODEL_SHA256 = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
FEATURE_DEFAULTS_SHA256 = hashlib.sha256(DEFAULTS_PATH.read_bytes()).hexdigest()

FEATURES: tuple[str, ...] = (
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
)

app = FastAPI(title="Red Wine Quality Prediction API for ML Zoomcamp 2026 Midterm project")


class WineSample(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    fixed_acidity: float | None = Field(default=None, alias="fixed acidity")
    volatile_acidity: float | None = Field(default=None, alias="volatile acidity")
    citric_acid: float | None = Field(default=None, alias="citric acid")
    residual_sugar: float | None = Field(default=None, alias="residual sugar")
    chlorides: float | None = None
    free_sulfur_dioxide: float | None = Field(default=None, alias="free sulfur dioxide")
    total_sulfur_dioxide: float | None = Field(default=None, alias="total sulfur dioxide")
    density: float | None = None
    pH: float | None = None
    sulphates: float | None = None
    alcohol: float | None = None


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_sha256": MODEL_SHA256,
        "feature_defaults_sha256": FEATURE_DEFAULTS_SHA256,
    }


@app.post("/predict")
def predict(wine: WineSample) -> dict[str, Any]:
    raw_data = wine.model_dump(by_alias=True)
    row = [
        float(raw_data[f]) if raw_data[f] is not None else DEFAULTS[f]
        for f in FEATURES
    ]
    probability = float(model.predict_proba([row])[0, 1])
    return {
        "high_quality_probability": round(probability, 6),
        "high_quality": probability >= 0.5,
    }
