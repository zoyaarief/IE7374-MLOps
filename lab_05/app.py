from contextlib import asynccontextmanager
from typing import Annotated

import joblib
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from model import FEATURE_NAMES, MODEL_PATH

Measurement = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class WineMeasurements(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{"alcohol": 14.23, "flavanoids": 3.06, "proline": 1065}]
        }
    )

    alcohol: Measurement
    flavanoids: Measurement
    proline: Measurement


class WinePrediction(BaseModel):
    wine_class: int


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.classifier = joblib.load(MODEL_PATH)
    except FileNotFoundError as error:
        raise RuntimeError("Run python train.py before starting the API.") from error
    yield


app = FastAPI(title="Wine Classification API", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ready"}


@app.post("/predict")
def predict(measurements: WineMeasurements, request: Request) -> WinePrediction:
    values = measurements.model_dump()
    features = [values[name] for name in FEATURE_NAMES]
    prediction = request.app.state.classifier.predict([features])[0]
    return WinePrediction(wine_class=int(prediction))
