from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from model import price_model


app = FastAPI(
    title="Smart Used Phone Price Estimator API",
    description=(
        "A demo API for phone resale estimation. Its bundled dataset is synthetic "
        "and must not be treated as real market pricing."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    brand: Literal["Apple", "Samsung", "OnePlus", "Xiaomi", "Vivo", "Oppo", "Realme"]
    model: str = Field(min_length=1, max_length=60)
    age: float = Field(ge=0, le=20)
    storage: Literal[64, 128, 256, 512]
    battery_health: float = Field(ge=0, le=100)
    condition: Literal["Excellent", "Good", "Average", "Poor"]


prediction_history: list[dict[str, object]] = []
HISTORY_LIMIT = 100


def demo_metadata() -> dict[str, object]:
    return {
        "is_demo_data": bool(price_model.is_demo_data),
        "data_source": price_model.data_source,
        "notice": (
            "Demo estimate trained on synthetic sample data; "
            "not a real-market valuation."
        ),
    }


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "Phone price estimator API is running.",
        "docs": "/docs",
    }


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", **demo_metadata()}


@app.post("/predict")
def predict_phone_price(phone: PredictionRequest) -> dict[str, object]:
    prices = price_model.predict(phone.age, phone.storage)
    result: dict[str, object] = {
        "id": str(uuid4()),
        **phone.model_dump(),
        **prices,
        "created_at": datetime.now(timezone.utc).isoformat(),
        **demo_metadata(),
    }
    prediction_history.append(result)
    del prediction_history[:-HISTORY_LIMIT]
    return result


@app.get("/compare")
def compare_algorithms() -> dict[str, object]:
    return {
        **price_model.compare(),
        "evaluation": "training dataset",
        **demo_metadata(),
    }


@app.get("/analytics")
def fetch_analytics() -> dict[str, object]:
    return {**price_model.analytics(), **demo_metadata()}


@app.get("/history")
def fetch_prediction_history() -> dict[str, object]:
    return {
        "history": list(reversed(prediction_history)),
        "persistence": "in-memory; cleared when the API process restarts",
        **demo_metadata(),
    }
