from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from parking_core import PEAK_HOURS, load_predictor

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# best_model.pth and serving_state.npz come from 3_pytorch_training_pipeline.py
predict, next_day = load_predictor()
print(f"Model loaded; exact forecasts for {next_day.date()}, later dates reuse the latest 28 days")


class PredictionRequest(BaseModel):
    date_str: str  # YYYY-MM-DD
    hour: int = Field(ge=0, le=23)


@app.post("/predict")
def predict_hotspots(req: PredictionRequest):
    try:
        zones, preds = predict(req.date_str, req.hour)
    except ValueError:
        raise HTTPException(status_code=422, detail="date_str must be YYYY-MM-DD")

    is_rush_hour = req.hour in PEAK_HOURS
    multiplier = 3.0 if is_rush_hour else 1.0  # hand-set congestion weight, not learned
    data = [{"lat": float(lat), "lng": float(lon), "violations": float(p), "impact": float(p * multiplier)}
            for lat, lon, p in zip(zones['lat'], zones['lon'], preds)]
    return {"status": "Rush Hour" if is_rush_hour else "Normal", "data": data}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
