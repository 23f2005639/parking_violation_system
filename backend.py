from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import datetime

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# PyTorch architecture
class SpatioTemporalNet(nn.Module):
    def __init__(self, num_grids, embedding_dim=32, temporal_features=7, hidden_dim=128):
        super(SpatioTemporalNet, self).__init__()
        self.grid_embedding = nn.Embedding(num_embeddings=num_grids, embedding_dim=embedding_dim, max_norm=1.0)
        self.temporal_net = nn.Sequential(
            nn.Linear(temporal_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(), 
            nn.Dropout(0.3) 
        )
        fusion_input_dim = embedding_dim + hidden_dim
        self.fusion_net = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus() 
        )

    def forward(self, grid_idx, time_features):
        spatial_emb = self.grid_embedding(grid_idx)
        time_emb = self.temporal_net(time_features)
        combined = torch.cat([spatial_emb, time_emb], dim=1)
        return self.fusion_net(combined)

# Load model and grid metadata
try:
    grids_df = pd.read_csv('grid_metadata.csv')
    NUM_GRIDS = len(grids_df)
    model = SpatioTemporalNet(num_grids=NUM_GRIDS, temporal_features=7)
    model.load_state_dict(torch.load('best_model.pth', map_location='cpu'))
    model.eval()
    print("Model loaded successfully")
except Exception as e:
    print(f"Error loading model: {e}")
    grids_df = pd.DataFrame()
    model = None

class PredictionRequest(BaseModel):
    date_str: str  # YYYY-MM-DD
    hour: int

@app.post("/predict")
def predict_hotspots(req: PredictionRequest):
    if grids_df.empty or model is None:
        return {"error": "Model not loaded"}

    target_date = datetime.datetime.strptime(req.date_str, "%Y-%m-%d").date()
    target_hour = req.hour
    
    is_rush_hour = (8 <= target_hour <= 11) or (17 <= target_hour <= 20)
    day_of_week = target_date.weekday()
    is_weekend = 1 if day_of_week in [5, 6] else 0
    hour_sin = np.sin(2 * np.pi * target_hour / 24)
    hour_cos = np.cos(2 * np.pi * target_hour / 24)
    
    grid_indices = torch.tensor(grids_df['grid_idx'].values, dtype=torch.long)
    time_features = torch.zeros((NUM_GRIDS, 7), dtype=torch.float32)
    time_features[:, 0] = hour_sin
    time_features[:, 1] = hour_cos
    time_features[:, 2] = (day_of_week - 3.0) / 2.0
    time_features[:, 3] = is_weekend
    time_features[:, 4] = 0.0
    time_features[:, 5] = 0.0
    
    mean_val = grids_df['grid_historical_mean'].mean()
    std_val = grids_df['grid_historical_mean'].std()
    time_features[:, 6] = torch.tensor(((grids_df['grid_historical_mean'] - mean_val) / std_val).values, dtype=torch.float32)
    
    with torch.no_grad():
        preds = model(grid_indices, time_features).squeeze().numpy()
        
    multiplier = 3.0 if is_rush_hour else 1.0
    impact_scores = preds * multiplier

    # Return results for all grids
    response_data = []
    for i in range(NUM_GRIDS):
        response_data.append({
            "lat": float(grids_df.iloc[i]['lat_grid']),
            "lng": float(grids_df.iloc[i]['lon_grid']),
            "violations": float(preds[i]),
            "impact": float(impact_scores[i])
        })
        
    return {"status": "Rush Hour" if is_rush_hour else "Normal", "data": response_data}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
