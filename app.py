import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import folium
from streamlit_folium import st_folium
import datetime

# --- 1. SOTA PyTorch Architecture Definition ---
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

# --- 2. App Setup & Data Loading ---
st.set_page_config(page_title="AI Parking Enforcement", page_icon="🚓", layout="wide")
st.title("🚓 AI-Driven Parking Intelligence & Proactive Enforcement")

@st.cache_data
def load_metadata():
    try:
        return pd.read_csv('grid_metadata.csv')
    except:
        return pd.DataFrame()

@st.cache_resource
def load_model(num_grids):
    model = SpatioTemporalNet(num_grids=num_grids, temporal_features=7)
    try:
        model.load_state_dict(torch.load('best_model.pth', map_location='cpu'))
        model.eval()
        return model
    except:
        return model

grids_df = load_metadata()
NUM_GRIDS = len(grids_df) if not grids_df.empty else 5000
model = load_model(NUM_GRIDS)

# --- 3. UI Layout ---
tab1, tab2, tab3 = st.tabs(["🗺️ Proactive Heatmap", "📋 Enforcement Priority", "🧠 AI Architecture"])

# --- TAB 1: Heatmap ---
with tab1:
    st.markdown("### Predict Future Parking Hotspots")
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.markdown("Select a target time to dispatch patrol units:")
        target_date = st.date_input("Target Date", datetime.date(2026, 6, 20))
        target_hour = st.slider("Target Hour (IST)", 0, 23, 9)
        
        is_rush_hour = (8 <= target_hour <= 11) or (17 <= target_hour <= 20)
        
        st.info(f"**Traffic Status:** {'Rush Hour 🔴' if is_rush_hour else 'Normal 🟢'}")
        
    with col2:
        if not grids_df.empty:
            # Prepare inference data
            day_of_week = target_date.weekday()
            is_weekend = 1 if day_of_week in [5, 6] else 0
            hour_sin = np.sin(2 * np.pi * target_hour / 24)
            hour_cos = np.cos(2 * np.pi * target_hour / 24)
            
            # Predict for all grids
            grid_indices = torch.tensor(grids_df['grid_idx'].values, dtype=torch.long)
            
            # Standardized features for PyTorch inference
            time_features = torch.zeros((len(grids_df), 7), dtype=torch.float32)
            time_features[:, 0] = hour_sin
            time_features[:, 1] = hour_cos
            time_features[:, 2] = (day_of_week - 3.0) / 2.0  # Approx Standardization
            time_features[:, 3] = is_weekend
            time_features[:, 4] = 0.0 # lag_1h default
            time_features[:, 5] = 0.0 # lag_24h default
            
            # Target Encoded Historical Mean
            mean_val = grids_df['grid_historical_mean'].mean()
            std_val = grids_df['grid_historical_mean'].std()
            time_features[:, 6] = torch.tensor(((grids_df['grid_historical_mean'] - mean_val) / std_val).values, dtype=torch.float32)
            
            with torch.no_grad():
                preds = model(grid_indices, time_features).squeeze().numpy()
            
            display_df = grids_df.copy()
            display_df['predicted_violations'] = preds
            
            # Calculate Congestion Impact Score
            multiplier = 3.0 if is_rush_hour else 1.0
            display_df['impact_score'] = display_df['predicted_violations'] * multiplier
            
            # Draw Map
            center_lat, center_lon = display_df['lat_grid'].mean(), display_df['lon_grid'].mean()
            m = folium.Map(location=[center_lat, center_lon], zoom_start=11, tiles='CartoDB dark_matter')
            
            heat_data = display_df[['lat_grid', 'lon_grid', 'impact_score']].values.tolist()
            
            # Fix: Add max_val so the map doesn't auto-scale. 
            # Now, rush hour will look bright red, and 3 AM will look dim!
            absolute_max = display_df['grid_historical_mean'].max() * 3.0
            folium.plugins.HeatMap(heat_data, radius=15, blur=10, max_val=float(absolute_max)).add_to(m)
            st_folium(m, width=800, height=500, key=f"heatmap_{target_date}_{target_hour}")
        else:
            st.error("Missing Data! Please run the PyTorch training script first to generate `best_model.pth` and `grid_metadata.csv`.")

# --- TAB 2: Priority List ---
with tab2:
    st.markdown("### Top Enforcement Targets")
    st.markdown("Send tow trucks to these locations immediately based on the predicted Congestion Impact.")
    if not grids_df.empty:
        top_targets = display_df.sort_values(by='impact_score', ascending=False).head(15)
        top_targets = top_targets[['lat_grid', 'lon_grid', 'predicted_violations', 'impact_score']]
        top_targets.columns = ['Latitude', 'Longitude', 'Predicted Violations (Count)', 'Congestion Impact (Score)']
        st.dataframe(top_targets.style.background_gradient(cmap='Reds'), use_container_width=True)

# --- TAB 3: Architecture ---
with tab3:
    st.markdown("### Model Architecture & SOTA Components")
    st.markdown("""
    **Spatio-Temporal Fusion Network**
    1. **Spatial Embedding (`nn.Embedding`)**: Learns geographical adjacencies without relying on explicit road maps.
    2. **Target Encoding**: Injects historical hotspot baseline behavior into the temporal stream.
    3. **PoissonNLLLoss**: The mathematical optimum for handling zero-inflated right-skewed count data.
    4. **OneCycleLR**: Accelerates convergence and prevents the model from settling into local minima.
    """)
    st.code(str(model), language="python")
