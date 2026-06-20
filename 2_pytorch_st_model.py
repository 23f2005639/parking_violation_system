import torch
import torch.nn as nn
import torch.optim as optim

class SpatioTemporalNet(nn.Module):
    def __init__(self, num_grids, embedding_dim=32, temporal_features=6, hidden_dim=64):
        """
        A Spatio-Temporal Neural Network designed for traffic/parking prediction.
        
        Args:
            num_grids: Total number of unique spatial grids (H3 hexes).
            embedding_dim: Size of the spatial embedding vector.
            temporal_features: Number of time-based features (e.g., lags, hour_sin, hour_cos).
            hidden_dim: Size of the hidden layers.
        """
        super(SpatioTemporalNet, self).__init__()
        
        # 1. Spatial Embeddings: Learns the geographic "personality" of each grid
        self.grid_embedding = nn.Embedding(num_embeddings=num_grids, embedding_dim=embedding_dim)
        
        # 2. Temporal Processing: Processes the time/lag features
        # For simplicity, we use an MLP here, but this could be upgraded to an LSTM or Transformer!
        self.temporal_net = nn.Sequential(
            nn.Linear(temporal_features, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim)
        )
        
        # 3. Fusion Network: Combines Spatial + Temporal to predict the violation count
        fusion_input_dim = embedding_dim + hidden_dim
        self.fusion_net = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            # Output layer: using Softplus to ensure predictions are always strictly positive!
            # Since you can't have -5 violations.
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus() 
        )

    def forward(self, grid_idx, time_features):
        # Pass spatial ID through embedding
        spatial_emb = self.grid_embedding(grid_idx)
        
        # Pass time features through temporal net
        time_emb = self.temporal_net(time_features)
        
        # Concatenate them (Space + Time)
        combined = torch.cat([spatial_emb, time_emb], dim=1)
        
        # Predict violation count
        out = self.fusion_net(combined)
        return out

# --- Example Usage / Sanity Check ---
if __name__ == "__main__":
    print("Initializing 2026 SOTA Spatio-Temporal PyTorch Model...")
    
    # Mock parameters
    NUM_GRIDS = 5000  # Example: 5000 unique H3 grids in the city
    BATCH_SIZE = 128
    
    model = SpatioTemporalNet(num_grids=NUM_GRIDS)
    
    # Mock Data Batch
    mock_grid_ids = torch.randint(0, NUM_GRIDS, (BATCH_SIZE,))
    # Mock features: [hour_sin, hour_cos, day_of_week, is_weekend, lag_1h, lag_24h]
    mock_time_features = torch.randn(BATCH_SIZE, 6) 
    
    # Forward Pass
    predictions = model(mock_grid_ids, mock_time_features)
    
    print(f"Model Architecture:\n{model}")
    print(f"\nForward Pass Successful! Output shape: {predictions.shape} (Expected: {BATCH_SIZE}, 1)")
    
    print("\nNext steps for training:")
    print("1. Use torch.nn.PoissonNLLLoss() or torch.nn.HuberLoss() as your criterion.")
    print("2. Optimize using torch.optim.AdamW with a OneCycleLR scheduler.")
