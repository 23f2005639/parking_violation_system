import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error
import copy
import warnings
warnings.filterwarnings('ignore')

# --- 1. Configuration ---
FILE_PATH = 'jan to may police violation_anonymized791b166.csv'
TARGET_COL = 'violation_count'
BATCH_SIZE = 1024
EPOCHS = 15
LEARNING_RATE = 1e-3
PATIENCE = 3 # For Early Stopping

if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')
print(f"Using device: {device}")

# --- 2. Data Preparation ---
print("Loading and preparing data...")
df = pd.read_csv(FILE_PATH, low_memory=False)
df = df.dropna(subset=['latitude', 'longitude', 'created_datetime'])
df['created_datetime'] = pd.to_datetime(df['created_datetime'], errors='coerce')
df = df.dropna(subset=['created_datetime'])
df['datetime_ist'] = df['created_datetime'] + pd.Timedelta(hours=5, minutes=30)

df['lat_grid'] = df['latitude'].round(3)
df['lon_grid'] = df['longitude'].round(3)
df['grid_id'] = df['lat_grid'].astype(str) + '_' + df['lon_grid'].astype(str)

df['date'] = df['datetime_ist'].dt.date
df['hour'] = df['datetime_ist'].dt.hour
panel = df.groupby(['grid_id', 'lat_grid', 'lon_grid', 'date', 'hour']).size().reset_index(name=TARGET_COL)

panel['hour_sin'] = np.sin(2 * np.pi * panel['hour'] / 24)
panel['hour_cos'] = np.cos(2 * np.pi * panel['hour'] / 24)
panel['date'] = pd.to_datetime(panel['date'])
panel['day_of_week'] = panel['date'].dt.dayofweek
panel['is_weekend'] = panel['day_of_week'].isin([5, 6]).astype(int)

panel = panel.sort_values(by=['grid_id', 'date', 'hour'])
panel['lag_1h'] = panel.groupby('grid_id')[TARGET_COL].shift(1).fillna(0)
panel['lag_24h'] = panel.groupby('grid_id')[TARGET_COL].shift(24).fillna(0)

# MISSING LINK ADDED: Target Encoding (This was the #1 feature in LightGBM!)
grid_target_mean = panel.groupby('grid_id')[TARGET_COL].transform('mean')
panel['grid_historical_mean'] = grid_target_mean

le = LabelEncoder()
panel['grid_idx'] = le.fit_transform(panel['grid_id'])
NUM_GRIDS = len(le.classes_)

# Normalize continuous features
time_features = ['hour_sin', 'hour_cos', 'day_of_week', 'is_weekend', 'lag_1h', 'lag_24h', 'grid_historical_mean']
for col in ['day_of_week', 'lag_1h', 'lag_24h', 'grid_historical_mean']:
    panel[col] = (panel[col] - panel[col].mean()) / (panel[col].std() + 1e-8)

split_idx = int(len(panel) * 0.8)
train_df = panel.iloc[:split_idx]
val_df = panel.iloc[split_idx:]

# --- 3. PyTorch Dataset ---
class TrafficDataset(Dataset):
    def __init__(self, dataframe, features, target):
        self.grid_ids = torch.tensor(dataframe['grid_idx'].values, dtype=torch.long)
        self.features = torch.tensor(dataframe[features].values, dtype=torch.float32)
        self.targets = torch.tensor(dataframe[target].values, dtype=torch.float32).unsqueeze(1)
        
    def __len__(self):
        return len(self.grid_ids)
    
    def __getitem__(self, idx):
        return self.grid_ids[idx], self.features[idx], self.targets[idx]

train_dataset = TrafficDataset(train_df, time_features, TARGET_COL)
val_dataset = TrafficDataset(val_df, time_features, TARGET_COL)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# --- 4. SOTA Model Architecture ---
class SpatioTemporalNet(nn.Module):
    def __init__(self, num_grids, embedding_dim=32, temporal_features=7, hidden_dim=128):
        super(SpatioTemporalNet, self).__init__()
        
        # Grid Embedding with MaxNorm to prevent it from exploding
        self.grid_embedding = nn.Embedding(num_embeddings=num_grids, embedding_dim=embedding_dim, max_norm=1.0)
        
        self.temporal_net = nn.Sequential(
            nn.Linear(temporal_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(), # GELU is SOTA replacing ReLU in modern transformers
            nn.Dropout(0.3) # Increased to stop overfitting
        )
        
        fusion_input_dim = embedding_dim + hidden_dim
        self.fusion_net = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.4), # Heavy regularization on the fusion block
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus() # Strict positive output
        )

    def forward(self, grid_idx, time_features):
        spatial_emb = self.grid_embedding(grid_idx)
        time_emb = self.temporal_net(time_features)
        combined = torch.cat([spatial_emb, time_emb], dim=1)
        return self.fusion_net(combined)

model = SpatioTemporalNet(num_grids=NUM_GRIDS, temporal_features=len(time_features)).to(device)

# --- 5. Training Loop with Early Stopping & Poisson Loss ---
# PoissonNLLLoss is the mathematical holy grail for predicting count datasets.
# log_input=False because our Softplus already gives us raw counts, not logs.
criterion = nn.PoissonNLLLoss(log_input=False)  

# Increased weight decay for L2 Regularization (stops overfitting)
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-2)
scheduler = optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=LEARNING_RATE*2, steps_per_epoch=len(train_loader), epochs=EPOCHS
)

best_val_rmse = float('inf')
best_model_wts = copy.deepcopy(model.state_dict())
patience_counter = 0

print(f"\nStarting SOTA Training on {NUM_GRIDS} unique spatial grids...")
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0
    for grids, features, targets in train_loader:
        grids, features, targets = grids.to(device), features.to(device), targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(grids, features)
        
        # Add a tiny epsilon to outputs to prevent Poisson taking log(0)
        outputs = outputs + 1e-8
        
        loss = criterion(outputs, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        scheduler.step()
        train_loss += loss.item()
        
    # --- Validation ---
    model.eval()
    val_loss = 0.0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for grids, features, targets in val_loader:
            grids, features, targets = grids.to(device), features.to(device), targets.to(device)
            outputs = model(grids, features)
            outputs = outputs + 1e-8
            
            loss = criterion(outputs, targets)
            val_loss += loss.item()
            
            all_preds.extend(outputs.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            
    val_rmse = np.sqrt(mean_squared_error(all_targets, all_preds))
    val_mae = mean_absolute_error(all_targets, all_preds)
    
    print(f"Epoch {epoch+1:02d}/{EPOCHS} | Train Poisson Loss: {train_loss/len(train_loader):.4f} | Val RMSE: {val_rmse:.4f} | Val MAE: {val_mae:.4f}")
    
    # Early Stopping Logic
    if val_rmse < best_val_rmse:
        best_val_rmse = val_rmse
        best_model_wts = copy.deepcopy(model.state_dict())
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"Early stopping triggered! Restoring best weights from Epoch {epoch+1-PATIENCE}.")
            break

# Load the best weights back into the model
model.load_state_dict(best_model_wts)
print(f"\n🎉 Training Complete! Best Validation RMSE: {best_val_rmse:.4f}")

# SAVE MODEL AND DATA FOR STREAMLIT APP
torch.save(model.state_dict(), 'best_model.pth')
print("Saved model weights to 'best_model.pth'")

# Save the grid mapping and recent data for the app to use
panel[['grid_id', 'grid_idx', 'lat_grid', 'lon_grid', 'grid_historical_mean']].drop_duplicates().to_csv('grid_metadata.csv', index=False)
print("Saved grid metadata to 'grid_metadata.csv'")

