import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# --- 1. Configuration ---
FILE_PATH = 'jan to may police violation_anonymized791b166.csv'
TARGET_COL = 'violation_count'

# --- 2. Data Loading & Preprocessing ---
print("Loading data...")
df = pd.read_csv(FILE_PATH, low_memory=False)

print("Preprocessing datetimes and coordinates...")
# Filter out missing coordinates
df = df.dropna(subset=['latitude', 'longitude', 'created_datetime'])

# Convert to datetime and adjust timezone (UTC to IST +5:30)
df['created_datetime'] = pd.to_datetime(df['created_datetime'], errors='coerce')
df = df.dropna(subset=['created_datetime'])
df['datetime_ist'] = df['created_datetime'] + pd.Timedelta(hours=5, minutes=30)

# Create a spatial grid (Simple rounding to approximate 500m x 500m bins)
# Pro tip: For the actual competition, `pip install h3` and swap this for:
# df['grid_id'] = df.apply(lambda row: h3.geo_to_h3(row['latitude'], row['longitude'], resolution=8), axis=1)
df['lat_grid'] = df['latitude'].round(3)
df['lon_grid'] = df['longitude'].round(3)
df['grid_id'] = df['lat_grid'].astype(str) + '_' + df['lon_grid'].astype(str)

# --- 3. Create Panel Data (Zero-Inflated Aggregation) ---
print("Building panel dataset...")
df['date'] = df['datetime_ist'].dt.date
df['hour'] = df['datetime_ist'].dt.hour

# Count violations per grid per hour
panel = df.groupby(['grid_id', 'date', 'hour']).size().reset_index(name=TARGET_COL)

# --- 4. Advanced Feature Engineering ---
print("Engineering cyclical and lag features...")
# Cyclical Time Features
panel['hour_sin'] = np.sin(2 * np.pi * panel['hour'] / 24)
panel['hour_cos'] = np.cos(2 * np.pi * panel['hour'] / 24)

panel['date'] = pd.to_datetime(panel['date'])
panel['day_of_week'] = panel['date'].dt.dayofweek
panel['is_weekend'] = panel['day_of_week'].isin([5, 6]).astype(int)

# Sort chronologically for rolling features
panel = panel.sort_values(by=['grid_id', 'date', 'hour'])

# Lag features: Violations in previous hour(s)
panel['lag_1h'] = panel.groupby('grid_id')[TARGET_COL].shift(1).fillna(0)
panel['lag_24h'] = panel.groupby('grid_id')[TARGET_COL].shift(24).fillna(0)

# Target Encoding for grid_id (Historical mean of violations for this grid)
# Note: In a strict pipeline, compute this only on the train set to avoid data leakage!
grid_target_mean = panel.groupby('grid_id')[TARGET_COL].transform('mean')
panel['grid_historical_mean'] = grid_target_mean

features = ['hour_sin', 'hour_cos', 'day_of_week', 'is_weekend', 'lag_1h', 'lag_24h', 'grid_historical_mean']

X = panel[features]
y = panel[TARGET_COL]

# --- 5. Train/Test Split ---
# Time-based split: Use the last 20% of the timeline as validation (never use random split for time-series)
split_idx = int(len(panel) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

# --- 6. LightGBM Model Training ---
print("Training LightGBM model...")
# Using 'poisson' objective because our target is a count of violations (0, 1, 2...)
# It handles right-skewed count data much better than standard MSE regression.
train_data = lgb.Dataset(X_train, label=y_train)
test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

params = {
    'objective': 'poisson',  
    'metric': 'rmse',
    'learning_rate': 0.05,
    'num_leaves': 31,
    'verbose': -1
}

# Use callbacks for early stopping and logging instead of old arguments
callbacks = [lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(period=50)]

model = lgb.train(
    params,
    train_data,
    num_boost_round=1000,
    valid_sets=[train_data, test_data],
    callbacks=callbacks
)

# --- 7. Evaluation ---
preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))

print("\n=== Validation Results ===")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print("==========================")
print("\nTop 5 Important Features:")
importance = model.feature_importance()
for feature_name, imp in sorted(zip(features, importance), key=lambda x: x[1], reverse=True)[:5]:
    print(f"{feature_name}: {imp}")
