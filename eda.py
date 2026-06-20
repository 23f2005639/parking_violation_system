import pandas as pd
import numpy as np
import datetime

file_path = 'jan to may police violation_anonymized791b166.csv'
print("Loading data...")
df = pd.read_csv(file_path, low_memory=False)
print(f"Original shape: {df.shape}")

df['created_datetime'] = pd.to_datetime(df['created_datetime'], errors='coerce')
parking_viols = df[df['violation_type'].astype(str).str.contains('PARK', case=False, na=False)].copy()
print(f"Parking violation shape: {parking_viols.shape}")

parking_viols = parking_viols.dropna(subset=['latitude', 'longitude', 'created_datetime'])

# Feature Engineering
print("Engineering features...")
parking_viols['hour'] = parking_viols['created_datetime'].dt.hour
parking_viols['day_of_week'] = parking_viols['created_datetime'].dt.dayofweek
parking_viols['is_weekend'] = parking_viols['day_of_week'].isin([5, 6]).astype(int)
parking_viols['is_rush_hour'] = parking_viols['hour'].apply(lambda x: 1 if pd.notna(x) and ((8 <= x <= 11) or (17 <= x <= 20)) else 0)

# Spatial grid (approx 100m x 100m)
parking_viols['lat_grid'] = parking_viols['latitude'].round(3)
parking_viols['lon_grid'] = parking_viols['longitude'].round(3)
parking_viols['grid_id'] = parking_viols['lat_grid'].astype(str) + '_' + parking_viols['lon_grid'].astype(str)

# Aggregate to create Panel Data
panel = parking_viols.groupby(['grid_id', parking_viols['created_datetime'].dt.date, 'hour']).size().reset_index(name='violation_count')

print("Panel data summary:")
print(panel.describe())

print("\nTop 5 grids with highest violations:")
top_grids = panel.groupby('grid_id')['violation_count'].sum().sort_values(ascending=False).head(5)
print(top_grids)

# Correlation of temporal features with violation count
temporal_agg = parking_viols.groupby(['hour']).size()
print("\nViolations by hour:")
print(temporal_agg.head())

panel.to_csv('engineered_panel_data.csv', index=False)
print("Saved engineered panel data to engineered_panel_data.csv")
