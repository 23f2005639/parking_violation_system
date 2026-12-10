"""Shared data loading, features, model and prediction.

Training, the LightGBM baseline, the FastAPI backend and the Streamlit app all import this file,
so the features a model is trained on are exactly the features it is served with.

Forecasting setup (day-ahead): at midnight before day D we predict, for every zone and every
hour of D, how many parking tickets will be issued. Every feature uses only days before D.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

DATA_FILE = 'jan to may police violation_anonymized791b166.csv'  # actually 10 Nov 2023 - 8 Apr 2024 (IST)
MODEL_FILE = 'best_model.pth'
STATE_FILE = 'serving_state.npz'

# Time-based split on whole days (IST): train < VAL_START <= validation < TEST_START <= test
VAL_START = pd.Timestamp('2024-03-01')
TEST_START = pd.Timestamp('2024-03-18')
HISTORY_DAYS = 28  # the longest look-back; the first 28 days only provide history

FEATURES = ['hour_sin', 'hour_cos', 'dow', 'is_weekend',
            'lag_1d', 'lag_7d', 'same_hour_7d', 'mean_7d', 'mean_28d']
PEAK_HOURS = set(range(8, 12)) | set(range(17, 21))


def load_counts(path=DATA_FILE):
    """Read the raw tickets and return (zones, counts, first_day).

    zones:  DataFrame with grid_id, lat_grid, lon_grid (row i is zone i)
    counts: int array (zones, days, 24): tickets per zone, day and hour, zeros included
    """
    df = pd.read_csv(path, usecols=['latitude', 'longitude', 'created_datetime'])
    df = df.dropna()
    t = pd.to_datetime(df['created_datetime'], errors='coerce', utc=True)
    df = df[t.notna()]
    ist = t[t.notna()].dt.tz_convert('Asia/Kolkata').dt.tz_localize(None)

    lat, lon = df['latitude'].round(3), df['longitude'].round(3)  # ~110 m x 110 m squares
    grid_id = lat.astype(str) + '_' + lon.astype(str)
    zone_idx, zone_names = pd.factorize(grid_id, sort=True)
    zones = (pd.DataFrame({'grid_id': grid_id, 'lat_grid': lat, 'lon_grid': lon})
             .drop_duplicates('grid_id').set_index('grid_id').loc[zone_names].reset_index())

    first_day = ist.dt.normalize().min()  # data starts 10 Nov 00:41 IST, so the first day is whole
    day = (ist.dt.normalize() - first_day).dt.days.to_numpy()
    hour = ist.dt.hour.to_numpy()
    zi = zone_idx

    counts = np.zeros((len(zones), day.max() + 1, 24), dtype=np.int32)
    np.add.at(counts, (zi, day, hour), 1)
    return zones, counts, first_day


def day_features(counts, d, date):
    """Features for every zone and hour of day index d, using only days < d.

    Returns float32 array (zones, 24, len(FEATURES)). Needs d >= HISTORY_DAYS.
    Count features are log1p-transformed (trees do not care; it helps the network).
    """
    z = counts.shape[0]
    hist = counts[:, d - HISTORY_DAYS:d, :].astype(np.float32)   # (z, 28, 24)
    hours = np.arange(24)
    dow = date.dayofweek
    f = np.empty((z, 24, len(FEATURES)), dtype=np.float32)
    f[:, :, 0] = np.sin(2 * np.pi * hours / 24)
    f[:, :, 1] = np.cos(2 * np.pi * hours / 24)
    f[:, :, 2] = dow / 6
    f[:, :, 3] = float(dow >= 5)
    f[:, :, 4] = np.log1p(hist[:, -1, :])                            # same hour, yesterday
    f[:, :, 5] = np.log1p(hist[:, -7, :])                            # same hour, same weekday last week
    f[:, :, 6] = np.log1p(hist[:, -7:, :].mean(axis=1))              # same hour, last 7 days
    f[:, :, 7] = np.log1p(hist[:, -7:, :].mean(axis=(1, 2)))[:, None]   # zone level, last 7 days
    f[:, :, 8] = np.log1p(hist.mean(axis=(1, 2)))[:, None]              # zone level, last 28 days
    return f


def build_split(counts, first_day, start, end):
    """Stack features and targets for days in [start, end). Shapes: X (z, days, 24, F), y (z, days, 24)."""
    days = [d for d in range(HISTORY_DAYS, counts.shape[1])
            if start <= first_day + pd.Timedelta(days=d) < end]
    X = np.stack([day_features(counts, d, first_day + pd.Timedelta(days=d)) for d in days], axis=1)
    y = counts[:, days, :].astype(np.float32)
    return X, y


class SpatioTemporalNet(nn.Module):
    """Zone embedding (where) + time/history features (when), fused into a positive count."""

    def __init__(self, num_grids, embedding_dim=32, temporal_features=len(FEATURES), hidden_dim=128):
        super().__init__()
        self.grid_embedding = nn.Embedding(num_grids, embedding_dim, max_norm=1.0)
        self.temporal_net = nn.Sequential(
            nn.Linear(temporal_features, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.GELU(), nn.Dropout(0.3))
        self.fusion_net = nn.Sequential(
            nn.Linear(embedding_dim + hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.GELU(),
            nn.Dropout(0.4), nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(),
            nn.Linear(hidden_dim // 2, 1), nn.Softplus())

    def forward(self, grid_idx, time_features):
        combined = torch.cat([self.grid_embedding(grid_idx), self.temporal_net(time_features)], dim=1)
        return self.fusion_net(combined)


def evaluate(pred, y, top_k=100):
    """pred, y: (zones, days, 24). Error metrics plus the share of tickets in the top-k predicted zones."""
    pred = np.clip(pred, 1e-8, None)
    err = pred - y
    deviance = 2 * np.mean(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / pred), 0) - (y - pred))
    top = np.argpartition(-pred, top_k, axis=0)[:top_k]          # top-k zones per (day, hour)
    captured = np.take_along_axis(y, top, axis=0).sum()
    return {'rmse': float(np.sqrt(np.mean(err ** 2))), 'mae': float(np.mean(np.abs(err))),
            'poisson_dev': float(deviance), f'top{top_k}_capture': float(captured / y.sum())}


def save_serving_state(zones, counts, first_day):
    """What the API needs: zone list and the last 28 days of counts (compressed, mostly zeros)."""
    np.savez_compressed(STATE_FILE, grid_id=zones['grid_id'].to_numpy(), lat=zones['lat_grid'].to_numpy(),
                        lon=zones['lon_grid'].to_numpy(), recent=counts[:, -HISTORY_DAYS:, :].astype(np.uint16),
                        next_day=str((first_day + pd.Timedelta(days=counts.shape[1])).date()))


def load_predictor(model_file=MODEL_FILE, state_file=STATE_FILE):
    """Load the trained model and serving state; returns predict(date, hour) -> (zones DataFrame, counts)."""
    state = np.load(state_file, allow_pickle=True)
    ckpt = torch.load(model_file, map_location='cpu')
    model = SpatioTemporalNet(num_grids=len(state['grid_id']))
    model.load_state_dict(ckpt['model'])
    model.eval()
    mean, std = ckpt['feature_mean'].numpy(), ckpt['feature_std'].numpy()
    recent = state['recent']
    next_day = pd.Timestamp(str(state['next_day']))
    zones = pd.DataFrame({'grid_id': state['grid_id'], 'lat': state['lat'], 'lon': state['lon']})

    def predict(date, hour):
        # Exact for the day after the data ends. shortcut: later dates reuse the latest 28 days as
        # history (lag_7d taken from the last same weekday); upgrade when live data feeds the API.
        date = pd.Timestamp(date)
        f = day_features(recent.astype(np.int32), HISTORY_DAYS, date)[:, hour, :]
        shift = (date.dayofweek - next_day.dayofweek) % 7
        f[:, FEATURES.index('lag_7d')] = np.log1p(recent[:, HISTORY_DAYS - 7 + shift, hour])  # last same weekday
        x = torch.tensor((f - mean) / std, dtype=torch.float32)
        with torch.no_grad():
            out = model(torch.arange(len(zones)), x).squeeze(1).numpy()
        return zones, out

    return predict, next_day
