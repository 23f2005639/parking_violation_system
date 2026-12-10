"""Baselines on the same time-based split and features as the network.

1. Last week, same hour: predict what happened 7 days ago.
2. 7-day same-hour average.
3. LightGBM with a Poisson objective on the shared features (no zone id).
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from parking_core import FEATURES, TEST_START, VAL_START, build_split, evaluate, load_counts

zones, counts, first_day = load_counts()
X_tr, y_tr = build_split(counts, first_day, first_day, VAL_START)
X_va, y_va = build_split(counts, first_day, VAL_START, TEST_START)
X_te, y_te = build_split(counts, first_day, TEST_START, pd.Timestamp.max)


def show(name, pred):
    print(f"{name:28s}", {k: round(v, 4) for k, v in evaluate(pred, y_te).items()})


print("TEST (unseen final weeks)")
show("Last week, same hour", np.expm1(X_te[..., FEATURES.index('lag_7d')]))
show("7-day same-hour average", np.expm1(X_te[..., FEATURES.index('same_hour_7d')]))

F = len(FEATURES)
train = lgb.Dataset(X_tr.reshape(-1, F), y_tr.reshape(-1), feature_name=FEATURES)
val = lgb.Dataset(X_va.reshape(-1, F), y_va.reshape(-1), reference=train)
model = lgb.train({'objective': 'poisson', 'learning_rate': 0.05, 'num_leaves': 63,
                   'min_data_in_leaf': 500, 'verbose': -1, 'seed': 0},
                  train, num_boost_round=2000, valid_sets=[val],
                  callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)])
show("LightGBM (Poisson)", model.predict(X_te.reshape(-1, F)).reshape(y_te.shape))

print("\nFeature importance (gain):")
for name, gain in sorted(zip(FEATURES, model.feature_importance('gain')), key=lambda x: -x[1]):
    print(f"  {name:14s} {gain:,.0f}")
