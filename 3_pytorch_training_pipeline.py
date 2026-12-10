"""Train the spatio-temporal network with a time-based split and leak-free features.

Writes best_model.pth (weights + feature scaling) and serving_state.npz (for backend.py / app.py).
"""
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from parking_core import (FEATURES, MODEL_FILE, TEST_START, VAL_START, SpatioTemporalNet,
                          build_split, evaluate, load_counts, save_serving_state)

BATCH_SIZE = 16384
EPOCHS = 15
LEARNING_RATE = 1e-3
PATIENCE = 3
torch.manual_seed(0)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

zones, counts, first_day = load_counts()
num_zones = len(zones)
print(f"{num_zones} zones x {counts.shape[1]} days, {counts.sum()} tickets, from {first_day.date()}")

X_tr, y_tr = build_split(counts, first_day, first_day, VAL_START)
X_va, y_va = build_split(counts, first_day, VAL_START, TEST_START)
X_te, y_te = build_split(counts, first_day, TEST_START, pd.Timestamp.max)
print(f"days: train {y_tr.shape[1]}, validation {y_va.shape[1]}, test {y_te.shape[1]}")

# Scale features with training statistics only
flat_tr = X_tr.reshape(-1, len(FEATURES))
mean, std = flat_tr.mean(axis=0), flat_tr.std(axis=0) + 1e-8


def to_tensors(X, y):
    zone = np.broadcast_to(np.arange(num_zones)[:, None, None], y.shape).reshape(-1)
    return (torch.tensor(zone, device=device),
            torch.tensor((X.reshape(-1, len(FEATURES)) - mean) / std, dtype=torch.float32, device=device),
            torch.tensor(y.reshape(-1, 1), device=device))


def predict(model, tensors, shape):
    model.eval()
    zone, x, _ = tensors
    with torch.no_grad():
        out = torch.cat([model(zone[i:i + 262144], x[i:i + 262144]) for i in range(0, len(zone), 262144)])
    return out.cpu().numpy().reshape(shape)


train, val, test = to_tensors(X_tr, y_tr), to_tensors(X_va, y_va), to_tensors(X_te, y_te)
del X_tr, X_va, X_te, flat_tr

model = SpatioTemporalNet(num_grids=num_zones).to(device)
criterion = nn.PoissonNLLLoss(log_input=False)  # softplus already outputs counts, not logs
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-2)
steps = (len(train[0]) + BATCH_SIZE - 1) // BATCH_SIZE
scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=LEARNING_RATE * 2, steps_per_epoch=steps, epochs=EPOCHS)

best_dev, best_wts, patience = float('inf'), None, 0
for epoch in range(EPOCHS):
    model.train()
    order = torch.randperm(len(train[0]), device=device)
    total = 0.0
    for i in range(steps):
        idx = order[i * BATCH_SIZE:(i + 1) * BATCH_SIZE]
        optimizer.zero_grad()
        loss = criterion(model(train[0][idx], train[1][idx]) + 1e-8, train[2][idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        total += loss.item()

    m = evaluate(predict(model, val, y_va.shape), y_va)
    print(f"Epoch {epoch + 1:02d}/{EPOCHS} | train Poisson loss {total / steps:.4f} | "
          f"val deviance {m['poisson_dev']:.4f} RMSE {m['rmse']:.4f} MAE {m['mae']:.4f} top100 {m['top100_capture']:.3f}")
    if m['poisson_dev'] < best_dev:  # early stopping on the metric the loss optimises
        best_dev, best_wts, patience, best_epoch = m['poisson_dev'], copy.deepcopy(model.state_dict()), 0, epoch + 1
    else:
        patience += 1
        if patience >= PATIENCE:
            print(f"Early stopping; restoring epoch {best_epoch}")
            break

model.load_state_dict(best_wts)
print("\nTEST (unseen final weeks):", {k: round(v, 4) for k, v in evaluate(predict(model, test, y_te.shape), y_te).items()})

torch.save({'model': model.cpu().state_dict(), 'feature_mean': torch.tensor(mean), 'feature_std': torch.tensor(std), 'features': FEATURES},
           MODEL_FILE)
save_serving_state(zones, counts, first_day)
print(f"Saved {MODEL_FILE} and serving_state.npz")
