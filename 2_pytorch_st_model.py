"""Sanity check for the Spatio-Temporal network (the model itself lives in parking_core.py)."""
import torch

from parking_core import FEATURES, SpatioTemporalNet

if __name__ == "__main__":
    model = SpatioTemporalNet(num_grids=100)
    model.eval()
    out = model(torch.randint(0, 100, (8,)), torch.randn(8, len(FEATURES)))
    assert out.shape == (8, 1) and (out > 0).all(), "expected 8 positive counts"
    print(model)
    print(f"Forward pass OK: {tuple(out.shape)}, all predictions positive")
