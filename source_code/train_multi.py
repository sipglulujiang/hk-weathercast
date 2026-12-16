"""Train the 14-day, six-variable direct LSTM forecaster."""

from __future__ import annotations

import json
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import (
    BATCH_SIZE,
    DROPOUT,
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    HIDDEN_SIZE,
    LEARNING_RATE,
    MODEL_DIR,
    MODEL_FEATURES,
    MULTI_HORIZON_HOURS,
    MULTI_MODEL_FILENAME,
    MULTI_PROCESSED_DIR,
    NUM_LAYERS,
    SEED,
    TARGET_COLUMNS,
    WEIGHT_DECAY,
    ensure_dirs,
)
from model_multi import MultiVariableLSTM


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(split: str, shuffle: bool) -> DataLoader:
    data = np.load(MULTI_PROCESSED_DIR / f"{split}.npz")
    dataset = TensorDataset(torch.from_numpy(data["x"]), torch.from_numpy(data["y"]))
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=0)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    losses: list[float] = []
    absolute_errors: list[float] = []
    loss_fn = nn.MSELoss()
    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        prediction = model(x_batch)
        losses.append(float(loss_fn(prediction, y_batch).item()))
        absolute_errors.append(torch.abs(prediction - y_batch).mean(dim=(1, 2)).cpu().numpy())
    return float(np.mean(losses)), float(np.mean(np.concatenate(absolute_errors)))


def main() -> None:
    ensure_dirs()
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print("Loading data...")
    train_loader = make_loader("train", shuffle=True)
    val_loader = make_loader("val", shuffle=False)
    print("Data loaded.")

    model = MultiVariableLSTM(
        input_dim=len(MODEL_FEATURES),
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        horizon=MULTI_HORIZON_HOURS,
        num_targets=len(TARGET_COLUMNS),
        dropout=DROPOUT,
    ).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    loss_fn = nn.MSELoss()

    best_val_mae = float("inf")
    best_epoch = 0
    stale_epochs = 0
    history = []
    checkpoint_path = MODEL_DIR / MULTI_MODEL_FILENAME
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x_batch)
            loss = loss_fn(prediction, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(float(loss.item()))

        val_mse, val_mae_norm = evaluate(model, val_loader, device)
        scheduler.step(val_mae_norm)
        lr = float(optimizer.param_groups[0]["lr"])
        train_mse = float(np.mean(train_losses))
        history.append(
            {
                "epoch": epoch,
                "train_mse": train_mse,
                "val_mse": val_mse,
                "val_mae_normalized": val_mae_norm,
                "learning_rate": lr,
            }
        )
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | train MSE {train_mse:.4f} | val MSE {val_mse:.4f} | "
            f"val MAE (normalized) {val_mae_norm:.4f} | lr {lr:.2e}",
            flush=True,
        )

        if val_mae_norm < best_val_mae - 1e-4:
            best_val_mae = val_mae_norm
            best_epoch = epoch
            stale_epochs = 0
            checkpoint = {
                "state_dict": model.state_dict(),
                "model_config": {
                    "input_dim": len(MODEL_FEATURES),
                    "hidden_size": HIDDEN_SIZE,
                    "num_layers": NUM_LAYERS,
                    "horizon": MULTI_HORIZON_HOURS,
                    "num_targets": len(TARGET_COLUMNS),
                    "dropout": DROPOUT,
                },
                "feature_names": MODEL_FEATURES,
                "target_names": TARGET_COLUMNS,
                "best_val_mae_normalized": best_val_mae,
                "best_epoch": best_epoch,
                "lookback_hours": 72,
                "horizon_hours": MULTI_HORIZON_HOURS,
                "target_mean": np.load(MULTI_PROCESSED_DIR / "scaler.npz")["target_mean"].tolist(),
                "target_scale": np.load(MULTI_PROCESSED_DIR / "scaler.npz")["target_scale"].tolist(),
            }
            torch.save(checkpoint, checkpoint_path)
        else:
            stale_epochs += 1
            if stale_epochs >= EARLY_STOPPING_PATIENCE:
                print(f"Early stopping after {epoch} epochs; best epoch was {best_epoch}.")
                break

    total_seconds = time.time() - start_time
    result = {
        "best_epoch": best_epoch,
        "best_val_mae_normalized": best_val_mae,
        "epochs_run": len(history),
        "training_seconds": round(total_seconds, 1),
        "device": str(device),
        "checkpoint": str(checkpoint_path),
        "history": history,
    }
    (MODEL_DIR / "training_history_multi.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nBest normalized MAE: {best_val_mae:.4f} at epoch {best_epoch}")
    print(f"Saved checkpoint to {checkpoint_path}")
    print(f"Training time: {total_seconds:.1f}s")


if __name__ == "__main__":
    main()
