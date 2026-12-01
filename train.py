import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from utils import prepare_data

# Reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

PINK = "#E8447A"
INK = "#3A1C2B"
WINDOW_SIZE = 30
RUL_CAP = 125

class RULLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)

def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def main():
    os.makedirs("outputs", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    X_train, y_train, X_val, y_val, X_test, y_test_true, test_scaled, feature_cols = prepare_data(
        window_size=WINDOW_SIZE, rul_cap=RUL_CAP, seed=SEED
    )

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
        batch_size=128,
        shuffle=True,
    )
    X_val_t = torch.tensor(X_val, device=device)
    X_test_t = torch.tensor(X_test, device=device)

    model = RULLSTM(input_dim=X_train.shape[2]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    best_val_rmse = float("inf")
    best_state = None
    patience, wait = 10, 0
    epochs = 60

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_preds = model(X_val_t).cpu().numpy()
        val_rmse = rmse(y_val, val_preds)

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d} | Val RMSE: {val_rmse:.2f} | Best: {best_val_rmse:.2f}")

        if wait >= patience:
            print(f"Early stopping at epoch {epoch} (Best Val RMSE: {best_val_rmse:.2f})")
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        y_test_pred = model(X_test_t).cpu().numpy()

    # Evaluate against true RUL (capped at 125 for fair comparison, and raw)
    test_rmse_raw = rmse(y_test_true, y_test_pred)
    test_rmse_capped = rmse(np.clip(y_test_true, None, RUL_CAP), y_test_pred)
    print(f"\n=== FINAL RESULTS ===")
    print(f"Test Engines Evaluated: {len(y_test_pred)}")
    print(f"Test RMSE (raw):        {test_rmse_raw:.2f} cycles")
    print(f"Test RMSE (capped 125): {test_rmse_capped:.2f} cycles")

    # Chart 1: Predicted vs True RUL for all 100 test engines (sorted by True RUL)
    order = np.argsort(y_test_true)
    plt.figure(figsize=(10, 5))
    plt.plot(y_test_true[order], label="True RUL", color=INK, linewidth=2.2)
    plt.scatter(range(len(order)), y_test_pred[order], label="Predicted RUL", color=PINK, s=28, alpha=0.85)
    plt.title(f"NASA C-MAPSS FD001: Predicted vs True RUL (Test RMSE = {test_rmse_raw:.2f} cycles)", color=INK, fontweight="bold")
    plt.xlabel("Test Engine (Sorted by True RUL)", color=INK)
    plt.ylabel("Remaining Useful Life (Cycles)", color=INK)
    plt.legend(frameon=False)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig("outputs/predicted_vs_true_rul.png", dpi=150)
    plt.close()

    # Chart 2: Single test engine countdown over time (pick longest test engine)
    counts = test_scaled.groupby("unit").size()
    sample_unit = int(counts.idxmax())
    grp = test_scaled[test_scaled["unit"] == sample_unit].reset_index(drop=True)
    vals = grp[feature_cols].values.astype(np.float32)

    X_eng = np.array([vals[i : i + WINDOW_SIZE] for i in range(len(vals) - WINDOW_SIZE + 1)])
    with torch.no_grad():
        eng_preds = model(torch.tensor(X_eng, device=device)).cpu().numpy()

    final_true_rul = y_test_true[sample_unit - 1]
    cycles = grp["cycle"].values[WINDOW_SIZE - 1 :]
    max_c = grp["cycle"].values[-1]
    true_countdown = np.clip(final_true_rul + (max_c - cycles), None, RUL_CAP)

    plt.figure(figsize=(10, 5))
    plt.plot(cycles, true_countdown, label="True RUL Countdown (Capped at 125)", color=INK, linewidth=2.2)
    plt.plot(cycles, eng_preds, label="Predicted RUL", color=PINK, linewidth=2.2, linestyle="--")
    plt.title(f"Test Engine #{sample_unit}: Predicted RUL vs True Countdown", color=INK, fontweight="bold")
    plt.xlabel("Cycle", color=INK)
    plt.ylabel("Remaining Useful Life (Cycles)", color=INK)
    plt.legend(frameon=False)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig("outputs/engine_countdown.png", dpi=150)
    plt.close()
    print("Saved charts to outputs/predicted_vs_true_rul.png and outputs/engine_countdown.png")

if __name__ == "__main__":
    main()
