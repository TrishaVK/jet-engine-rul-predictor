import glob
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

COLS = (
    ["unit", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

def find_file(filename, root="data"):
    matches = glob.glob(f"{root}/**/{filename}", recursive=True)
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} inside {root}/")
    return matches[0]

def load_fd001(root="data", rul_cap=125):
    train_df = pd.read_csv(find_file("train_FD001.txt", root), sep=r"\s+", header=None)
    test_df = pd.read_csv(find_file("test_FD001.txt", root), sep=r"\s+", header=None)
    rul_df = pd.read_csv(find_file("RUL_FD001.txt", root), sep=r"\s+", header=None)

    train_df = train_df.iloc[:, :len(COLS)].copy()
    test_df = test_df.iloc[:, :len(COLS)].copy()
    train_df.columns = COLS
    test_df.columns = COLS
    y_test_true = rul_df.iloc[:, 0].values.astype(np.float32)

    # Compute RUL per engine and cap at 125
    max_cycles = train_df.groupby("unit")["cycle"].transform("max")
    train_df["RUL"] = (max_cycles - train_df["cycle"]).clip(upper=rul_cap)

    return train_df, test_df, y_test_true

def prepare_data(window_size=30, val_ratio=0.2, seed=42, rul_cap=125):
    train_df, test_df, y_test_true = load_fd001(rul_cap=rul_cap)

    # 1. Split by engine ID (never by row)
    units = train_df["unit"].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(units)
    n_val = int(len(units) * val_ratio)
    val_units = set(units[:n_val])
    train_units = set(units[n_val:])

    # Sanity check: zero overlap
    assert len(train_units.intersection(val_units)) == 0, "Data leakage: engine in both train & val!"
    print(f"Train engines ({len(train_units)}): {sorted(train_units)[:10]} ...")
    print(f"Val engines   ({len(val_units)}): {sorted(val_units)}")
    print("Overlap check: 0 engines in both sets (PASSED)")

    tr_df = train_df[train_df["unit"].isin(train_units)].copy()
    va_df = train_df[train_df["unit"].isin(val_units)].copy()

    # 2. Drop constant sensors dynamically using training data only
    feature_cols = [c for c in COLS if c not in ("unit", "cycle")]
    non_const_cols = [c for c in feature_cols if tr_df[c].nunique() > 1]
    dropped = sorted(set(feature_cols) - set(non_const_cols))
    print(f"Dropped constant features ({len(dropped)}): {dropped}")
    print(f"Kept features ({len(non_const_cols)}): {non_const_cols}")

    # 3. Fit MinMaxScaler on training data ONLY
    scaler = MinMaxScaler()
    tr_df[non_const_cols] = scaler.fit_transform(tr_df[non_const_cols])
    va_df[non_const_cols] = scaler.transform(va_df[non_const_cols])
    test_scaled = test_df.copy()
    test_scaled[non_const_cols] = scaler.transform(test_scaled[non_const_cols])

    # 4. Build sliding windows for train & val
    def make_windows(df):
        X, y = [], []
        for _, grp in df.groupby("unit"):
            vals = grp[non_const_cols].values.astype(np.float32)
            ruls = grp["RUL"].values.astype(np.float32)
            for i in range(len(vals) - window_size + 1):
                X.append(vals[i : i + window_size])
                y.append(ruls[i + window_size - 1])
        return np.array(X), np.array(y)

    X_train, y_train = make_windows(tr_df)
    X_val, y_val = make_windows(va_df)

    # 5. Test set: ONLY the last 30 cycles of each engine
    X_test = []
    for _, grp in test_scaled.groupby("unit"):
        vals = grp[non_const_cols].values.astype(np.float32)
        if len(vals) >= window_size:
            X_test.append(vals[-window_size:])
        else:
            pad = np.repeat(vals[:1], window_size - len(vals), axis=0)
            X_test.append(np.vstack([pad, vals]))
    X_test = np.array(X_test)

    assert len(X_test) == len(y_test_true) == 100, f"Expected 100 test engines, got {len(X_test)}"
    print(f"Shapes -> X_train: {X_train.shape}, X_val: {X_val.shape}, X_test: {X_test.shape}")

    return X_train, y_train, X_val, y_val, X_test, y_test_true, test_scaled, non_const_cols
