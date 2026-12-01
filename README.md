# Jet Engine Failure Predictor (NASA C-MAPSS FD001)

A PyTorch LSTM model that predicts the **Remaining Useful Life (RUL)** of turbofan jet engines from multivariate sensor time-series data.

![Predicted vs True RUL](outputs/predicted_vs_true_rul.png)

![Test Engine #49 Countdown](outputs/engine_countdown.png)

## Results
* **Validation RMSE:** 12.79 cycles (early stopping at epoch 36)
* **Test RMSE (raw):** **15.10 cycles** across all 100 test engines
* **Test RMSE (capped at 125):** **13.56 cycles**

## How It Works
* **Dataset:** NASA C-MAPSS Turbofan Engine Degradation Simulation (`FD001`), containing 3 operating settings and 21 sensor readings per cycle.
* **Target Engineering:** Training RUL is computed as `max_cycle - current_cycle` per engine and capped at **125 cycles**, since engines show minimal degradation early in life.
* **Leakage Prevention:**
  * **Engine-level split (80/20):** 80 engines for training, 20 for validation—zero engines appear in both sets.
  * **Dynamic feature filtering:** Automatically detects and drops 7 constant features (`setting_3`, `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`, `sensor_19`) using training data only, keeping 17 informative features.
  * **Train-only scaling:** `MinMaxScaler` is fit exclusively on the training set before transforming validation and test sets.
* **Model:** A 2-layer PyTorch LSTM (hidden size 64, dropout 0.2) trained on 30-cycle sliding windows using MSE loss and Adam. Test evaluation uses only the final 30 cycles of each test engine.

## Quickstart
```bash
pip install -r requirements.txt
# Place train_FD001.txt, test_FD001.txt, and RUL_FD001.txt inside data/
python train.py
