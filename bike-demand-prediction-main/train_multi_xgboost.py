import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

DATA_PATH = Path("data/raw/vehicles_hour.csv")
OUT_DIR = Path("models")
METRICS_DIR = Path("results/metrics")
OUT_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)
df["dt"] = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
df = df.sort_values(["vehicle_type", "dt"]).reset_index(drop=True)

# Feature engineering theo từng vehicle_type (không trộn giữa các loại xe)
for lag in [1, 2, 3, 24, 168]:
    df[f"cnt_lag_{lag}"] = df.groupby("vehicle_type")["cnt"].shift(lag)

df["cnt_roll_mean_24"] = (
    df.groupby("vehicle_type")["cnt"]
    .transform(lambda s: s.shift(1).rolling(24, min_periods=1).mean())
)

vehicle_types = sorted(df["vehicle_type"].astype(str).unique().tolist())
df["vehicle_type"] = pd.Categorical(df["vehicle_type"], categories=vehicle_types)
df = df.dropna().reset_index(drop=True)

# Chia train / val / test theo mốc thời gian chung
unique_dt = np.sort(df["dt"].unique())
n = len(unique_dt)
train_end = unique_dt[int(n * 0.70)]
val_end = unique_dt[int(n * 0.85)]

train_df = df[df["dt"] <= train_end]
val_df = df[(df["dt"] > train_end) & (df["dt"] <= val_end)]
test_df = df[df["dt"] > val_end]

drop_cols = {"cnt", "casual", "registered", "dteday", "dt"}
feature_cols = [c for c in df.columns if c not in drop_cols]

X_train, y_train = train_df[feature_cols], train_df["cnt"]
X_val, y_val = val_df[feature_cols], val_df["cnt"]
X_test, y_test = test_df[feature_cols], test_df["cnt"]

model = XGBRegressor(
    n_estimators=400,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    enable_categorical=True,
    early_stopping_rounds=30,
    random_state=42,
    n_jobs=-1,
)
model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    verbose=False,
)

pred_test = np.clip(model.predict(X_test), 0, None)
rmse = float(np.sqrt(mean_squared_error(y_test, pred_test)))
mae = float(mean_absolute_error(y_test, pred_test))

print(f"Best iteration: {model.best_iteration} | Test RMSE: {rmse:.2f} | Test MAE: {mae:.2f}")

# Lưu metric tổng thể
(METRICS_DIR / "xgboost_multi_metrics.json").write_text(
    json.dumps({"rmse": rmse, "mae": mae, "best_iteration": int(model.best_iteration)}, indent=2),
    encoding="utf-8",
)

# Lỗi theo từng loại xe
test_eval = test_df[["vehicle_type"]].copy()
test_eval["y_true"] = y_test.values
test_eval["y_pred"] = pred_test
by_type = (
    test_eval.groupby("vehicle_type", observed=False)
    .apply(
        lambda g: pd.Series({
            "rmse": float(np.sqrt(mean_squared_error(g["y_true"], g["y_pred"]))),
            "mae": float(mean_absolute_error(g["y_true"], g["y_pred"])),
        }),
        include_groups=False,
    )
    .reset_index()
)
print(by_type)
by_type.to_csv(METRICS_DIR / "xgboost_multi_by_vehicle_type.csv", index=False)

joblib.dump(model, OUT_DIR / "best_model_xgboost_multi.pkl")
(OUT_DIR / "multi_feature_cols.json").write_text(
    json.dumps({"feature_cols": feature_cols, "vehicle_types": vehicle_types}, indent=2),
    encoding="utf-8",
)
print("Saved models/best_model_xgboost_multi.pkl")