import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

raw_path = "data/raw/hour.csv"
out_path = "data/raw/vehicles_hour.csv"

df = pd.read_csv(raw_path)

# Cấu hình hệ số giả lập theo từng loại xe (chỉ dùng để test pipeline)
vehicle_profiles = {
    "bike":    {"base": 1.00, "peak_hr": 1.15, "rain_mult": 0.70},
    "scooter": {"base": 1.20, "peak_hr": 1.30, "rain_mult": 0.85},
    "car":     {"base": 0.90, "peak_hr": 1.10, "rain_mult": 1.05},
}

is_peak = df["hr"].isin([7, 8, 9, 17, 18, 19])
is_rain = df["weathersit"] >= 3

parts = []
for vtype, cfg in vehicle_profiles.items():
    temp_df = df.copy()
    peak_factor = np.where(is_peak, cfg["peak_hr"], 1.0)
    rain_factor = np.where(is_rain, cfg["rain_mult"], 1.0)
    noise = np.clip(rng.normal(1.0, 0.08, size=len(temp_df)), 0.5, 1.5)

    mult = np.clip(cfg["base"] * peak_factor * rain_factor * noise, 0.1, None)

    for col in ["casual", "registered", "cnt"]:
        if col in temp_df.columns:
            temp_df[col] = np.round(temp_df[col] * mult).astype(int)

    if {"casual", "registered", "cnt"}.issubset(temp_df.columns):
        temp_df["cnt"] = temp_df["casual"] + temp_df["registered"]

    temp_df["vehicle_type"] = vtype
    parts.append(temp_df)

out_df = pd.concat(parts, ignore_index=True)

# Sắp xếp đúng thứ tự thời gian để tránh trộn dòng khi làm lag/rolling
if "dteday" in out_df.columns:
    out_df["_dt"] = pd.to_datetime(out_df["dteday"])
    sort_cols = ["vehicle_type", "_dt"] + (["hr"] if "hr" in out_df.columns else [])
    out_df = out_df.sort_values(sort_cols).drop(columns=["_dt"]).reset_index(drop=True)
elif "hr" in out_df.columns:
    out_df = out_df.sort_values(["vehicle_type", "hr"]).reset_index(drop=True)

out_df.to_csv(out_path, index=False)

print("Saved:", out_path, out_df.shape)
print(out_df["vehicle_type"].value_counts())