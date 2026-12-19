from pathlib import Path
import pandas as pd

SRC_DIR = Path("data/external/munich")
OUT_PATH = Path("data/raw/vehicles_hour.csv")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

MAPPING = {
    "car": ["trips_miles.parquet", "trips_sharenow.parquet"],
    "bike": ["trips_mvgrad.parquet"],
    "scooter": ["trips_tier.parquet", "trips_voi.parquet"],
}

frames = []
for vtype, files in MAPPING.items():
    for fname in files:
        fpath = SRC_DIR / fname
        if not fpath.exists():
            print("Bỏ qua (chưa có):", fpath)
            continue
        df = pd.read_parquet(fpath, columns=["starttime"])
        ts_utc = pd.to_datetime(df["starttime"], unit="s", utc=True)
        dt_hour = ts_utc.dt.floor("h").dt.tz_convert("Europe/Berlin").dt.tz_localize(None)
        agg = (
            pd.DataFrame({"dt": dt_hour})
            .groupby("dt", as_index=False)
            .size()
            .rename(columns={"size": "cnt"})
        )
        agg["vehicle_type"] = vtype
        frames.append(agg)

if not frames:
    raise FileNotFoundError("Không tìm thấy file trips_*.parquet nào trong data/external/munich")

all_df = pd.concat(frames, ignore_index=True)
all_df = (
    all_df.groupby(["vehicle_type", "dt"], as_index=False)["cnt"]
    .sum()
    .sort_values(["vehicle_type", "dt"])
    .reset_index(drop=True)
)
all_df["dteday"] = all_df["dt"].dt.strftime("%Y-%m-%d")
all_df["hr"] = all_df["dt"].dt.hour
all_df = all_df[["vehicle_type", "dteday", "hr", "cnt"]]
all_df.to_csv(OUT_PATH, index=False)
print("Saved:", OUT_PATH, all_df.shape)