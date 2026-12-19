import json
import os
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"

VEHICLE_LABELS = {
    "car": "Ô tô",
    "scooter": "Xe máy",
    "bike": "Xe đạp",
}

VEHICLE_COLORS = {
    "car": "#4f46e5",
    "scooter": "#d97706",
    "bike": "#0284c7",
}

VEHICLE_BG_SOFT = {
    "car": "rgba(79, 70, 229, 0.10)",
    "scooter": "rgba(217, 119, 6, 0.10)",
    "bike": "rgba(2, 132, 199, 0.10)",
}

VEHICLE_ICONS = {
    "car": "🚗",
    "scooter": "🛵",
    "bike": "🚲",
}

ALLOWED_VEHICLES = ["car", "scooter", "bike"]

WEATHER_OPTIONS = {
    1: "Trời quang / ít mây",
    2: "Sương mù / nhiều mây",
    3: "Mưa nhẹ / mưa phùn",
    4: "Mưa rào / giông bão",
}

CITY_ALIASES = {
    "ha noi": ["Hanoi, VN", "Hanoi"],
    "hn": ["Hanoi, VN", "Hanoi"],
    "tp ho chi minh": ["Ho Chi Minh City, VN", "Saigon, VN"],
    "tp hcm": ["Ho Chi Minh City, VN", "Saigon, VN"],
    "tphcm": ["Ho Chi Minh City, VN", "Saigon, VN"],
    "hcm": ["Ho Chi Minh City, VN", "Saigon, VN"],
    "ho chi minh": ["Ho Chi Minh City, VN", "Saigon, VN"],
    "sai gon": ["Ho Chi Minh City, VN", "Saigon, VN"],
    "da nang": ["Da Nang, VN", "Danang, VN"],
    "hai phong": ["Haiphong, VN", "Hai Phong, VN"],
    "can tho": ["Can Tho, VN"],
    "ninh binh": ["Ninh Binh, VN"],
    "hoa lu": ["Ninh Binh, VN", "Hoa Lu, VN"],
    "tay hoa lu": ["Ninh Binh, VN", "Hoa Lu, VN"],
    "hue": ["Hue, VN"],
    "da lat": ["Da Lat, VN", "Dalat, VN"],
    "nha trang": ["Nha Trang, VN"],
}

st.set_page_config(
    page_title="Vehicle Demand Prediction",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def http_get_json(url: str, timeout: int = 10) -> dict:
    req = Request(url, headers={"User-Agent": "VehicleDemandApp/1.0"})
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_secret_owm_key() -> str:
    try:
        key = str(st.secrets.get("OPENWEATHER_API_KEY", "")).strip()
        if key:
            return key
    except Exception:
        pass
    return os.getenv("OPENWEATHER_API_KEY", "").strip()


def get_season_from_month(month: int) -> int:
    if month in (3, 4, 5):
        return 1
    if month in (6, 7, 8):
        return 2
    if month in (9, 10, 11):
        return 3
    return 4


def strip_vietnamese_accents(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFD", text)
    no_marks = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    return " ".join(no_marks.lower().split())


def build_city_candidates(city_name: str) -> list[str]:
    raw = " ".join(city_name.strip().split())
    key = strip_vietnamese_accents(raw)
    candidates: list[str] = []
    if key in CITY_ALIASES:
        candidates.extend(CITY_ALIASES[key])
    for item in [raw, key, f"{key}, VN"]:
        item = item.strip(" ,")
        if item and item not in candidates:
            candidates.append(item)
    return candidates


def map_openmeteo_code(code: int) -> tuple[int, str]:
    if code in (0, 1):
        return 1, "Trời quang / ít mây"
    if code in (2, 3, 45, 48):
        return 2, "Sương mù / nhiều mây"
    if code in (51, 53, 55, 61, 63, 80, 81):
        return 3, "Mưa nhẹ / mưa phùn"
    return 4, "Mưa rào / giông bão"


@st.cache_data(ttl=600)
def fetch_openweather_by_city(city_name: str, api_key: str) -> dict:
    city_q = quote(city_name.strip())
    url = (
        f"https://api.openweathermap.org/data/2.5/weather"
        f"?q={city_q}&appid={api_key}&units=metric&lang=vi"
    )
    data = http_get_json(url)
    weather_list = data.get("weather") or [{}]
    weather_id = int(weather_list[0].get("id", 801))
    desc = weather_list[0].get("description", "Nhiều mây")
    main = data.get("main", {})
    wind = data.get("wind", {})
    temp_c = float(main.get("temp", 24.0))
    hum_pct = int(round(float(main.get("humidity", 60.0))))
    wind_kmh = round(float(wind.get("speed", 3.0)) * 3.6, 1)
    if weather_id == 800:
        weathersit = 1
    elif 801 <= weather_id <= 804 or weather_id in (701, 711, 721, 741):
        weathersit = 2
    elif weather_id in (300, 301, 302, 500, 501, 520, 521):
        weathersit = 3
    else:
        weathersit = 4
    return {
        "name": data.get("name", city_name),
        "temp_c": round(temp_c, 1),
        "hum_pct": hum_pct,
        "wind_kmh": wind_kmh,
        "weathersit": weathersit,
        "desc": desc,
    }


@st.cache_data(ttl=600)
def fetch_openmeteo_by_city(city_name: str) -> dict:
    query_name = city_name.split(",")[0].strip()
    geo_params = urlencode({"name": query_name, "count": 5, "language": "vi", "format": "json"})
    geo = http_get_json(f"https://geocoding-api.open-meteo.com/v1/search?{geo_params}")
    results = geo.get("results") or []
    if not results:
        raise ValueError(f"Không tìm thấy thành phố '{city_name}'")
    loc = next((r for r in results if r.get("country_code") == "VN"), results[0])
    lat, lon = float(loc["latitude"]), float(loc["longitude"])
    display_name = loc.get("name", query_name)
    w_params = urlencode(
        {
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
            "timezone": "auto",
        }
    )
    data = http_get_json(f"https://api.open-meteo.com/v1/forecast?{w_params}")
    cur = data.get("current", {})
    temp_c = float(cur.get("temperature_2m", 24.0))
    hum_pct = int(round(float(cur.get("relative_humidity_2m", 60.0))))
    wind_kmh = round(float(cur.get("wind_speed_10m", 10.0)), 1)
    code = int(cur.get("weather_code", 1))
    weathersit, desc = map_openmeteo_code(code)
    return {
        "name": display_name,
        "temp_c": round(temp_c, 1),
        "hum_pct": hum_pct,
        "wind_kmh": wind_kmh,
        "weathersit": weathersit,
        "desc": desc,
    }


def fetch_weather_smart(city: str, api_key: str) -> dict:
    candidates = build_city_candidates(city)
    last_err = None
    for candidate in candidates:
        try:
            if api_key:
                return fetch_openweather_by_city(candidate, api_key)
            return fetch_openmeteo_by_city(candidate)
        except Exception as e:
            last_err = e
    raise ValueError(f"Không tìm thấy '{city}'. Thử gõ tên tỉnh/thành phố hoặc kèm mã nước (VD: Hue, VN).") from last_err


def handle_fetch_weather():
    city = str(st.session_state.get("city_query", "")).strip()
    if not city:
        st.session_state["weather_error"] = "Nhập tên thành phố trước."
        return
    api_key = get_secret_owm_key()
    try:
        w = fetch_weather_smart(city, api_key)
        st.session_state["temp_c"] = float(np.clip(w["temp_c"], 5.0, 42.0))
        st.session_state["hum_pct"] = int(np.clip(w["hum_pct"], 10, 100))
        st.session_state["wind_kmh"] = float(w["wind_kmh"])
        st.session_state["weathersit"] = int(w["weathersit"])
        st.session_state["weather_badge"] = f"{w['name']}: {w['temp_c']:.1f}°C · {w['desc']}"
        st.session_state["weather_error"] = ""
    except Exception as e:
        st.session_state["weather_error"] = f"Không lấy được thời tiết: {e}"


@st.cache_resource
def load_artifacts():
    multi_model_path = MODELS_DIR / "best_model_xgboost_multi.pkl"
    meta_path = MODELS_DIR / "multi_feature_cols.json"
    single_model_path = MODELS_DIR / "best_model_xgboost.pkl"
    if multi_model_path.exists() and meta_path.exists():
        model = joblib.load(multi_model_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return model, meta, True
    if single_model_path.exists():
        model = joblib.load(single_model_path)
        return model, {"feature_cols": [], "vehicle_types": ALLOWED_VEHICLES}, False
    raise FileNotFoundError("Không tìm thấy file mô hình trong thư mục models/.")


@st.cache_data
def load_raw_data():
    multi_csv = DATA_DIR / "raw" / "vehicles_hour.csv"
    raw_csv = DATA_DIR / "raw" / "hour.csv"
    path = multi_csv if multi_csv.exists() else raw_csv
    df = pd.read_csv(path)
    if "vehicle_type" not in df.columns:
        df["vehicle_type"] = "bike"
    if "dteday" in df.columns and "hr" in df.columns:
        df["dt"] = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    else:
        df["dt"] = pd.RangeIndex(len(df))
    return df


try:
    model, meta, is_multi = load_artifacts()
    df_raw = load_raw_data()
except Exception as e:
    st.error(f"Lỗi khi tải mô hình hoặc dữ liệu: {e}")
    st.stop()

st.session_state.setdefault("city_query", "Hà Nội")
st.session_state.setdefault("temp_c", 22.0)
st.session_state.setdefault("hum_pct", 55)
st.session_state.setdefault("wind_kmh", 10.0)
st.session_state.setdefault("weathersit", 2)
st.session_state.setdefault("weather_badge", "Hà Nội: Sương mù / nhiều mây")
st.session_state.setdefault("weather_error", "")

raw_options = meta.get("vehicle_types") or sorted(df_raw["vehicle_type"].dropna().astype(str).unique().tolist())
vehicle_options = [v for v in ALLOWED_VEHICLES if v in raw_options] or ALLOWED_VEHICLES
st.session_state.setdefault("vehicle_type", vehicle_options[0])
selected_vehicle = st.session_state["vehicle_type"]
if selected_vehicle not in vehicle_options:
    selected_vehicle = vehicle_options[0]
    st.session_state["vehicle_type"] = selected_vehicle

accent_color = VEHICLE_COLORS.get(selected_vehicle, "#0284c7")
accent_soft = VEHICLE_BG_SOFT.get(selected_vehicle, "rgba(2, 132, 199, 0.10)")
veh_icon = VEHICLE_ICONS.get(selected_vehicle, "🚦")
mode_badge = "XGBoost Đa loại xe Sẵn sàng" if is_multi else "XGBoost Sẵn sàng"

st.markdown(
    f"""
    <style>
        .stApp {{
            background: linear-gradient(180deg, #eef2f9 0%, #f8fafc 45%, #f1f5f9 100%);
            color: #0f172a;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }}
        [data-testid="stHeader"] {{ background: transparent; }}
        .block-container {{
            padding-top: 0.9rem;
            padding-bottom: 1.8rem;
            padding-left: 1.6rem !important;
            padding-right: 1.6rem !important;
            max-width: 100% !important;
        }}
        .top-bar {{
            background: linear-gradient(135deg, #ffffff 0%, #f8fbff 100%);
            border: 1px solid #e2e8f0;
            border-left: 5px solid {accent_color};
            border-radius: 16px;
            padding: 16px 24px;
            margin-bottom: 14px;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
        }}
        .brand-wrap {{ display: flex; align-items: center; gap: 14px; }}
        .brand-icon {{
            width: 48px; height: 48px; border-radius: 14px;
            background: linear-gradient(135deg, {accent_color} 0%, #0f172a 140%);
            color: #ffffff; display: flex; align-items: center; justify-content: center;
            font-size: 1.45rem;
        }}
        .brand-title {{ font-size: 1.28rem; font-weight: 800; color: #0f172a; margin: 0; }}
        .brand-sub {{ font-size: 0.82rem; color: #64748b; margin: 2px 0 0 0; }}
        .badge-row {{ display: flex; flex-wrap: wrap; gap: 8px; }}
        .badge-pill {{
            padding: 6px 14px; border-radius: 9999px;
            font-size: 0.78rem; font-weight: 600;
        }}
        .badge-green {{ background: #ecfdf5; border: 1px solid #a7f3d0; color: #047857; }}
        .badge-accent {{ background: {accent_soft}; border: 1px solid {accent_color}44; color: {accent_color}; }}
        .kpi-card {{
            background: #ffffff; border: 1px solid #e2e8f0;
            border-top: 4px solid var(--kpi-color, {accent_color});
            border-radius: 16px; padding: 18px 20px;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            margin-bottom: 14px;
        }}
        .kpi-head {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; }}
        .kpi-label {{ font-size: 0.72rem; font-weight: 700; text-transform: uppercase; color: #64748b; }}
        .kpi-icon-box {{
            width: 34px; height: 34px; border-radius: 10px;
            display: flex; align-items: center; justify-content: center;
            background: var(--kpi-bg, #f1f5f9);
        }}
        .kpi-value {{ font-size: 1.85rem; font-weight: 800; color: #0f172a; line-height: 1.15; margin-bottom: 4px; }}
        .kpi-sub {{ font-size: 0.8rem; color: #64748b; }}
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background: #ffffff; border: 1px solid #e2e8f0 !important;
            border-radius: 16px !important;
        }}
        div.stButton > button {{
            background-color: {accent_color}; color: #ffffff; border: none;
            border-radius: 10px; font-weight: 600; padding: 0.48rem 1rem;
        }}
        .mini-stat-bar {{ display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 12px; }}
        .mini-stat {{
            background: #f8fafc; border: 1px solid #e2e8f0;
            border-radius: 10px; padding: 8px 14px; font-size: 0.82rem; color: #334155;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="top-bar">
        <div class="brand-wrap">
            <div class="brand-icon">{veh_icon}</div>
            <div>
                <p class="brand-title">Vehicle Demand Prediction</p>
                <p class="brand-sub">Hệ thống dự báo nhu cầu thuê xe 24 giờ tới — Giao diện phân tích đa phương tiện</p>
            </div>
        </div>
        <div class="badge-row">
            <span class="badge-pill badge-green">● {st.session_state['weather_badge']}</span>
            <span class="badge-pill badge-accent">● {mode_badge}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.container(border=True):
    r1_c1, r1_c2, r1_c3, r1_c4, r1_c5 = st.columns([1.2, 1.8, 1.15, 1.1, 0.95], vertical_alignment="bottom")
    with r1_c1:
        vehicle_type = st.selectbox(
            "Loại xe",
            options=vehicle_options,
            format_func=lambda x: f"{VEHICLE_ICONS.get(x, '')}  {VEHICLE_LABELS.get(x, x)}",
            key="vehicle_type",
        )
    with r1_c2:
        st.text_input("Tỉnh / Thành phố", key="city_query", placeholder="VD: Hà Nội, Ninh Bình, TP.HCM...")
    with r1_c3:
        st.button("☁️ Lấy thời tiết", use_container_width=True, on_click=handle_fetch_weather)
    with r1_c4:
        forecast_date = st.date_input("Ngày bắt đầu", value=datetime.now().date())
    with r1_c5:
        start_hr = st.selectbox("Giờ bắt đầu", options=list(range(24)), index=datetime.now().hour, format_func=lambda h: f"{h:02d}:00")

    r2_c1, r2_c2, r2_c3, r2_c4, r2_c5 = st.columns([1.6, 1.6, 1.6, 0.85, 0.75], vertical_alignment="center")
    with r2_c1:
        temp_c = st.slider("Nhiệt độ (°C)", 5.0, 42.0, step=0.5, key="temp_c")
    with r2_c2:
        hum_pct = st.slider("Độ ẩm (%)", 10, 100, step=1, key="hum_pct")
    with r2_c3:
        weathersit = st.selectbox("Điều kiện thời tiết", options=[1, 2, 3, 4], format_func=lambda x: WEATHER_OPTIONS[x], key="weathersit")
    with r2_c4:
        workingday = st.checkbox("Ngày làm việc", value=forecast_date.weekday() < 5)
    with r2_c5:
        holiday = st.checkbox("Ngày lễ", value=False)

    if st.session_state.get("weather_error"):
        st.warning(st.session_state["weather_error"])

df_veh = df_raw[df_raw["vehicle_type"] == vehicle_type].sort_values("dt")
if pd.api.types.is_datetime64_any_dtype(df_veh["dt"]) and not df_veh.empty:
    max_hist_dt = df_veh["dt"].max()
    start_dt_check = datetime(forecast_date.year, forecast_date.month, forecast_date.day, start_hr, 0)
    if abs((start_dt_check - max_hist_dt).days) > 7:
        st.caption(
            f"Lưu ý: dữ liệu lịch sử kết thúc ở {max_hist_dt:%Y-%m-%d %H:%M}; lag/rolling 24h đang trượt từ mốc cuối này."
        )

recent_cnt = df_veh["cnt"].tail(168).tolist() if len(df_veh) >= 168 else (df_veh["cnt"].tolist() or [100.0])
last_instant = int(df_veh["instant"].iloc[-1]) if ("instant" in df_veh.columns and not df_veh.empty) else 0

temp_norm = float(np.clip((temp_c + 8.0) / 47.0, 0.0, 1.0))
hum_norm = float(np.clip(hum_pct / 100.0, 0.0, 1.0))
wind_norm = float(np.clip(st.session_state["wind_kmh"] / 67.0, 0.0, 1.0))

feature_cols = meta.get("feature_cols") or [
    "season", "yr", "mnth", "hr", "holiday", "weekday",
    "workingday", "weathersit", "temp", "atemp", "hum", "windspeed",
]
categories = meta.get("vehicle_types") or raw_options or ALLOWED_VEHICLES

start_dt = datetime(forecast_date.year, forecast_date.month, forecast_date.day, start_hr, 0)
rows = []
rolling_buf = list(recent_cnt)
fallback_errors = []

for i in range(24):
    cur_dt = start_dt + timedelta(hours=i)
    lag_1 = float(rolling_buf[-1])
    lag_2 = float(rolling_buf[-2]) if len(rolling_buf) >= 2 else lag_1
    lag_3 = float(rolling_buf[-3]) if len(rolling_buf) >= 3 else lag_1
    lag_24 = float(rolling_buf[-24]) if len(rolling_buf) >= 24 else lag_1
    lag_168 = float(rolling_buf[-168]) if len(rolling_buf) >= 168 else lag_24
    roll_24 = float(np.mean(rolling_buf[-24:])) if rolling_buf else lag_1

    row = {
        "instant": last_instant + i,
        "season": get_season_from_month(cur_dt.month),
        "yr": 1,
        "mnth": cur_dt.month,
        "hr": cur_dt.hour,
        "holiday": int(holiday),
        "weekday": cur_dt.weekday(),
        "workingday": int(workingday) if not holiday else 0,
        "weathersit": weathersit,
        "temp": temp_norm,
        "atemp": temp_norm,
        "hum": hum_norm,
        "windspeed": wind_norm,
        "cnt_lag_1": lag_1,
        "cnt_lag_2": lag_2,
        "cnt_lag_3": lag_3,
        "cnt_lag_24": lag_24,
        "cnt_lag_168": lag_168,
        "cnt_roll_mean_24": roll_24,
        "vehicle_type": vehicle_type,
    }

    input_df = pd.DataFrame([{col: row.get(col, 0.0) for col in feature_cols}])
    for col in input_df.columns:
        if col != "vehicle_type":
            input_df[col] = pd.to_numeric(input_df[col], errors="coerce").fillna(0.0)
    if "vehicle_type" in input_df.columns:
        input_df["vehicle_type"] = pd.Categorical(input_df["vehicle_type"], categories=categories)

    try:
        pred = float(np.clip(model.predict(input_df)[0], 0.0, None))
    except Exception as e:
        fallback_errors.append(str(e))
        pred = lag_24

    pred_int = int(round(pred))
    rolling_buf.append(pred)
    label_str = (
        f"{cur_dt.hour:02d}:00"
        if (i > 0 and cur_dt.hour != 0)
        else f"{cur_dt.hour:02d}:00 ({cur_dt.strftime('%d/%m')})"
    )
    rows.append({"dt": cur_dt, "time_label": label_str, "short_time": f"{cur_dt.hour:02d}:00", "pred": pred_int})

if fallback_errors:
    st.warning(f"Một số khung giờ dùng dự phòng (lag_24) do lỗi model.predict: {fallback_errors[0]}")

forecast_df = pd.DataFrame(rows)
start_val = int(forecast_df["pred"].iloc[0])
total_val = int(forecast_df["pred"].sum())
avg_val = int(round(forecast_df["pred"].mean()))
peak_idx = int(forecast_df["pred"].idxmax())
peak_val = int(forecast_df.loc[peak_idx, "pred"])
peak_time = forecast_df.loc[peak_idx, "short_time"]
low_idx = int(forecast_df["pred"].idxmin())
low_val = int(forecast_df.loc[low_idx, "pred"])
low_time = forecast_df.loc[low_idx, "short_time"]
veh_name = VEHICLE_LABELS.get(vehicle_type, vehicle_type)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""<div class="kpi-card" style="--kpi-color: {accent_color}; --kpi-bg: {accent_soft};">
            <div class="kpi-head"><span class="kpi-label">Thời điểm bắt đầu ({veh_name})</span><span class="kpi-icon-box">⏱️</span></div>
            <div class="kpi-value">{start_val:,} lượt</div>
            <div class="kpi-sub">Lúc {start_hr:02d}:00 · Ngày {forecast_date.strftime('%d/%m/%Y')}</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""<div class="kpi-card" style="--kpi-color: #d97706; --kpi-bg: #fef3c7;">
            <div class="kpi-head"><span class="kpi-label">Giờ cao điểm</span><span class="kpi-icon-box">🔥</span></div>
            <div class="kpi-value" style="color:#d97706;">{peak_time} ({peak_val:,})</div>
            <div class="kpi-sub">Đỉnh nhu cầu trong chu kỳ 24 giờ</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""<div class="kpi-card" style="--kpi-color: #059669; --kpi-bg: #d1fae5;">
            <div class="kpi-head"><span class="kpi-label">Tổng 24 giờ tới</span><span class="kpi-icon-box">📊</span></div>
            <div class="kpi-value">{total_val:,} lượt</div>
            <div class="kpi-sub" style="color:#059669;font-weight:600;">Trung bình ~{avg_val:,} lượt/giờ</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""<div class="kpi-card" style="--kpi-color: #0d9488; --kpi-bg: #ccfbf1;">
            <div class="kpi-head"><span class="kpi-label">Nhiệt độ áp dụng</span><span class="kpi-icon-box">🌤️</span></div>
            <div class="kpi-value">{temp_c:.1f}°C</div>
            <div class="kpi-sub">{WEATHER_OPTIONS[weathersit]} · Độ ẩm {hum_pct}%</div>
        </div>""",
        unsafe_allow_html=True,
    )

with st.container(border=True):
    tab_chart, tab_table = st.tabs([f"📈 Biểu đồ 24h — {veh_name}", f"📋 Bảng chi tiết — {veh_name}"])

    with tab_chart:
        st.markdown(
            f"""<div class="mini-stat-bar">
                <div class="mini-stat">Phương tiện: <b>{veh_name}</b></div>
                <div class="mini-stat">Cao nhất: <b>{peak_val:,} lượt</b> ({peak_time})</div>
                <div class="mini-stat">Thấp nhất: <b>{low_val:,} lượt</b> ({low_time})</div>
                <div class="mini-stat">Trung bình: <b>{avg_val:,} lượt/giờ</b></div>
            </div>""",
            unsafe_allow_html=True,
        )
        point_colors = ["#f59e0b" if i == peak_idx else accent_color for i in range(len(forecast_df))]
        point_sizes = [13 if (i == peak_idx or i == 0) else 7 for i in range(len(forecast_df))]
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=forecast_df["time_label"],
                y=forecast_df["pred"],
                mode="lines+markers",
                name=veh_name,
                line=dict(color=accent_color, width=3.2, shape="spline"),
                fill="tozeroy",
                fillcolor=accent_soft,
                marker=dict(size=point_sizes, color=point_colors, line=dict(color="#ffffff", width=2)),
                hovertemplate="<b>%{x}</b><br>Dự báo: %{y:,} lượt<extra></extra>",
            )
        )
        fig.update_layout(
            template="plotly_white",
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            xaxis=dict(gridcolor="#f1f5f9", tickangle=-30, tickfont=dict(color="#475569", size=11)),
            yaxis=dict(
                gridcolor="#e2e8f0",
                rangemode="tozero",
                tickfont=dict(color="#475569", size=11),
                title=dict(text="Lượt thuê dự báo", font=dict(color="#334155", size=12)),
            ),
            hovermode="x unified",
            height=430,
            margin=dict(l=16, r=16, t=16, b=16),
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab_table:
        st.markdown(f"**Bảng dự báo chi tiết 24 khung giờ — {veh_name}**")
        table_df = forecast_df[["time_label", "pred"]].copy()
        table_df.columns = ["Khung giờ", "Lượt thuê dự báo"]

        def get_level(row_idx: int, val: int) -> str:
            if row_idx == peak_idx:
                return "🔥 Cao điểm"
            if row_idx == 0:
                return "📍 Hiện tại"
            if peak_val > 0 and val >= peak_val * 0.75:
                return "🟠 Cao"
            if peak_val > 0 and val <= peak_val * 0.48:
                return "🔵 Thấp"
            return "🟢 Bình thường"

        table_df["Mức độ"] = [get_level(i, v) for i, v in enumerate(forecast_df["pred"])]
        table_df["So với đỉnh (%)"] = [round((v / peak_val) * 100) if peak_val > 0 else 0 for v in forecast_df["pred"]]
        st.dataframe(
            table_df,
            use_container_width=True,
            hide_index=True,
            height=460,
            column_config={
                "Khung giờ": st.column_config.TextColumn(width="small"),
                "Lượt thuê dự báo": st.column_config.NumberColumn(format="%d lượt", width="small"),
                "Mức độ": st.column_config.TextColumn(width="small"),
                "So với đỉnh (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d%%", width="medium"),
            },
        )