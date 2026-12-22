import os
import json
import time
import math
import sqlite3
import warnings
import xml.etree.ElementTree as ET
from io import BytesIO
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon
from matplotlib import transforms
import matplotlib.dates as mdates
from matplotlib.dates import DateFormatter

warnings.filterwarnings("ignore")

os.makedirs("static/images", exist_ok=True)
os.makedirs("cache/esri_gray_tiles", exist_ok=True)

DB_PATH = "history.db"
MACAU_TZ = ZoneInfo("Asia/Macau")

LON_LIM = (113.40, 113.64)
LAT_LIM = (22.06, 22.25)

GRAY_TILE_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}"
SMG_XML_URL = "https://xml.smg.gov.mo/c_actualweather.xml"
HENGQIN_JSON_URL = "https://cdn.dsmg.gov.mo/uploads/weather/zh-MO/hengqinActualWeather.json"

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "PingFang SC",
    "Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Sans CJK TC",
    "WenQuanYi Micro Hei", "WenQuanYi Zen Hei", "Arial Unicode MS",
]
plt.rcParams["axes.unicode_minus"] = False

STATION_COORDS = {
    # 澳門與大橋
    "紀念孫中山公園": {"lat": 22.216088, "lon": 113.544967},
    "黑沙環": {"lat": 22.207104, "lon": 113.560261},
    "大炮臺": {"lat": 22.196739, "lon": 113.542226},
    "外港碼頭": {"lat": 22.196783, "lon": 113.558233},
    "媽閣": {"lat": 22.185970, "lon": 113.530564},
    "大潭山": {"lat": 22.158936, "lon": 113.568968},
    "東亞運大馬路": {"lat": 22.155145, "lon": 113.542488},
    "澳門大學": {"lat": 22.131157, "lon": 113.546909},
    "九澳": {"lat": 22.134651, "lon": 113.580201},
    "路環": {"lat": 22.117241, "lon": 113.551101},
    "友誼大橋北": {"lat": 22.190346, "lon": 113.563335},
    "友誼大橋南": {"lat": 22.180513, "lon": 113.563346},
    "澳門大橋北": {"lat": 22.188002, "lon": 113.573184},
    "澳門大橋南": {"lat": 22.173380, "lon": 113.573100},
    "嘉樂庇總督大橋": {"lat": 22.179965, "lon": 113.545396},
    "西灣大橋": {"lat": 22.175653, "lon": 113.534625},
    "蓮花大橋": {"lat": 22.139996, "lon": 113.549312},
    # 橫琴站點
    "橫琴東": {"lat": 22.128889, "lon": 113.528056},
    "橫琴大橋": {"lat": 22.162778, "lon": 113.512500},
    "芒洲濕地公園": {"lat": 22.163056, "lon": 113.436389},
    "二井灣": {"lat": 22.121111, "lon": 113.455833},
    "中心溝": {"lat": 22.133889, "lon": 113.483333},
    "橫琴西": {"lat": 22.098333, "lon": 113.466667},
    "長灣隧道南": {"lat": 22.083056, "lon": 113.524444},
}

BRIDGE_STATIONS = [
    "友誼大橋北", "友誼大橋南", "澳門大橋北", "澳門大橋南",
    "嘉樂庇總督大橋", "西灣大橋", "蓮花大橋",
]
HENGQIN_STATIONS = {
    "橫琴東", "橫琴大橋", "芒洲濕地公園", "二井灣",
    "中心溝", "橫琴西", "長灣隧道南",
}
HENGQIN_ALLOWED_KEYS = {
    "temp_now", "temp_max", "temp_min", "humidity", "wind_speed", "wind_dir",
}

# ==========================================
# Esri 灰白底圖快取與拼圖
# ==========================================
def _deg2num(lat_deg, lon_deg, zoom):
    lat_rad = math.radians(lat_deg)
    n = 2.0 ** zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile

def _num2deg(xtile, ytile, zoom):
    n = 2.0 ** zoom
    lon_deg = xtile / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * ytile / n)))
    lat_deg = math.degrees(lat_rad)
    return lat_deg, lon_deg

def _fetch_gray_tile(z, x, y, timeout=10):
    cache_file = f"cache/esri_gray_tiles/{z}_{x}_{y}.png"
    if os.path.exists(cache_file):
        return Image.open(cache_file).convert("RGBA")
    url = GRAY_TILE_URL.format(z=z, y=y, x=x)
    r = requests.get(url, headers={"User-Agent": "MMC-Weather/1.0"}, timeout=timeout)
    r.raise_for_status()
    img = Image.open(BytesIO(r.content)).convert("RGBA")
    gray = img.convert("L")
    soft = Image.fromarray(
        np.clip(np.asarray(gray, dtype=np.float32) * 0.92 + 18, 0, 255).astype(np.uint8)
    )
    out = Image.merge("RGBA", (soft, soft, soft, img.split()[3]))
    out.save(cache_file)
    return out

def build_gray_basemap(lon_lim=LON_LIM, lat_lim=LAT_LIM, zoom=12):
    lon_min, lon_max = lon_lim
    lat_min, lat_max = lat_lim
    x_min, y_max = _deg2num(lat_min, lon_min, zoom)
    x_max, y_min = _deg2num(lat_max, lon_max, zoom)

    tile_size = 256
    cols = x_max - x_min + 1
    rows = y_max - y_min + 1
    canvas = Image.new("RGBA", (cols * tile_size, rows * tile_size))

    for ix, x in enumerate(range(x_min, x_max + 1)):
        for iy, y in enumerate(range(y_min, y_max + 1)):
            try:
                tile = _fetch_gray_tile(zoom, x, y)
                canvas.paste(tile, (ix * tile_size, iy * tile_size))
            except Exception as e:
                print(f"⚠️ 灰白瓦片 {zoom}/{x}/{y} 抓取失敗: {e}")

    top_lat, left_lon = _num2deg(x_min, y_min, zoom)
    bot_lat, right_lon = _num2deg(x_max + 1, y_max + 1, zoom)
    return np.asarray(canvas), [left_lon, right_lon, bot_lat, top_lat]

print("正在載入 Esri 灰白底圖...")
GRAY_IMG, GRAY_EXTENT = build_gray_basemap(LON_LIM, LAT_LIM, zoom=12)

def draw_base_map(ax):
    ax.figure.patch.set_facecolor("white")
    ax.imshow(GRAY_IMG, extent=GRAY_EXTENT, origin="upper", zorder=1)
    ax.set_xlim(*LON_LIM)
    ax.set_ylim(*LAT_LIM)
    ax.set_axis_off()

# ==========================================
# 資料庫管理
# ==========================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS weather_history
                 (time_str TEXT, timestamp REAL, station TEXT,
                  temp REAL, humidity REAL, wind_speed REAL, rain REAL)""")
    conn.commit()
    conn.close()

def save_to_db(stations, current_time_str):
    conn = sqlite3.connect(DB_PATH, timeout=10)
    c = conn.cursor()
    today_str = datetime.now(MACAU_TZ).strftime("%Y-%m-%d")
    c.execute("DELETE FROM weather_history WHERE time_str NOT LIKE ?", (today_str + "%",))

    try:
        dt_obj = datetime.strptime(current_time_str, "%Y-%m-%d %H:%M").replace(tzinfo=MACAU_TZ)
        now_ts = dt_obj.timestamp()
    except Exception:
        now_ts = time.time()

    for name, data in stations.items():
        is_hengqin = name in HENGQIN_STATIONS
        rain_val = None if is_hengqin else data.get("rain_h")
        if any(data.get(k) is not None for k in ["temp_now", "humidity", "wind_speed"]) or (rain_val is not None):
            c.execute("""INSERT INTO weather_history
                         (time_str, timestamp, station, temp, humidity, wind_speed, rain)
                         VALUES (?, ?, ?, ?, ?, ?, ?)""",
                      (current_time_str, now_ts, name,
                       data.get("temp_now"), data.get("humidity"),
                       data.get("wind_speed"), rain_val))
    conn.commit()
    conn.close()

# ==========================================
# 折線圖與柱狀圖批量生成（無該要素資料則不生成）
# ==========================================
def generate_all_line_charts(update_time_str):
    conn = sqlite3.connect(DB_PATH, timeout=10)
    df = pd.read_sql_query("SELECT * FROM weather_history ORDER BY timestamp", conn)
    conn.close()
    if df.empty:
        return

    df["datetime"] = pd.to_datetime(df["time_str"])
    for station_name in STATION_COORDS.keys():
        st_df = df[df["station"] == station_name]
        if st_df.empty:
            continue

        is_bridge = station_name in BRIDGE_STATIONS
        is_hengqin = station_name in HENGQIN_STATIONS
        if is_bridge:
            metrics = ["wind_speed"]
        elif is_hengqin:
            metrics = ["temp", "humidity", "wind_speed"]
        else:
            metrics = ["temp", "humidity", "wind_speed", "rain"]

        for col in metrics:
            if col not in st_df.columns:
                continue
            valid_df = st_df.dropna(subset=[col])
            out_path = f"static/images/line_{station_name}_{col}.png"
            if valid_df.empty:
                if os.path.exists(out_path):
                    os.remove(out_path)
                continue

            fig, ax = plt.subplots(figsize=(14, 6))
            fig.patch.set_facecolor("white")
            if col == "rain":
                ax.bar(valid_df["datetime"], valid_df[col], width=pd.Timedelta(minutes=4), color="blue", alpha=0.8)
            else:
                line_color = "red" if col == "temp" else ("skyblue" if col == "humidity" else "black")
                ax.plot(valid_df["datetime"], valid_df[col], linewidth=1.5, color=line_color, marker="o", markersize=3)
            ymin, ymax = ax.get_ylim()
            y_buffer = (ymax - ymin) * 0.15 if ymax != ymin else 1
            new_ymin = (ymin - y_buffer) if col == "temp" else max(0, ymin - y_buffer)
            ax.set_ylim(new_ymin, ymax + y_buffer)
            ax.grid(True, linestyle="--", color="gray", alpha=0.6)
            ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 2)))
            ax.xaxis.set_major_formatter(DateFormatter("%HH"))
            today_start = pd.Timestamp(datetime.now(MACAU_TZ).date())
            ax.set_xlim(today_start, today_start + pd.Timedelta(days=1))
            ax.text(0.01, 0.98, station_name, transform=ax.transAxes, fontsize=14, va="top", ha="left")
            ax.text(0.99, 0.98, f"更新時間 Update Time: {update_time_str}", transform=ax.transAxes, fontsize=14, va="top", ha="right")
            plt.tight_layout()
            plt.savefig(out_path, dpi=110, bbox_inches="tight")
            plt.close(fig)

# ==========================================
# 抓取 SMG XML + 橫琴 JSON（僅保留允許欄位）
# ==========================================
def merge_hengqin_json(stations, url=HENGQIN_JSON_URL):
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        resp.raise_for_status()
        payload = resp.json()
        block = payload.get("hengqinActualWeather", {})
        for s in block.get("stations", []):
            name = (s.get("name") or "").strip()
            if name not in HENGQIN_STATIONS or name not in stations:
                continue

            lat = pd.to_numeric(s.get("latitude"), errors="coerce")
            lon = pd.to_numeric(s.get("longitude"), errors="coerce")
            if pd.notna(lat):
                stations[name]["lat"] = float(lat)
            if pd.notna(lon):
                stations[name]["lon"] = float(lon)

            temp = s.get("temperatureDetailValueDecimal")
            if temp is None:
                temp = s.get("temperatureDecimal")
            tmax = s.get("temperatureDailyMax")
            tmin = s.get("temperatureDailyMin")
            wdir = s.get("windDirectionValue") or s.get("windDirectionSLug")

            # 橫琴站點只寫入：氣溫、最高氣溫、最低氣溫、相對濕度、風速、風向
            stations[name]["temp_now"] = float(temp) if temp is not None else None
            stations[name]["temp_max"] = float(tmax) if tmax is not None else None
            stations[name]["temp_min"] = float(tmin) if tmin is not None else None
            stations[name]["humidity"] = float(s["humidity"]) if s.get("humidity") is not None else None
            stations[name]["wind_speed"] = float(s["windSpeed"]) if s.get("windSpeed") is not None else None
            stations[name]["wind_dir"] = str(wdir).strip().upper() if wdir else None
            stations[name]["gust_speed"] = None
            stations[name]["rain_h"] = None
            stations[name]["rain_d"] = None
    except Exception as e:
        print(f"⚠️ 橫琴 JSON 抓取失敗（保留 SMG 站點）: {e}")

def update_weather_data(show_in_notebook=False):
    res = requests.get(SMG_XML_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
    res.raise_for_status()
    root = ET.fromstring(res.content)

    pub_date_node = root.find(".//SysPubdate")
    if pub_date_node is None or not pub_date_node.text:
        raise RuntimeError("找不到 XML 中的 SysPubdate 標籤")
    update_time_str = pub_date_node.text.strip()

    stations = {name: coords.copy() for name, coords in STATION_COORDS.items()}

    def clean_name(n):
        return n.replace("市政", "").replace("氣象站", "").replace("站", "").strip()

    def get_val(el):
        if el is None:
            return None
        for t in ["dValue", "Value"]:
            v = el.find(f".//{t}")
            if v is not None and v.text:
                try:
                    return float(v.text)
                except Exception:
                    pass
        return None

    for st in root.findall(".//WeatherReport/station"):
        n_node = st.find("stationname")
        if n_node is None:
            continue
        x_name = clean_name(
            n_node.text.strip()
            .replace("纪", "紀").replace("孙", "孫").replace("园", "園")
            .replace("台", "臺").replace("妈", "媽").replace("阁", "閣")
            .replace("东", "東").replace("运", "運").replace("学", "學")
            .replace("莲", "蓮").replace("桥", "橋")
        )
        m_key = next((k for k in STATION_COORDS if k not in HENGQIN_STATIONS and (clean_name(k) in x_name or x_name in clean_name(k))), None)
        if not m_key:
            continue

        stations[m_key]["temp_max"] = get_val(st.find("Temperature_daily_max"))
        stations[m_key]["temp_now"] = get_val(st.find("Temperature"))
        stations[m_key]["temp_min"] = get_val(st.find("Temperature_daily_min"))
        stations[m_key]["humidity"] = get_val(st.find("Humidity"))

        h_rain, d_rain = 0.0, 0.0
        for el in st.findall("Rainfall"):
            type_node = el.find("Type")
            if type_node is not None and type_node.text:
                r_type = type_node.text.strip()
                val = get_val(el)
                if r_type == "5" and val is not None:
                    d_rain = val
                elif r_type == "4" and val is not None:
                    h_rain = val
        stations[m_key]["rain_h"] = h_rain
        stations[m_key]["rain_d"] = d_rain

        for el in st.iter():
            tag = el.tag.split("}")[-1].lower()
            if tag in ["windspeed", "wind"]:
                val = get_val(el)
                if val is not None:
                    stations[m_key]["wind_speed"] = val
            elif tag in ["windgust", "gust"]:
                val = get_val(el)
                if val is not None:
                    stations[m_key]["gust_speed"] = val
            if "direction" in tag or tag == "dir":
                if el.text and el.text.strip():
                    stations[m_key]["wind_dir"] = el.text.strip().upper()
                else:
                    val_node = el.find(".//Value")
                    if val_node is not None and val_node.text:
                        stations[m_key]["wind_dir"] = val_node.text.strip().upper()

    merge_hengqin_json(stations)
    save_to_db(stations, update_time_str)

    def get_temp_c(t):
        if t is None: return "#E0E0E0"
        if t >= 36: return "#FF8A80"
        elif t >= 32.5: return "#FFB4A2"
        elif t >= 28: return "#FFCC80"
        elif t >= 23: return "#FFE082"
        elif t >= 18: return "#FFF59D"
        elif t >= 12.5: return "#C5E1A5"
        elif t >= 7.5: return "#A7FFEB"
        elif t >= 5: return "#90CAF9"
        else: return "#CE93D8"

    def get_humid_c(h):
        if h is None: return "#E0E0E0"
        if h <= 30: return "#FFCC80"
        elif h <= 50: return "#FFF59D"
        elif h <= 85: return "#A5D6A7"
        elif h <= 95: return "#90CAF9"
        else: return "#CE93D8"

    def get_hourly_rain_c(a):
        if a is None or a == 0: return "#EEEEEE"
        elif a < 20: return "#B3E5FC"
        elif a < 50: return "#FFF59D"
        elif a < 70: return "#FFCC80"
        elif a < 100: return "#FF8A80"
        else: return "#CE93D8"

    def get_daily_rain_c(a):
        if a is None or a == 0: return "#EEEEEE"
        elif a < 25: return "#B3E5FC"
        elif a < 50: return "#FFF59D"
        elif a < 100: return "#FFCC80"
        elif a < 250: return "#FF8A80"
        else: return "#CE93D8"

    def get_wind_c(s):
        if s is None: return "#E0E0E0"
        if s < 20: return "#FFFFFF"
        elif s <= 40: return "#A5D6A7"
        elif s <= 62: return "#FFF59D"
        elif s <= 117: return "#FFCC80"
        else: return "#FF8A80"

    t_legend = [("極端酷熱", "#FF8A80"), ("酷熱", "#FFB4A2"), ("炎熱", "#FFCC80"), ("溫暖", "#FFE082"), ("和暖", "#FFF59D"), ("清涼", "#C5E1A5"), ("寒冷", "#A7FFEB"), ("嚴寒", "#90CAF9"), ("極端嚴寒", "#CE93D8")]
    h_legend = [("極為乾燥", "#FFCC80"), ("乾燥", "#FFF59D"), ("舒適", "#A5D6A7"), ("潮濕", "#90CAF9"), ("極為潮濕", "#CE93D8")]
    rh_legend = [("0-20mm", "#B3E5FC"), ("20-50mm", "#FFF59D"), ("50-70mm", "#FFCC80"), ("70-100mm", "#FF8A80"), (">100mm", "#CE93D8")]
    rd_legend = [("0-25mm", "#B3E5FC"), ("25-50mm", "#FFF59D"), ("50-100mm", "#FFCC80"), ("100-250mm", "#FF8A80"), (">250mm", "#CE93D8")]
    w_legend = [("0-3級", "#FFFFFF"), ("4-5級", "#A5D6A7"), ("6-7級", "#FFF59D"), ("8-11級", "#FFCC80"), ("12級", "#FF8A80")]

    tasks = [
        ("temp_max", "最高氣溫", get_temp_c, t_legend),
        ("temp_now", "現時氣溫", get_temp_c, t_legend),
        ("temp_min", "最低氣溫", get_temp_c, t_legend),
        ("humidity", "相對濕度", get_humid_c, h_legend),
        ("rain_h", "一小時降水量", get_hourly_rain_c, rh_legend),
        ("rain_d", "今日累計降水", get_daily_rain_c, rd_legend),
        ("wind_speed", "風速", None, w_legend),
        ("gust_speed", "陣風", None, w_legend),
        ("wind_dir", "風向", None, None),
    ]

    dir_map = {
        "N": 0, "NNE": 22.5, "NE": 45, "ENE": 67.5, "E": 90, "ESE": 112.5, "SE": 135, "SSE": 157.5,
        "S": 180, "SSW": 202.5, "SW": 225, "WSW": 247.5, "W": 270, "WNW": 292.5, "NW": 315, "NNW": 337.5,
    }

    for key, title, c_func, legend_data in tasks:
        fig, ax = plt.subplots(figsize=(11, 11))
        draw_base_map(ax)

        for name, data in stations.items():
            if name in HENGQIN_STATIONS and key not in HENGQIN_ALLOWED_KEYS:
                continue
            if key in ["temp_max", "temp_now", "temp_min", "humidity", "rain_h", "rain_d"] and name in BRIDGE_STATIONS:
                continue
            val = data.get(key)
            if val is None:
                continue
            lon, lat = data["lon"], data["lat"]
            edge_c = "#4A5568"

            if key in ["wind_speed", "gust_speed"]:
                b_c = get_wind_c(val)
                ax.annotate(f"{val:g}", xy=(lon, lat), ha="center", va="center",
                            fontsize=10, color="black", fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.28", facecolor=b_c, edgecolor=edge_c, linewidth=1.2),
                            zorder=4)
            elif key == "wind_dir":
                try:
                    deg = float(val)
                except Exception:
                    deg = dir_map.get(str(val).upper(), 0)
                angle = (180 - deg) % 360
                coords = np.array([[0, 1.5], [-0.8, -0.8], [0, -0.3], [0.8, -0.8]])
                t = transforms.Affine2D().rotate_deg(angle).scale(0.0025).translate(lon, lat) + ax.transData
                ax.add_patch(Polygon(coords, closed=True, facecolor="#2C3E50", edgecolor=edge_c, linewidth=1.0, transform=t, zorder=5))
                ax.plot(lon, lat, marker="o", color="white", markersize=2.5, markeredgecolor="#2C3E50", markeredgewidth=0.8, zorder=6)
            else:
                b_c = c_func(val)
                ax.annotate(f"{val:g}", xy=(lon, lat), ha="center", va="center",
                            fontsize=10, color="black", fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.28", facecolor=b_c, edgecolor=edge_c, linewidth=1.2),
                            zorder=4)

        if legend_data:
            patches = [mpatches.Patch(color=c, label=l) for l, c in legend_data]
            ax.legend(handles=patches, title="圖例", loc="upper right", frameon=True, facecolor="white", framealpha=0.95)

        ax.text(0.02, 0.02, f"更新時間：{update_time_str}", transform=ax.transAxes,
                fontsize=11, color="#333333", bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.92), zorder=7)
        plt.title(f"澳門氣象中心 - {title}分佈圖", fontsize=16, pad=14)
        plt.tight_layout()

        img_filename = f"static/images/{key}.png"
        plt.savefig(img_filename, dpi=110, bbox_inches="tight")

        if show_in_notebook:
            plt.show()
        plt.close(fig)

    generate_all_line_charts(update_time_str)
    with open("status.json", "w", encoding="utf-8") as f:
        json.dump({"update_time": update_time_str}, f, ensure_ascii=False)
    print(f"✅ 全部 9 張分佈圖與有效折線圖已更新；時間：{update_time_str}")

if __name__ == "__main__":
    init_db()
    update_weather_data(show_in_notebook=False)
