"""即時／預報天氣查詢（Open-Meteo，免費、不用 API key）。
原始版本由同學提供（只能查「目前」天氣）；這裡加了 get_weather_at() 與腳踏車用的 bike_weather_warnings()：
出發時間是現在 → 用即時天氣；出發時間在未來（16 天內）→ 用逐小時預報，並多回傳降雨機率。
"""
import time
import requests
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

URL = "https://api.open-meteo.com/v1/forecast"
TZ = ZoneInfo("Asia/Taipei")

# WMO 天氣代碼 -> 中文說明
WMO = {0: '晴', 1: '大致晴朗', 2: '多雲', 3: '陰',
       45: '霧', 48: '霧凇',
       51: '毛毛雨(小)', 53: '毛毛雨', 55: '毛毛雨(大)',
       61: '小雨', 63: '中雨', 65: '大雨',
       66: '凍雨(小)', 67: '凍雨(大)',
       71: '小雪', 73: '中雪', 75: '大雪',
       80: '陣雨(小)', 81: '陣雨', 82: '陣雨(大)',
       95: '雷雨', 96: '雷雨夾冰雹', 99: '強雷雨夾冰雹'}
RAIN_CODES = {51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82, 95, 96, 99}


def beaufort(kmh):
    """風速(km/h) -> 蒲福風級 0~12。"""
    for lvl, top in enumerate([1, 5, 11, 19, 28, 38, 49, 61, 74, 88, 102, 117]):
        if kmh <= top:
            return lvl
    return 12


def format_weather(w):
    """把天氣結果變成一行好讀的文字，給畫面顯示用。"""
    if not w.get("ok"):
        return "目前無法取得天氣"
    s = (f"{w['desc']}　{w['temp_c']:.0f}°C（體感 {w['feels_c']:.0f}°C）　"
         f"風速 {w['wind_kmh']:.0f} km/h（{w['wind_level']} 級，陣風 {w['gust_kmh']:.0f}）　"
         f"濕度 {w['humidity']}%　降雨 {w['precip_mm']:.1f} mm")
    if w.get("precip_prob") is not None:
        s += f"　降雨機率 {w['precip_prob']:.0f}%"
    return s


def _pack(c, rain_mm_threshold, prob=None):
    code = int(c["weather_code"])
    precip = float(c["precipitation"])
    return {
        "ok": True,
        "rain": precip >= rain_mm_threshold or code in RAIN_CODES,
        "precip_mm": precip,
        "precip_prob": prob,                      # 只有預報才有；即時天氣為 None
        "temp_c": c["temperature_2m"],
        "feels_c": c["apparent_temperature"],
        "wind_kmh": c["wind_speed_10m"],
        "gust_kmh": c["wind_gusts_10m"],
        "wind_level": beaufort(c["wind_speed_10m"]),
        "humidity": c["relative_humidity_2m"],
        "desc": WMO.get(code, f"代碼{code}"),
        "time": c["time"],
    }


def _fetch_json(params, timeout=15, retries=3):
    """呼叫 Open-Meteo；逾時或暫時失敗會自動重試（每次等久一點）。"""
    last = None
    for i in range(retries):
        try:
            r = requests.get(URL, params=params, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last = e
            time.sleep(1.5 * (i + 1))
    raise last


def get_weather(lat=25.0330, lon=121.5654, rain_mm_threshold=0.1, timeout=15):
    """查詢指定座標的『目前』天氣。"""
    params = {
        "latitude": lat, "longitude": lon,
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,"
                   "precipitation,weather_code,wind_speed_10m,wind_gusts_10m",
        "timezone": "Asia/Taipei",
    }
    try:
        c = _fetch_json(params, timeout)["current"]
    except Exception as e:                      # 網路斷線、逾時都不讓程式當掉
        return {"ok": False, "rain": False, "error": str(e)}
    return _pack(c, rain_mm_threshold)


def get_forecast(lat, lon, when, rain_mm_threshold=0.1, timeout=15):
    """查詢指定座標、指定時間（整點）的預報，最多 16 天內。"""
    hourly = ("temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,"
              "precipitation_probability,weather_code,wind_speed_10m,wind_gusts_10m")
    params = {"latitude": lat, "longitude": lon, "hourly": hourly,
              "forecast_days": 16, "past_days": 7, "timezone": "Asia/Taipei"}   # past_days：也能查過去 7 天
    try:
        h = _fetch_json(params, timeout)["hourly"]
        key = when.replace(minute=0, second=0, microsecond=0, tzinfo=None).strftime("%Y-%m-%dT%H:00")
        if key not in h["time"]:
            return {"ok": False, "rain": False,
                    "error": f"{key} 不在可查詢的範圍（只能查過去 7 天到未來 16 天），請改出發時間"}
        i = h["time"].index(key)
    except Exception as e:
        return {"ok": False, "rain": False, "error": str(e)}
    c = {k: h[k][i] for k in h if k != "time"}
    c["time"] = h["time"][i]
    prob = c.pop("precipitation_probability")
    return _pack(c, rain_mm_threshold, prob)


def get_weather_at(lat, lon, when=None, **kw):
    """出發時間 when（datetime，台北時間）是現在（±30 分鐘）→ 即時天氣；否則 → 預報。"""
    now = datetime.now(TZ).replace(tzinfo=None)
    if when is None or abs(when - now) <= timedelta(minutes=30):
        return get_weather(lat, lon, **kw)
    return get_forecast(lat, lon, when, **kw)


def rain_prob_of(w, manual=0):
    """轉成路線引擎要的「降雨機率 %」。天氣查不到時用手動值 manual。"""
    if not w.get("ok"):
        return manual
    if w.get("precip_prob") is not None:
        return w["precip_prob"]
    return 100 if w["rain"] else 0              # 即時天氣沒有機率，正在下雨就當 100%


def bike_weather_warnings(w):
    """腳踏車專用的天氣提醒（機車版沒有）。"""
    if not w.get("ok"):
        return []
    msg = []
    if w["rain"] or (w.get("precip_prob") or 0) >= 60:
        msg.append("可能下雨：路面濕滑、YouBike 煞車距離變長，建議帶雨衣或改搭捷運")
    if w["wind_level"] >= 6 or w["gust_kmh"] >= 50:
        msg.append(f"風大（{w['wind_level']} 級，陣風 {w['gust_kmh']:.0f} km/h）：河濱與橋上騎乘要小心")
    if w["feels_c"] >= 34:
        msg.append(f"體感 {w['feels_c']:.0f}°C：注意補水、避免正午長距離騎乘")
    if w["feels_c"] <= 12:
        msg.append(f"體感 {w['feels_c']:.0f}°C：河濱風大較冷，注意保暖")
    return msg
