"""
查詢某個地點附近、在指定時間有營業的餐廳（Google Places API (New) - Nearby Search）。

用法：
    from food_search import search_food
    df = search_food(25.1024, 121.5485, datetime(2026, 11, 29, 12, 30))      # 方式 B：推薦附近有營業的餐廳
    cands = find_restaurant("鼎泰豐", near=(25.03, 121.56))                    # 方式 A：用店名找指定餐廳
    describe(cands)                                                           # 候選清單（給使用者確認是哪一家）
    day_windows(cands[0], datetime(2026, 12, 12))                             # 那天的營業時段

API key：和其他功能共用（config.py：Streamlit Secrets、環境變數 GOOGLE_API_KEY、.env、google_api_key.txt）；
舊的 GOOGLE_PLACES_API_KEY 寫法也還可以用。（.env 不要上傳到 GitHub）

省額度的設計：
1. 快取：同一個位置（約 100 公尺內）、同一個半徑，CACHE_DAYS 天內只查一次；營業時間判斷在本機做，
   所以換用餐時間不用重查。
2. 每月上限：本機記錄每月呼叫次數，超過 MONTHLY_LIMIT 就不再呼叫 Google（Google 免費額度：每月 1,000 次）。
3. 只要 Enterprise 等級以下的欄位（不要 reviews 等 Atmosphere 欄位）。
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd
import requests

URL = "https://places.googleapis.com/v1/places:searchNearby"
TEXT_URL = "https://places.googleapis.com/v1/places:searchText"     # 方式 A：用店名搜尋（另有每月 1,000 次免費額度）
FIELDS = ",".join("places." + f for f in [
    "id", "displayName", "location", "formattedAddress", "googleMapsUri",
    "primaryType", "primaryTypeDisplayName", "types",
    "rating", "userRatingCount", "priceLevel",
    "currentOpeningHours", "regularOpeningHours",
])

CACHE_FILE = "food_cache.json"
USAGE_FILE = "places_usage.json"
CACHE_DAYS = 7               # 快取幾天內有效
MONTHLY_LIMIT = 800          # 每種搜尋每月最多呼叫幾次（Nearby、Text 各自有 1,000 次免費額度，留 200 次緩衝）

INCLUDED_TYPES = ["restaurant"]                       # 只找餐廳
EXCLUDED_PRIMARY = ["bar", "night_club", "liquor_store"]
PRICE_TEXT = {"PRICE_LEVEL_FREE": "免費", "PRICE_LEVEL_INEXPENSIVE": "$",
              "PRICE_LEVEL_MODERATE": "$$", "PRICE_LEVEL_EXPENSIVE": "$$$",
              "PRICE_LEVEL_VERY_EXPENSIVE": "$$$$"}


# ---------- API key ----------
def _api_key():
    from config import GOOGLE_API_KEY
    key = GOOGLE_API_KEY or os.environ.get("GOOGLE_PLACES_API_KEY", "")
    if not key:
        raise RuntimeError("找不到 Google 金鑰：請在 .env 寫 GOOGLE_API_KEY=金鑰（或見 README 的金鑰設定）")
    return key


# ---------- 用量與快取 ----------
def _load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def _usage_key(kind):
    m = datetime.now().strftime("%Y-%m")
    return m if kind == "nearby" else f"{m}:{kind}"          # 舊的紀錄只有 nearby，鍵是「年-月」


def usage_this_month(kind="nearby"):
    """這個月已經呼叫 Google 幾次（只計本機記錄）。kind："nearby"（附近餐廳）、"text"（店名搜尋）。"""
    return _load(USAGE_FILE).get(_usage_key(kind), 0)


def _add_usage(kind="nearby"):
    u = _load(USAGE_FILE)
    k = _usage_key(kind)
    u[k] = u.get(k, 0) + 1
    _save(USAGE_FILE, u)


def _cache_key(lat, lon, radius_m):
    return f"{lat:.3f},{lon:.3f},{int(radius_m)}"     # 小數 3 位 ≈ 100 公尺


# ---------- 呼叫 Google ----------
def _fetch(lat, lon, radius_m):
    if usage_this_month() >= MONTHLY_LIMIT:
        raise RuntimeError(f"本月已呼叫 {usage_this_month()} 次，達到上限 {MONTHLY_LIMIT}，不再呼叫 Google")
    body = {
        "includedTypes": INCLUDED_TYPES,
        "excludedPrimaryTypes": EXCLUDED_PRIMARY,
        "maxResultCount": 20,                          # Nearby Search 一次最多 20 筆
        "rankPreference": "POPULARITY",
        "languageCode": "zh-TW",
        "regionCode": "TW",
        "locationRestriction": {"circle": {"center": {"latitude": lat, "longitude": lon}, "radius": float(radius_m)}},
    }
    headers = {"Content-Type": "application/json", "X-Goog-Api-Key": _api_key(), "X-Goog-FieldMask": FIELDS}
    _add_usage()                                       # 先記次數：就算失敗也算一次，寧可多算
    r = requests.post(URL, json=body, headers=headers, timeout=20)
    if r.status_code != 200:
        raise RuntimeError(f"Google 回傳錯誤 {r.status_code}：{r.text[:300]}")
    return r.json().get("places", [])


def get_places(lat, lon, radius_m=800, refresh=False):
    """回傳附近餐廳的原始資料（有快取就用快取）。"""
    cache = _load(CACHE_FILE)
    key = _cache_key(lat, lon, radius_m)
    hit = cache.get(key)
    if hit and not refresh and datetime.now() - datetime.fromisoformat(hit["time"]) < timedelta(days=CACHE_DAYS):
        return hit["places"], "快取"
    try:
        places = _fetch(lat, lon, radius_m)
    except RuntimeError as e:
        if hit:                                        # 查不到就退回舊快取
            print(f"⚠️ {e}；改用 {hit['time'][:10]} 的快取")
            return hit["places"], "舊快取"
        raise
    cache[key] = {"time": datetime.now().isoformat(timespec="seconds"), "places": places}
    _save(CACHE_FILE, cache)
    return places, "Google"


# ---------- 營業時間判斷 ----------
def _g2py(day):
    """Google 的星期（0 = 週日）→ Python 的 weekday()（0 = 週一）。"""
    return (day + 6) % 7


def _open_by_dates(periods, start, end):
    """currentOpeningHours：periods 有實際日期（未來 7 天，含國定假日等特殊時段）。"""
    for p in periods:
        o, c = p.get("open"), p.get("close")
        if not o or "date" not in o:
            continue
        od = o["date"]
        t_open = datetime(od["year"], od["month"], od["day"], o.get("hour", 0), o.get("minute", 0))
        if c and "date" in c:
            cd = c["date"]
            t_close = datetime(cd["year"], cd["month"], cd["day"], c.get("hour", 0), c.get("minute", 0))
        else:
            t_close = t_open + timedelta(days=7)       # 沒有 close：24 小時營業
        if t_open <= start and end <= t_close:
            return True
    return False


def _open_weekly(periods, start, end):
    """regularOpeningHours：每週固定時段。換算成「一週中的第幾分鐘」比較，處理跨午夜、跨週。"""
    week = 7 * 1440
    for p in periods:
        o, c = p.get("open"), p.get("close")
        if o and not c:                                # 24 小時營業
            return True
        a = _g2py(o["day"]) * 1440 + o.get("hour", 0) * 60 + o.get("minute", 0)
        b = _g2py(c["day"]) * 1440 + c.get("hour", 0) * 60 + c.get("minute", 0)
        if b <= a:
            b += week                                  # 跨過週日 → 週一
        s = start.weekday() * 1440 + start.hour * 60 + start.minute
        dur = (end - start).total_seconds() / 60
        for shift in (0, week):                        # 起點也試著往後挪一週，處理跨週的時段
            if a <= s + shift and s + shift + dur <= b:
                return True
    return False


def open_status(place, start, minutes):
    """回傳 (True/False/None, 依據)。None = Google 沒有營業時間資料。"""
    end = start + timedelta(minutes=minutes)
    cur = place.get("currentOpeningHours", {})
    if cur.get("periods") and start - datetime.now() < timedelta(days=6):
        return _open_by_dates(cur["periods"], start, end), "近 7 天時段"
    reg = place.get("regularOpeningHours", {})
    if reg.get("periods"):
        return _open_weekly(reg["periods"], start, end), "每週時段"
    return None, "無資料"


def hours_text(place, when):
    """當天的營業時間文字（Google 提供的中文描述）。"""
    desc = (place.get("regularOpeningHours") or {}).get("weekdayDescriptions") or []
    return desc[when.weekday()] if len(desc) == 7 else ""   # weekdayDescriptions 從週一開始


def _g_day(date):
    """Python 的日期 → Google 的星期（0 = 週日）。"""
    return (date.weekday() + 1) % 7


def day_windows(place, when):
    """某一天的營業時段，給排行程用（方式 A 的指定餐廳）。
    回傳："always"（24 小時營業）、None（Google 沒有營業時間資料）、[]（那天沒營業）、
          或 [(開始分鐘, 結束分鐘), ...]（從當天 00:00 起算；跨午夜時結束會超過 1440）。
    7 天內的日期優先用 currentOpeningHours（有實際日期，含國定假日等特殊時段），其他用每週固定時段。"""
    day = when.date() if isinstance(when, datetime) else when
    cur = place.get("currentOpeningHours") or {}
    use_cur = cur.get("periods") and timedelta(0) <= (datetime.combine(day, datetime.min.time()) - datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)) < timedelta(days=6)
    periods = cur["periods"] if use_cur else (place.get("regularOpeningHours") or {}).get("periods")
    if not periods:
        return None
    out = []
    for p in periods:
        o, c = p.get("open"), p.get("close")
        if not o:
            continue
        if not c and o.get("hour", 0) == 0 and o.get("minute", 0) == 0:
            return "always"                                  # Google 用「只有 open、沒有 close」表示 24 小時營業
        if use_cur and "date" in o:
            od = o["date"]
            if (od["year"], od["month"], od["day"]) != (day.year, day.month, day.day):
                continue
        elif o.get("day") != _g_day(day):
            continue
        a = o.get("hour", 0) * 60 + o.get("minute", 0)
        b = (c.get("hour", 0) * 60 + c.get("minute", 0)) if c else 1440
        if c and (c.get("day") != o.get("day") or ("date" in c and c["date"] != o.get("date"))):
            b += 1440                                        # 營業到隔天（跨午夜）
        out.append((a, b))
    return sorted(out)


TAIPEI_BOX = {"low": {"latitude": 24.96, "longitude": 121.45}, "high": {"latitude": 25.21, "longitude": 121.67}}


def _in_taipei(p):
    addr = str(p.get("formattedAddress", ""))
    return "臺北市" in addr or "台北市" in addr or "Taipei City" in addr


def find_restaurant(name, near=None, n=10, refresh=False):
    """用店名找指定餐廳（Text Search）。只找台北市的店：先用矩形範圍限制，再用地址過濾掉新北市（矩形會包到板橋、新店等）。
    一次請 Google 給 20 筆（費用以「次」計，和給 5 筆一樣），過濾後回傳最多 n 筆 Google 原始資料。
    near 只用在快取鍵（舊程式相容）。同一個店名 7 天內只查一次。找不到或出錯回傳 []（原因會印出來）。"""
    name = str(name).strip()
    if not name:
        return []
    key = f"text-tpe:{name}|{n}"
    cache = _load(CACHE_FILE)
    hit = cache.get(key)
    if hit and not refresh and datetime.now() - datetime.fromisoformat(hit["time"]) < timedelta(days=CACHE_DAYS):
        return hit["places"]
    if usage_this_month("text") >= MONTHLY_LIMIT:
        print(f"⚠️ 店名搜尋本月已達上限 {MONTHLY_LIMIT} 次，不再呼叫 Google")
        return hit["places"] if hit else []
    body = {"textQuery": name, "includedType": "restaurant", "languageCode": "zh-TW", "regionCode": "TW", "pageSize": 20,
            "locationRestriction": {"rectangle": TAIPEI_BOX}}
    try:
        headers = {"Content-Type": "application/json", "X-Goog-Api-Key": _api_key(), "X-Goog-FieldMask": FIELDS}
        _add_usage("text")
        r = requests.post(TEXT_URL, json=body, headers=headers, timeout=20)
        if r.status_code != 200:
            raise RuntimeError(f"Google 回傳錯誤 {r.status_code}：{r.text[:300]}")
        places = [p for p in r.json().get("places", []) if _in_taipei(p)][:n]
    except Exception as e:
        print(f"⚠️ 找不到「{name}」：{e}")
        return hit["places"] if hit else []
    cache[key] = {"time": datetime.now().isoformat(timespec="seconds"), "places": places}
    _save(CACHE_FILE, cache)
    return places


def describe(cands, when=None):
    """find_restaurant 的候選清單 → DataFrame（給使用者確認是哪一家；連鎖店要特別看地址）。"""
    rows = []
    for i, p in enumerate(cands):
        rows.append({"編號": i, "店名": (p.get("displayName") or {}).get("text", ""), "地址": p.get("formattedAddress", ""),
                     "評分": p.get("rating"), "評論數": p.get("userRatingCount", 0),
                     "價位": PRICE_TEXT.get(p.get("priceLevel"), ""),
                     "當天營業時間": hours_text(p, when) if when else "", "地圖連結": p.get("googleMapsUri", "")})
    return pd.DataFrame(rows)


# ---------- 主函式 ----------
def _dist_m(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    x = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(x))


def search_food(lat, lon, when, minutes=60, radius_m=800, top=5, min_rating=3.8, min_reviews=30,
                include_unknown=False, refresh=False):
    """查詢 (lat, lon) 附近、在 when 起算 minutes 分鐘內都有營業的餐廳。

    when       用餐開始時間（datetime，台北時間）
    minutes    用餐時間；要整段都有營業才算
    radius_m   搜尋半徑（公尺）
    top        回傳幾家
    min_rating / min_reviews  評分與評論數門檻，避免推薦到資料太少或評價差的店
    include_unknown  Google 沒有營業時間資料的店要不要列出（預設不列）
    refresh    True = 不用快取，強制重查（會用掉 1 次額度）
    """
    try:
        places, source = get_places(lat, lon, radius_m, refresh)
    except RuntimeError as e:                          # 沒有 key、超過上限、網路錯誤：不讓整個程式當掉
        print(f"⚠️ 查不到附近餐廳：{e}")
        return pd.DataFrame()
    rows = []
    for p in places:
        ok, basis = open_status(p, when, minutes)
        if ok is False or (ok is None and not include_unknown):
            continue
        rating, n = p.get("rating"), p.get("userRatingCount", 0)
        if (rating or 0) < min_rating or n < min_reviews:
            continue
        loc = p.get("location", {})
        d = _dist_m(lat, lon, loc.get("latitude", lat), loc.get("longitude", lon))
        rows.append({
            "店名": p.get("displayName", {}).get("text", ""),
            "類別": (p.get("primaryTypeDisplayName") or {}).get("text", p.get("primaryType", "")),
            "評分": rating, "評論數": n,
            "價位": PRICE_TEXT.get(p.get("priceLevel"), ""),
            "距離(公尺)": round(d),
            "當天營業時間": hours_text(p, when),
            "營業判斷依據": basis,
            "lat": loc.get("latitude"), "lon": loc.get("longitude"),
            "地址": p.get("formattedAddress", ""),
            "地圖連結": p.get("googleMapsUri", ""),
            "place_id": p.get("id"),
            # 排序分數：評分為主，評論數多一點加分，太遠扣分
            "_score": (rating or 0) + 0.15 * math.log10(1 + n) - d / 2000,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        print(f"（資料來源：{source}，附近 {len(places)} 家，但沒有符合條件的；可以放寬半徑或評分門檻）")
        return df
    df = df.sort_values("_score", ascending=False).drop(columns="_score").head(top).reset_index(drop=True)
    print(f"資料來源：{source}｜附近 {len(places)} 家，符合「{when:%m/%d %H:%M} 起 {minutes} 分鐘有營業」"
          f"且評分 ≥ {min_rating} 的列出前 {len(df)} 家｜本月已呼叫 Google {usage_this_month()} 次")
    return df
