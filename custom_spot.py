"""自訂景點：用 Google Places API (New) 搜尋名稱 → 選一個 → 變成一筆景點（欄位同景點表），並提供營業時間／公休日判斷。
由 custom_spot2.ipynb 整理而來。

主要函式：
  search_places(query, n=5) → (候選清單, 錯誤訊息)          # 文字搜尋（1 次 Text Search）
  build_spot(place, stay_min=None, io=None) → dict           # 選定後才查營業時間（1 次 Place Details）
  add_custom_spot(spots_df, spot) → 新的 DataFrame            # 加進景點表（只在這次有效，不寫回 csv）
  open_window(spot, weekday) → 那天的營業時段                 # weekday：0=週一 … 6=週日
  closed_warnings(spots, date) → [(等級, 訊息)]              # 公休日提醒
注意：停留時間 Google 沒有提供，依類型給預設值（STAY_TABLE，可以改）；使用者可以自己改。
      Google 條款限制長期儲存店家資料，自訂景點只在這次執行有效。
"""
import os, re, json
import datetime as _dt
import collections
import pandas as pd
import requests

from config import GOOGLE_API_KEY
PLACES_CALLS = {"search": 0, "details": 0}      # 這次執行用了幾次（對照每月免費額度）
TAIPEI_RECT = {"low": {"latitude": 24.96, "longitude": 121.45}, "high": {"latitude": 25.21, "longitude": 121.67}}
TAIPEI_BBOX = (121.45, 24.96, 121.67, 25.21)    # 經度最小, 緯度最小, 經度最大, 緯度最大
IO_CODE = {"室外": 0, "室內": 1, "室內外皆有": 2}      # 景點表 indoor 欄位的編碼

# ---- 類型 → 預設值。Google 回傳的 types 很多個，依下面順序找到第一個符合的就用 ----
# (Google 類型, 停留分鐘, 室內外, 興趣標籤, 最佳時段)
STAY_TABLE = [
    ("amusement_park", 180, "室外", "親子共遊", "白天"),
    ("zoo", 150, "室外", "親子共遊；生態體驗", "白天"),
    ("aquarium", 120, "室內", "親子共遊", "白天"),
    ("hiking_area", 120, "室外", "生態體驗；登山步道", "白天"),
    ("national_park", 120, "室外", "生態體驗", "白天"),
    ("museum", 90, "室內", "看展覽；博物館", "白天"),
    ("art_gallery", 60, "室內", "看展覽；博物館", "白天"),
    ("historical_landmark", 45, "室外", "古蹟巡禮", "白天"),
    ("cultural_landmark", 45, "室外", "古蹟巡禮", "白天"),
    ("buddhist_temple", 40, "室內外皆有", "寺廟祈福；古蹟巡禮", "白天"),
    ("hindu_temple", 40, "室內外皆有", "寺廟祈福", "白天"),
    ("church", 40, "室內外皆有", "寺廟祈福", "白天"),
    ("place_of_worship", 40, "室內外皆有", "寺廟祈福", "白天"),
    ("park", 60, "室外", "生態體驗", "白天"),
    ("garden", 60, "室外", "生態體驗；打卡熱點", "白天"),
    ("spa", 90, "室內", "泡溫泉", "白天"),
    ("shopping_mall", 90, "室內", "必買", "白天"),
    ("department_store", 90, "室內", "必買", "白天"),
    ("market", 60, "室內外皆有", "必買；非吃不可", "白天"),
    ("movie_theater", 120, "室內", "看展覽；博物館", "白天"),
    ("library", 60, "室內", "看展覽；博物館", "白天"),
    ("stadium", 90, "室內外皆有", "打卡熱點", "白天"),
    ("cafe", 60, "室內", "非吃不可", "白天"),
    ("restaurant", 60, "室內", "非吃不可", "白天"),
    ("tourist_attraction", 60, "室內外皆有", "打卡熱點", "白天"),
]
NAME_RULES = [("夜市", 90, "室內外皆有", "逛夜市；非吃不可", "傍晚"), ("老街", 75, "室外", "逛老街；古蹟巡禮", "白天"),
              ("夜景", 60, "室外", "賞夜景", "夜間")]          # 名稱特徵優先於 Google 類型（Google 沒有「夜市」這個類型）
DEFAULT = (60, "室內外皆有", "打卡熱點", "白天")

def _headers(field_mask):
    return {"Content-Type": "application/json", "X-Goog-Api-Key": GOOGLE_API_KEY, "X-Goog-FieldMask": field_mask}

def in_taipei(lon, lat):
    x0, y0, x1, y1 = TAIPEI_BBOX
    return x0 <= lon <= x1 and y0 <= lat <= y1

def search_places(query, n=5, only_taipei=True):
    """文字搜尋。回傳（候選清單, 錯誤訊息）；成功時錯誤訊息是 None。每筆候選：place_id、名稱、地址、lon、lat、types、primary、在台北。"""
    if not GOOGLE_API_KEY:
        return [], "沒有設定 GOOGLE_API_KEY"
    if not str(query).strip():
        return [], "請輸入要搜尋的名稱"
    body = {"textQuery": str(query).strip(), "languageCode": "zh-TW", "regionCode": "TW", "pageSize": n,
            "locationBias": {"rectangle": TAIPEI_RECT}}
    mask = "places.id,places.displayName,places.formattedAddress,places.location,places.types,places.primaryType"
    try:
        PLACES_CALLS["search"] += 1
        r = requests.post("https://places.googleapis.com/v1/places:searchText", json=body, headers=_headers(mask), timeout=15)
        js = r.json()
    except Exception as e:
        return [], f"連線失敗：{type(e).__name__}: {e}"
    if r.status_code != 200:
        err = js.get("error", {}) if isinstance(js, dict) else {}
        return [], f"Google 回傳 {r.status_code}：{err.get('status', '')} {err.get('message', '')}".strip()
    out = []
    for p in js.get("places", []):
        loc = p.get("location", {})
        lon, lat = loc.get("longitude"), loc.get("latitude")
        if lon is None or lat is None:
            continue
        out.append(dict(place_id=p.get("id"), 名稱=(p.get("displayName") or {}).get("text", ""), 地址=p.get("formattedAddress", ""),
                        lon=lon, lat=lat, types=p.get("types", []), primary=p.get("primaryType", ""), 在台北=in_taipei(lon, lat)))
    if only_taipei:
        out = [x for x in out if x["在台北"]]
    return out, (None if out else f"找不到「{query}」（或結果不在台北市；目前只支援台北市）")

def get_hours(place_id):
    """查營業時間。回傳（periods 清單或 None, 說明）。periods 是 Google 的格式；沒有資料時回 None。"""
    if not GOOGLE_API_KEY:
        return None, "沒有設定 GOOGLE_API_KEY"
    try:
        PLACES_CALLS["details"] += 1
        r = requests.get(f"https://places.googleapis.com/v1/places/{place_id}", headers=_headers("regularOpeningHours"),
                         params={"languageCode": "zh-TW"}, timeout=15)
        js = r.json()
    except Exception as e:
        return None, f"連線失敗：{type(e).__name__}: {e}"
    if r.status_code != 200:
        return None, f"Google 回傳 {r.status_code}"
    h = js.get("regularOpeningHours")
    return (h.get("periods"), "ok") if h and h.get("periods") else (None, "Google 沒有這個地點的營業時間")

def _defaults(place):
    for kw, stay, io, tags, slot in NAME_RULES:
        if kw in place["名稱"]:
            return stay, io, tags, slot
    types = [place.get("primary")] + list(place.get("types", []))
    for gt, stay, io, tags, slot in STAY_TABLE:
        if gt in types:
            return stay, io, tags, slot
    return (*DEFAULT[:2], DEFAULT[2], DEFAULT[3])

def _hhmm(m):
    return f"{(m // 60) % 24:02d}:{m % 60:02d}"

def _weekly(periods):
    """Google 的 periods → {Python 星期(0=週一): [(開, 關), ...]}；24 小時營業回 "24h"。"""
    if not periods:
        return None
    for p in periods:
        o = p.get("open") or {}
        if p.get("close") is None and o.get("day") == 0 and o.get("hour", 0) == 0 and o.get("minute", 0) == 0:
            return "24h"
    out = {d: [] for d in range(7)}
    for p in periods:
        o, c = p.get("open"), p.get("close")
        if not o:
            continue
        g = o.get("day", 0)
        om = o.get("hour", 0) * 60 + o.get("minute", 0)
        cm = (c.get("hour", 0) * 60 + c.get("minute", 0)) if c else 1440
        if c and c.get("day") != g:
            cm += 1440
        out[(g - 1) % 7].append((om, cm))
    return {d: sorted(v) for d, v in out.items()}

def build_spot(place, stay_min=None, io=None, with_hours=True, spot_id=None):
    """把搜尋結果變成一筆景點（dict，欄位同景點表）。stay_min / io 不給就用類型的預設值；
    io 可以給 0／1／2 或「室外／室內／室內外皆有」。使用者在畫面上改過的值直接傳進來。"""
    stay, io0, tags, slot = _defaults(place)
    periods, note = get_hours(place["place_id"]) if with_hours and place.get("place_id") else (None, "未查詢")
    io = IO_CODE.get(io, io) if io is not None else IO_CODE[io0]
    wk = _weekly(periods)
    always, start, end, closed = 0, "", "", []
    if wk == "24h":
        always = 1
    elif wk:
        common = collections.Counter(v[0] if len(v) == 1 else (v[0][0], v[-1][1]) for v in wk.values() if v)
        if common:
            (s0, e0), _ = common.most_common(1)[0]
            start, end = _hhmm(s0), _hhmm(e0)
        closed = ["一二三四五六日"[d] for d, v in wk.items() if not v]
    notes = []
    if closed:
        notes.append("Google 顯示每週" + "、".join("週" + c for c in closed) + "公休")
    if wk and wk != "24h" and any(len(v) > 1 for v in wk.values()):
        notes.append("部分日子有午休／分段營業，best_start／best_end 為最常見的整段時間")
    need = 0 if wk else 1
    pid = place.get("place_id", "")
    return {"spot_id": spot_id or "C" + (pid or "x")[-6:], "name": place["名稱"], "站內ID": "", "瀏覽人次": 0, "觀光署類別": "自訂",
            "站內標籤": tags, "lon": place["lon"], "lat": place["lat"], "座標來源": "Google Places", "地址": place.get("地址", ""),
            "鄰近停車場": "", "鄰近自行車租借站": "", "TDX景點ID": "", "連結": f"https://www.google.com/maps/place/?q=place_id:{pid}",
            "always_open": always, "stay_min": int(stay_min or stay), "indoor": io, "night_mountain": 0,
            "best_start": start, "best_end": end, "user_note": "；".join(notes), "dev_note": "使用者自訂（Google Places），停留時間為類型預設值",
            "source": "Google Places", "source_url": f"https://www.google.com/maps/place/?q=place_id:{pid}",
            "checked_date": _dt.date.today().isoformat(), "needs_check": need,
            "check_reason": "" if wk else (note if note != "ok" else "沒有營業時間"),
            "closed_days": ",".join(str(d + 1) for d, v in sorted(wk.items()) if not v) if isinstance(wk, dict) else "", "closed_partial": "",
            "營業時間": json.dumps(periods, ensure_ascii=False) if periods else "", "營業時間說明": note, "自訂": True, "place_id": pid}

def _blank(v):
    return v is None or (isinstance(v, float) and v != v) or v == ""

def _mins(t):
    h, m = str(t).split(":")[:2]
    return int(h) * 60 + int(m)

def closed_days_of(spot):
    """整個景點的公休日，回傳 set（0=週一 … 6=週日）；不知道回傳 None。
    順序：Google 的每天時段（自訂景點才有）→ 景點表的 closed_days 欄（1=週一 … 7=週日，逗號分隔）。"""
    raw = spot.get("營業時間")
    if not _blank(raw):
        wk = _weekly(json.loads(raw) if isinstance(raw, str) else raw)
        if isinstance(wk, dict):
            return {d for d, v in wk.items() if not v}
        if wk == "24h":
            return set()
    cd = spot.get("closed_days")
    if _blank(cd):
        return None
    return {int(x) - 1 for x in str(cd).replace("，", ",").split(",") if x.strip().isdigit()}

def open_window(spot, weekday):
    """某一天的營業時段。weekday：0=週一 … 6=週日（Python 的 weekday()）。spot 可以是自訂景點的 dict，或景點表的一列。
    回傳 [(開始分鐘, 結束分鐘), ...]（從 00:00 起算；跨午夜時結束分鐘會超過 1440）；沒資料回 None；公休回 []；全天開放回 [(0, 1440)]。
    三層規則（上面的優先）：① 公休日（closed_days 或 Google 沒有那天的時段）→ 公休
    ② Google 每天時段（自訂景點才有）③ always_open ④ best_start～best_end（每天相同）。"""
    closed = closed_days_of(spot)
    if closed is not None and weekday in closed:
        return []
    raw = spot.get("營業時間")
    if not _blank(raw):
        wk = _weekly(json.loads(raw) if isinstance(raw, str) else raw)
        if wk == "24h":
            return [(0, 1440)]
        if isinstance(wk, dict) and wk[weekday]:
            return wk[weekday]
    if not _blank(spot.get("always_open")) and int(spot.get("always_open")) == 1:
        return [(0, 1440)]
    st, en = spot.get("best_start"), spot.get("best_end")
    if _blank(st) or _blank(en):
        return None
    a, b = _mins(st), _mins(en)
    return [(a, b if b > a else b + 1440)]

def closed_warnings(spots, date):
    """對一批選好的景點（DataFrame 或 dict 清單），檢查 date（datetime.date）那天有沒有公休。回傳 [(等級, 訊息)]。
    等級："error"＝整個景點那天公休（要換日期或移除）；"info"＝部分區域休館、或另有例外休館日（以官方為準）。"""
    rows = spots.to_dict("records") if hasattr(spots, "to_dict") else list(spots)
    wd, out, special = date.weekday(), [], []
    for r in rows:
        nm, name = "週" + "一二三四五六日"[wd], r.get("name", "")
        closed = closed_days_of(r)
        if closed is not None and wd in closed:
            out.append(("error", f"「{name}」{nm}公休，要換日期，還是移除這個景點？"))
            continue
        cp = r.get("closed_partial")
        if not _blank(cp) and str(wd + 1) in str(cp).split("：")[0].replace("，", ",").split(","):
            out.append(("info", f"「{name}」{nm}部分區域休館：{str(cp).split('：', 1)[-1]}"))
        note = r.get("user_note")
        if not _blank(note) and re.search(r"除夕|初一|國定假日|寒暑假|每月約|指定週六|祭典", str(note)):
            special.append(name)
    if special:
        out.append(("info", "另有特殊休館／開放日（除夕、國定假日、寒暑假等）：" + "、".join(special) + "，請以官方公告為準"))
    return out

def add_custom_spot(spots, spot):
    """把自訂景點加進景點表（回傳新表）；name 或 place_id 已存在就不重複加。"""
    if len(spots) and (spot["name"] in set(spots["name"]) or (spot.get("place_id") and "place_id" in spots and spot["place_id"] in set(spots["place_id"]))):
        return spots
    return pd.concat([spots, pd.DataFrame([spot])], ignore_index=True)
