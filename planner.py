"""行程排程：選景點 → 算景點之間的路線風險 → 排出最佳行程（含營業時間、用餐、時間不夠時的處理）。
由 itinerary_planner_new.ipynb 整理而來。排程演算法（simulate、score_all、plan…）原封不動；
差別是：① 路線改用 moto_engine（最新版引擎：路口等待、時間校正），筆記本裡那份舊的引擎複本不再使用；
        ② 原本「改第 6 格再重跑」的設定，改成 plan_trip() 的參數；③ 可以加入使用者自訂景點（custom_spot.py）。

主要函式：
  plan_trip(start, selected, depart, ...) → dict（見函式說明）
  timeline(plan) → DataFrame（一個行程的時間軸，每段路附 Google 地圖連結）
  trip_google_url(result, plan) → 整趟行程的 Google 地圖連結（依序經過每個景點）
  draw_itinerary(plan, result["points"]) → folium 地圖
  lunch_suggestions(result, plan) → 午餐附近餐廳（方式 B；需要 food_search.py）

★ 景點表 spots.csv、營業時間表 hours.csv 放在 data/。用餐（方式 A／B）需要 food_search.py 和 Google 金鑰。
★ 計算量：景點數 n 的順序有 n! 種 × 3 種路線。5 個景點 120 種，很快；7 個 5,040 種，要等一下；8 個以上太慢（網頁請限制最多 6～7 個）。
★ plan_trip 會改共用的路網（prepare_context）和這個模組的全域設定，所以用 moto_engine.LOCK 排隊。
"""
import itertools
import math
import time as _time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import networkx as nx

import moto_engine as E
from moto_engine import (G, prepare_context, nearest_node, metrics, shortest, slot_of,
                         LAMBDAS, MAX_DETOUR, SLOT_RANGE, RAIN_THRESHOLD, LOCK)
from config import data_path
from weather import get_weather_at, rain_prob_of

SPOTS_FILE = data_path("spots.csv")        # 景點表（含 always_open、stay_min、indoor、night_mountain、best_start/best_end）
HOURS_FILE = data_path("hours.csv")        # 營業時間表（days、open、close、last_entry）
LATEST_END = "22:00"                       # 不限返家時間時的上限
EXTEND_MAX = 180                           # 「延後返家」的建議最多延後幾分鐘

# 方式 B 的午餐：離開某個景點時，如果已過 LUNCH_FROM 就安排午餐（時間會算進行程，地點自行決定）
# 出發時間在 LUNCH_FROM 之後視為已用餐；行程在 LUNCH_TO 前結束則不需要午餐
LUNCH_MIN = 60
LUNCH_FROM, LUNCH_TO = "11:30", "13:30"

# 軟規則扣分（分數 0～100 再扣分；數字是可調整的假設值）
SUNSET = "17:00"                # 11 月台北約 17:05 日落；之後騎山路視為夜間
PENALTY = {
    "建議時段外": 10,            # 抵達或離開時間不在 best_start～best_end
    "夜間山路": 15,              # night_mountain = 1 的景點，離開時已經天黑
    "雨天室外": 5,               # 降雨機率 ≥ RAIN_THRESHOLD 時，室外景點每個扣分（室內外都有的扣一半）
    "正午戶外": 5,               # 氣溫 ≥ 30°C 時，11:00～14:00 待在室外景點
    "夜市太早": 10,              # 名稱含「夜市」但 17:00 前抵達
    "午餐太晚": 5,               # 13:30 後才吃午餐
    "等待開門": 0.2,             # 每等 1 分鐘扣 0.2 分
    "天黑後騎車": 3,             # SUNSET 之後出發的每一段路
}

# ── 時間不夠時（三層處理）──
# 第 1 層：自動把景點停留時間按比例縮短（依序試 100%、90%、80%、70%），用餐時間不縮短
STAY_FACTORS = [1.0, 0.9, 0.8, 0.7]
MIN_STAY = {"國立故宮博物院": 90}    # 個別景點最少要停留幾分鐘（太短去了沒意義）
MIN_STAY_DEFAULT = 20                # 沒列在 MIN_STAY 的景點，最少停留幾分鐘
# 第 2 層：縮到最短還是超時，就列出「拿掉某個景點」或「延後返家」的選項，讓使用者自己選（不自動刪除）
# 第 3 層（進階）：自訂停留時間，填了的景點照這個時間、不會被自動縮短，例如 {"士林官邸": 40}
TOP_N = 3                       # 列出前幾名行程

spots_tbl = pd.read_csv(SPOTS_FILE, encoding="utf-8-sig", dtype=str)
hours_tbl = pd.read_csv(HOURS_FILE, encoding="utf-8-sig", dtype=str)

# 下面這些是「每次 plan_trip 都會重設」的全域變數（排程函式沿用筆記本的寫法，直接讀它們）
t0 = 0; LEG = {}; HAS_LUNCH = False; RAIN_PROB = 0; TEMP_C = None; W = 0.5; POINTS = {}
LUNCH_A, LUNCH_B, SUNSET_M = 0, 0, 0
def hm(s):
    """'09:30' → 570（分鐘）；'25:00' 這種跨午夜也可以。"""
    h, m = str(s).split(":")
    return int(h) * 60 + int(m)


def fmt(minutes):
    return f"{int(minutes) // 60:02d}:{int(minutes) % 60:02d}"


def parse_days(s):
    out = set()
    for part in str(s).split(","):
        a, _, b = part.strip().partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return out


def open_windows(spot_id, day):
    """回傳 'always'，或 [(開門, 關門, 最後入場)]（分鐘）；空串列 = 當天沒開。"""
    row = spots_tbl[spots_tbl["spot_id"] == spot_id].iloc[0]
    if str(row["always_open"]) == "1":
        return "always"
    wins = []
    for _, r in hours_tbl[hours_tbl["spot_id"] == spot_id].iterrows():
        if day.isoweekday() in parse_days(r["days"]):
            last = hm(r["last_entry"]) if pd.notna(r["last_entry"]) else hm(r["close"])
            wins.append((hm(r["open"]), hm(r["close"]), last))
    return sorted(wins)


def num(x, default=0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def spot_info(name, day):
    hit = spots_tbl[spots_tbl["name"] == name]
    if hit.empty:
        raise ValueError(f"spots.csv 找不到「{name}」，請檢查名稱")
    r = hit.iloc[0]
    windows = open_windows(r["spot_id"], day)
    # 景點表有 closed_days 欄（1=週一 … 7=週日，逗號分隔；用 tools/closed_days.py 產生草稿、人工確認後貼上）時，公休日直接視為沒營業
    cd = r.get("closed_days") if "closed_days" in spots_tbl else None
    if cd is not None and pd.notna(cd) and str(day.isoweekday()) in str(cd).replace("，", ",").replace(" ", "").split(","):
        windows = []
    return dict(name=name, id=r["spot_id"], xy=(float(r["lon"]), float(r["lat"])),
                stay=int(num(r["stay_min"], 60)), indoor=int(num(r["indoor"], 0)),
                night_mountain=int(num(r["night_mountain"], 0)),
                best=(hm(r["best_start"]), hm(r["best_end"])) if pd.notna(r["best_start"]) and pd.notna(r["best_end"]) else None,
                note=r["user_note"] if pd.notna(r["user_note"]) else "",
                windows=windows)


def min_stay_of(s):
    return s["stay"] if s.get("fixed") else min(s["stay"], max(MIN_STAY.get(s["name"], MIN_STAY_DEFAULT),
                                                              round(s["stay"] * min(STAY_FACTORS) / 5) * 5))


def weight_of(lam):
    return lambda u, v, dd: min(e["moto_time"] * (1 + lam * e["rel"]) for e in dd.values())


def leg_at(clock, a, b, route):
    slot = slot_of(int(clock // 60) % 24)
    return LEG.get((slot, a, b, route))


def simulate(order, route, limit):
    clock, ride, risk, wait, pen, notes = float(t0), 0.0, 0.0, 0.0, 0.0, []
    steps, lunched, here, dark = [], False, "起點", 0
    if t0 >= LUNCH_A or HAS_LUNCH:
        lunched = True          # 午餐時間之後才出發（視為出發前已用餐），或已指定午餐餐廳
    def take_lunch():
        nonlocal clock, lunched, pen
        if not lunched and clock >= LUNCH_A:
            if clock > LUNCH_B:
                pen += PENALTY["午餐太晚"]; notes.append(f"午餐較晚（{fmt(clock)}）")
            steps.append(dict(type="午餐", start=clock, end=clock + LUNCH_MIN)); clock += LUNCH_MIN; lunched = True
    for s in order:
        lg = leg_at(clock, here, s["name"], route)
        if lg is None:
            return None, "缺少路線資料"
        steps.append(dict(type="騎車", frm=here, to=s["name"], start=clock, end=clock + lg["分鐘"], leg=lg,
                          slot=slot_of(int(clock // 60) % 24)))
        dark += int(clock >= SUNSET_M and lg["分鐘"] > 0)
        clock += lg["分鐘"]; ride += lg["分鐘"]; risk += lg["相對風險小時"]
        arrive = arrived = clock                       # arrived＝實際騎到的時間（等開門前）
        if s.get("meal"):                              # 指定餐廳：抵達時間要落在用餐時段
            ma, mb = s["meal"]
            if arrive > mb:
                return None, f"{s['name']} 抵達 {fmt(arrive)}，超過用餐時段"
            if arrive < ma:
                wait += ma - arrive; pen += PENALTY["等待開門"] * (ma - arrive)
                notes.append(f"{s['name']}：會提早到（{fmt(arrive)}），大約要等 {ma - arrive:.0f} 分到 {fmt(ma)} 才用餐"); clock = arrive = ma
        if s["windows"] != "always":
            ok = [(o, c, l) for o, c, l in s["windows"] if arrive <= l and max(arrive, o) + s["stay"] <= c]
            if not ok:
                return None, f"{s['name']} 抵達 {fmt(arrive)}，營業時間內逛不完"
            o = ok[0][0]
            if arrive < o:
                wait += o - arrive; pen += PENALTY["等待開門"] * (o - arrive)
                notes.append(f"{s['name']}：會提早到（{fmt(arrive)}），大約要等 {o - arrive:.0f} 分，{fmt(o)} 才開門"); clock = o
            if s.get("meal") and clock > s["meal"][1]:
                return None, f"{s['name']} {fmt(clock)} 才開門，超過用餐時段"
        start, end = clock, clock + s["stay"]
        if s["best"] and (start < s["best"][0] or end > s["best"][1]):
            pen += PENALTY["建議時段外"]; notes.append(f"{s['name']} 不在建議時段 {fmt(s['best'][0])}–{fmt(s['best'][1])}")
        if s["night_mountain"] and end > SUNSET_M:
            pen += PENALTY["夜間山路"]; notes.append(f"{s['name']} 天黑後才下山")
        if s["indoor"] != 1 and RAIN_PROB >= RAIN_THRESHOLD:
            pen += PENALTY["雨天室外"] * (0.5 if s["indoor"] == 2 else 1); notes.append(f"{s['name']} 有室外區域，可能下雨")
        if s["indoor"] == 0 and TEMP_C is not None and TEMP_C >= 30 and start < hm("14:00") and end > hm("11:00"):
            pen += PENALTY["正午戶外"]; notes.append(f"{s['name']} 正午在戶外，天氣熱")
        if "夜市" in s["name"] and start < SUNSET_M:
            pen += PENALTY["夜市太早"]; notes.append(f"{s['name']} 太早到，很多攤位還沒開")
        steps.append(dict(type="參觀", spot=s, start=start, end=end, arrive=arrived, wait=start - arrived)); clock = end; here = s["name"]
        take_lunch()
    lg = leg_at(clock, here, "終點", route)
    if lg is None:
        return None, "缺少路線資料"
    steps.append(dict(type="騎車", frm=here, to="終點", start=clock, end=clock + lg["分鐘"], leg=lg,
                      slot=slot_of(int(clock // 60) % 24)))
    dark += int(clock >= SUNSET_M and lg["分鐘"] > 0)
    clock += lg["分鐘"]; ride += lg["分鐘"]; risk += lg["相對風險小時"]
    if dark:
        pen += PENALTY["天黑後騎車"] * dark; notes.append(f"天黑後還要騎 {dark} 段路")
    if not lunched and clock > LUNCH_B:          # 行程跨過午餐時間卻沒排到（例如一直在騎車或參觀）
        pen += PENALTY["午餐太晚"]; notes.append("沒有排到午餐時間")
    if clock > limit:
        return None, f"超時 {clock - limit:.0f} 分（{fmt(clock)} 才回到終點）"
    return dict(order=[s["name"] for s in order], route=route, steps=steps, end=clock, ride=ride, risk=risk,
                wait=wait, penalty=pen, notes=notes, slack=limit - clock), None


def time_issues(spots, limit):
    """排不出來時，找出「在可用時間內根本去不了」的地點：還沒開門（例如中午就想排夜市）或已經關門。
    用最快的路線估：從起點直接過去最早幾點到、逛完最少要多久、再回到終點要多久。回傳給使用者看的訊息清單。"""
    msgs = []
    for s in spots:
        if s.get("meal") or s["windows"] == "always" or not s["windows"]:
            continue
        go = [lg["分鐘"] for r in LAMBDAS if (lg := leg_at(t0, "起點", s["name"], r))]
        arr = t0 + (min(go) if go else 0)
        back = [lg["分鐘"] for r in LAMBDAS if (lg := leg_at(max(limit - 30, t0), s["name"], "終點", r))]
        back = min(back) if back else 0
        stay = min_stay_of(s)
        if any(max(arr, o) <= l and max(arr, o) + stay <= min(c, limit - back) for o, c, l in s["windows"]):
            continue
        later = [o for o, c, l in s["windows"] if o > arr]
        fits = [(o, c) for o, c, l in s["windows"] if max(arr, o) + stay <= c]       # 營業時間內逛得完的時段
        if not fits and later:
            o, c = max(((o, c) for o, c, l in s["windows"]), key=lambda w: w[1] - w[0])
            msgs.append(f"「{s['name']}」只開 {fmt(o)}–{fmt(c)}，關門前逛不完（至少要 {stay} 分）；可以拿掉它，或換一天去")
        elif later:
            msgs.append(f"「{s['name']}」{fmt(min(later))} 才開門（最快 {fmt(arr)} 就到了，會提早到要等）；逛完（至少 {stay} 分）再回到終點會超過你設定的 {fmt(limit)}。"
                        f"可以把「幾點前要回到終點」改成「不限」、晚一點出發，或拿掉它")
        else:
            close = max(c for o, c, l in s["windows"])
            msgs.append(f"「{s['name']}」已經關門：{fmt(close)} 就關了（最後入場 {fmt(max(l for o, c, l in s['windows']))}），"
                        f"從起點最快 {fmt(arr)} 才到得了，請改早一點出發或拿掉它")
    return msgs


def indoor_alternatives(selected, n=3):
    """下雨時推薦的室內景點（indoor=1、沒被選的，依瀏覽人次排序）。"""
    t = spots_tbl[(spots_tbl["indoor"].astype(str) == "1") & (~spots_tbl["name"].isin(selected))].copy()
    t["_v"] = pd.to_numeric(t["瀏覽人次"], errors="coerce").fillna(0)
    return t.sort_values("_v", ascending=False)["name"].head(n).tolist()


def scaled(spots, f):
    """第 1 層：把停留時間乘上 f（取 5 分鐘倍數），不低於最低停留時間；用餐與自訂的不縮短。"""
    out = []
    for s in spots:
        s2 = dict(s)
        if f < 1 and not s.get("fixed"):
            s2["base_stay"] = s["stay"]
            s2["stay"] = min(s["stay"], max(MIN_STAY.get(s["name"], MIN_STAY_DEFAULT), round(s["stay"] * f / 5) * 5))
        out.append(s2)
    return out


def enumerate_plans(spots, limit):
    cands, fails = [], {}
    for perm in itertools.permutations(spots):
        for route in LAMBDAS:
            r, why = simulate(perm, route, limit)
            if r:
                cands.append(r)
            else:
                fails[" → ".join(s["name"] for s in perm)] = why
    return cands, fails


def score_all(cands):
    """算分數、風險指數並排序；回傳騎乘時間最短的行程（風險指數的基準）。"""
    t_min, r_min = min(c["ride"] for c in cands), min(c["risk"] for c in cands)
    fastest = min(cands, key=lambda c: (c["ride"], c["risk"]))
    for c in cands:
        c["score"] = 100 * (W * t_min / c["ride"] + (1 - W) * r_min / max(c["risk"], 1e-9)) - c["penalty"]
        c["risk_index"] = c["risk"] / max(fastest["risk"], 1e-9) * 100
        c["風險係數"] = c["risk"] / (c["ride"] / 60) if c["ride"] > 0 else 0
    cands.sort(key=lambda c: -c["score"])
    return fastest


def plan(spots, limit):
    """依序試 STAY_FACTORS，回傳第一個有可行行程的 (縮短比例, 可行行程, 淘汰原因)。"""
    fails = {}
    for f in STAY_FACTORS:
        cands, fails = enumerate_plans(scaled(spots, f), limit)
        if cands:
            for c in cands:
                c["factor"] = f
            return f, cands, fails
    return None, [], fails


def pros_cons(c, best, fastest):
    pros, cons = [], []
    if c["ride"] - fastest["ride"] < 1:
        pros.append("騎乘時間最短")
    else:
        cons.append(f"比最快的行程多騎 {c['ride'] - fastest['ride']:.0f} 分")
    drop = 100 - c["risk_index"]
    if drop >= 5:
        pros.append(f"路線風險比最快的行程低 {drop:.0f}%")
    elif drop <= -5:
        cons.append(f"路線風險比最快的行程高 {-drop:.0f}%")
    if c["slack"] >= 45:
        pros.append(f"時間寬裕（提早 {c['slack']:.0f} 分回到終點）")
    elif c["slack"] < 15:
        cons.append("時間很緊，幾乎沒有緩衝")
    if c.get("factor", 1) < 1:
        cons.append(f"景點停留時間縮短為原本的 {c['factor']:.0%}")
    cons += c["notes"]
    return pros, cons


def draw_itinerary(c, points=None):
    """第一名（或任一個）行程的地圖：每段路依風險係數上色，景點標順序。points 用 plan_trip 回傳的 result["points"]。"""
    POINTS = points or globals()["POINTS"]
    import folium
    xs = [xy for xy in POINTS.values()]
    m = folium.Map(location=(np.mean([y for _, y in xs]), np.mean([x for x, _ in xs])), zoom_start=13, tiles=None)
    ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/"
    folium.TileLayer(tiles=ESRI + "World_Street_Map/MapServer/tile/{z}/{y}/{x}", attr="Tiles © Esri",
                     name="Esri 街道圖", max_zoom=19).add_to(m)
    color = lambda r: "#2b8a3e" if r < 1.0 else ("#f08c00" if r < 1.5 else "#e03131")
    k = 0
    for st in c["steps"]:
        if st["type"] == "騎車" and len(st["leg"]["path"]) > 1:
            lg = st["leg"]
            pts = [(G.nodes[n]["y"], G.nodes[n]["x"]) for n in lg["path"]]
            folium.PolyLine(pts, color=color(lg["風險係數"]), weight=6, opacity=0.9,
                            tooltip=f"{st['frm']} → {st['to']}｜{fmt(st['start'])} 出發、{lg['分鐘']:.0f} 分、風險係數 {lg['風險係數']:.2f}").add_to(m)
        elif st["type"] == "參觀":
            k += 1
            x, y = st["spot"]["xy"]
            folium.Marker((y, x), tooltip=f"{k}. {st['spot']['name']}（{fmt(st['start'])}–{fmt(st['end'])}）",
                          icon=folium.DivIcon(html=f'<div style="background:#1c7ed6;color:#fff;border-radius:50%;width:24px;height:24px;'
                                                   f'text-align:center;line-height:24px;font-weight:bold">{k}</div>')).add_to(m)
    sx, sy = POINTS["起點"]
    folium.Marker((sy, sx), tooltip="起點", icon=folium.Icon(color="black", icon="home")).add_to(m)
    legend = ('<div style="position: fixed; bottom: 30px; left: 30px; z-index: 9999; background: white; padding: 8px 12px; '
              'border: 1px solid #999; border-radius: 6px; font-size: 13px;"><b>路段風險係數</b><br>'
              '<span style="color:#2b8a3e">━</span> &lt; 1.0　<span style="color:#f08c00">━</span> 1.0–1.5　'
              '<span style="color:#e03131">━</span> ≥ 1.5</div>')
    m.get_root().html.add_child(folium.Element(legend))
    return m


# =====================================================================
# 自訂景點（custom_spot.build_spot 的結果）→ 排程用的格式
# =====================================================================
def spot_from_custom(c, day):
    """把 custom_spot.build_spot() 產生的景點，轉成排程用的 dict。營業時間用 Google 的每天時段。"""
    import custom_spot as cs
    w = cs.open_window(c, day.weekday())
    if w is None:
        windows, note = "always", "營業時間未知（Google 沒有資料），請自行確認"
    elif w == []:
        windows, note = [], ""
    elif w == [(0, 1440)]:
        windows, note = "always", ""
    else:
        windows, note = [(a, b, b) for a, b in w], ""
    note = "；".join(x for x in (str(c.get("user_note") or ""), note) if x)
    return dict(name=c["name"], id=c.get("spot_id", ""), xy=(float(c["lon"]), float(c["lat"])),
                stay=int(c.get("stay_min") or 60), indoor=int(c.get("indoor", 2)), night_mountain=0,
                best=None, note=note, windows=windows, custom=True)


# =====================================================================
# 給網頁用的主要函式
# =====================================================================
def plan_trip(start, selected, depart, duration_h=8, end=None, w=0.5, rain_prob=None, temp_c=None, use_weather=True,
              meals=None, stay_override=None, custom_spots=None, top_n=None):
    """排行程。
    start：出發地（站內地點名稱、地址、"緯度,經度"、(經度, 緯度) 都可以）；end：終點，None＝回到出發地。
    selected：景點名稱清單（spots.csv 的 name）。custom_spots：自訂景點清單（custom_spot.build_spot 的結果）。
    depart：出發時間（datetime）。duration_h：可用時數；None＝不限返家時間（最晚 LATEST_END）。
    w：安全偏好（0＝全看安全，1＝全看速度）。rain_prob／temp_c：None＝用天氣預報（use_weather=True）。
    meals：指定餐廳（方式 A），例如 [{"餐別": "午餐", "店名": "故宮晶華", "時段": ("11:30", "13:30"), "停留": 60, "選第幾家": 0}]；
           已經讓使用者選好店家時，可以改給 "place"（food_search.find_restaurant 回傳的其中一筆），就不會再搜尋。
    stay_override：自訂停留時間 {景點名稱: 分鐘}，不會被自動縮短。

    回傳 dict：
      ok, error                 ok=False 時 error 是可以直接顯示的訊息
      day_text                  例如「2026-12-12（週六，假日）」
      closed                    當天沒營業、被移除的景點名稱
      spots                     參與排程的景點（含營業時段、備註）
      meal_info                 指定餐廳的搜尋結果與選用的店（給畫面顯示、讓使用者確認）
      weather, rain_prob, temp_c
      factor                    停留時間縮短比例（1.0＝沒縮短；None＝怎麼縮都排不下）
      shortened                 [(景點, 原本分鐘, 縮短後分鐘)]
      table                     前幾名行程的比較表（DataFrame：順序、路線、分數、騎乘分鐘、風險指數、優點、缺點…）
      top                       前幾名行程（list；每個 plan 可以丟給 timeline()／draw_itinerary()）
      suggestions               排不下時的選項（DataFrame：拿掉哪個景點、延後返家），沒有則 None
      fails                     淘汰原因（前幾個）
      flags                     天氣等警示
      points                    {名稱: (經度, 緯度)}（畫地圖用）
      need_min, avail_min       停留時間總和、可用分鐘（給畫面提醒「時間偏緊」）
    """
    global t0, LEG, HAS_LUNCH, RAIN_PROB, TEMP_C, W, POINTS, LUNCH_A, LUNCH_B, SUNSET_M
    out = dict(ok=False, error=None, closed=[], meal_info=[], suggestions=None, fails={}, flags=[], top=[], table=None)
    stay_override = stay_override or {}
    with LOCK:
        W = w
        T0 = depart.hour * 60 + depart.minute
        AVAIL_MIN = duration_h * 60 if duration_h else hm(LATEST_END) - T0
        if AVAIL_MIN <= 0:
            out["error"] = f"出發時間已經超過 {LATEST_END}，請改早一點出發或設定可用時數"
            return out
        day_name = "一二三四五六日"[depart.isoweekday() - 1]
        out["day_text"] = f"{depart:%Y-%m-%d}（週{day_name}，{'假日' if depart.weekday() >= 5 else '平日'}）"

        # ---- 起訖點 ----
        rs = E.resolve_place(start)
        if not rs["ok"]:
            out["error"] = f"出發地：{rs['error']}"
            return out
        re_ = rs if end is None else E.resolve_place(end)
        if not re_["ok"]:
            out["error"] = f"終點：{re_['error']}"
            return out

        # ---- 景點 ----
        SPOTS = []
        for n in selected:
            try:
                s = spot_info(n, depart)
            except ValueError as e:
                out["error"] = str(e)
                return out
            SPOTS.append(s)
        for c in (custom_spots or []):
            SPOTS.append(spot_from_custom(c, depart))
        kept = []
        for s in SPOTS:
            if s["windows"] == []:
                out["closed"].append(s["name"])
                continue
            if s["name"] in stay_override:                 # 第 3 層：使用者自訂停留時間，不自動縮短
                s["stay"], s["fixed"] = int(stay_override[s["name"]]), True
            # 營業時間比最少停留時間還短（例如只開 40 分的預約導覽），就把停留時間改成整段營業時間，不然永遠排不進去
            if isinstance(s["windows"], list) and s["windows"]:
                longest = max(c - o for o, c, l in s["windows"])
                if 0 < longest < min_stay_of(s):
                    o, c, l = max(s["windows"], key=lambda w: w[1] - w[0])
                    s["stay"], s["fixed"] = longest, True
                    out["flags"].append(f"「{s['name']}」這天只開 {fmt(o)}–{fmt(c)}（{longest} 分），停留時間改成 {longest} 分；請留意是否需要預約")
            kept.append(s)
        SPOTS = kept

        # ---- 方式 A：指定餐廳 ----
        HAS_LUNCH = False
        if meals:
            from food_search import find_restaurant, describe, day_windows, hours_text
            for m in meals:
                guess = m.get("店名") or ((m.get("place") or {}).get("displayName") or {}).get("text", "")
                info = dict(餐別=m["餐別"], 店名=guess, candidates=None, chosen=None, message="")
                out["meal_info"].append(info)
                ma_, mb_ = hm(m["時段"][0]), hm(m["時段"][1])
                if ma_ >= T0 + AVAIL_MIN or mb_ <= T0:          # 行程時間沒有涵蓋這一餐（例如下午就結束卻選了晚餐）：先擋掉，不用查 Google
                    info["message"] = (f"行程時間 {fmt(T0)}–{fmt(T0 + AVAIL_MIN)} 沒有涵蓋{m['餐別']}時段 {m['時段'][0]}–{m['時段'][1]}，"
                                       f"{guess or '這家店'} 已略過")
                    continue
                if m.get("place"):
                    p = m["place"]
                else:
                    cands = find_restaurant(m["店名"], near=(rs["lat"], rs["lon"]))
                    if not cands:
                        info["message"] = "找不到這家店，請檢查店名"
                        continue
                    info["candidates"] = describe(cands, depart)
                    p = cands[min(m.get("選第幾家", 0), len(cands) - 1)]
                name = p["displayName"]["text"]
                wnd = day_windows(p, depart)
                if wnd == []:
                    info["message"] = f"{name} 週{day_name}沒有營業，已略過"
                    continue
                if wnd is None:
                    info["message"] = f"Google 沒有 {name} 的營業時間，當成用餐時段內都有營業"
                stay_m = int(m.get("停留", 60))
                if isinstance(wnd, list) and not any(max(ma_, a) <= mb_ and max(ma_, a) + stay_m <= b for a, b in wnd):
                    # 店在這一餐的時段沒開（例如午餐選了晚上才開的店、晚餐選了早餐店）：略過這一餐、照常排其他景點，不要讓整個行程排不出來
                    hours = "、".join(f"{fmt(a)}–{fmt(b % 1440)}" for a, b in wnd)
                    info["message"] = (f"{name} 在{m['餐別']}時段 {m['時段'][0]}–{m['時段'][1]} 沒有營業（週{day_name}營業 {hours}），"
                                       f"這一餐已略過；可以換一家店" + ("，或不選午餐（會自動預留午餐時間）" if m["餐別"] == "午餐" else ""))
                    continue
                loc = p["location"]
                SPOTS.append(dict(name=f"{m['餐別']}：{name}", id=p["id"], xy=(loc["longitude"], loc["latitude"]),
                                  stay=int(m.get("停留", 60)), fixed=True, indoor=1, night_mountain=0, best=None,
                                  note=hours_text(p, depart), meal=(hm(m["時段"][0]), hm(m["時段"][1])),
                                  windows="always" if wnd in ("always", None) else [(a, b, b) for a, b in wnd]))
                info["chosen"] = dict(name=name, address=p.get("formattedAddress", ""), hours=hours_text(p, depart))
            HAS_LUNCH = any(s.get("meal") and s["name"].startswith("午餐") for s in SPOTS)
        if len(SPOTS) == 0:
            out["error"] = "沒有可以排的景點（可能都剛好公休）"
            return out
        if len(SPOTS) > 8:
            out["error"] = f"景點＋餐廳共 {len(SPOTS)} 個，可能的順序太多（超過 4 萬種），請減少到 7 個以內"
            return out
        out["spots"] = SPOTS
        lunch_extra = 0 if HAS_LUNCH else LUNCH_MIN
        out["need_min"] = sum(s["stay"] for s in SPOTS) + lunch_extra
        out["avail_min"] = AVAIL_MIN

        # ---- 天氣 ----
        weather = {"ok": False}
        if use_weather and (rain_prob is None or temp_c is None):
            weather = get_weather_at(rs["lat"], rs["lon"], depart)
            if rain_prob is None:
                rain_prob = rain_prob_of(weather, manual=0)
            if temp_c is None and weather.get("ok"):
                temp_c = weather["temp_c"]
        RAIN_PROB, TEMP_C = (rain_prob if rain_prob is not None else 0), temp_c
        out.update(weather=weather, rain_prob=RAIN_PROB, temp_c=TEMP_C)

        # ---- 景點之間的路線（每個時段、三種路線） ----
        POINTS = {"起點": (rs["lon"], rs["lat"]), "終點": (re_["lon"], re_["lat"])}
        for s in SPOTS:
            POINTS[s["name"]] = s["xy"]
        NODE = {k: nearest_node(*xy) for k, xy in POINTS.items()}
        t0, t1 = T0, T0 + AVAIL_MIN
        SLOTS_NEEDED = [s for s, (a, b) in SLOT_RANGE.items() if a * 60 < min(t1 + EXTEND_MAX, 1440) and b * 60 > t0]
        WEEKEND = int(depart.weekday() >= 5)
        LEG = {}
        for slot in SLOTS_NEEDED:
            prepare_context(slot, WEEKEND, RAIN_PROB)
            for a, na in NODE.items():
                if a == "終點":
                    continue
                targets = [b for b in NODE if b != a and b != "起點" and not (a == "起點" and b == "終點")]
                paths = {name: nx.single_source_dijkstra(G, na, weight=weight_of(lam))[1] for name, lam in LAMBDAS.items()}
                for b in targets:
                    nb = NODE[b]
                    if nb == na:                               # 兩個點對到同一個路口：步行即可，不用騎車
                        for name in LAMBDAS:
                            LEG[(slot, a, b, name)] = dict(path=[na], lam=0, 分鐘=0.0, 公里=0.0, 風險係數=0.0, 相對風險小時=0.0,
                                                           需注意路段=[], 需注意路口=[], 主要道路=["步行"])
                        continue
                    base = None
                    for name, lam0 in LAMBDAS.items():
                        lam, path = lam0, paths[name][nb]
                        for _ in range(5):
                            m = metrics(path, lam)
                            if base is None:
                                base = m["分鐘"]
                            if m["分鐘"] <= MAX_DETOUR * base or lam == 0:
                                break
                            lam /= 2
                            path = shortest(na, nb, lam)
                        LEG[(slot, a, b, name)] = dict(path=path, lam=lam, 分鐘=m["分鐘"], 公里=m["公里"],
                                                       風險係數=m["風險係數"], 相對風險小時=m["風險係數"] * m["分鐘"] / 60,
                                                       需注意路段=m["需注意路段"], 需注意路口=m["需注意路口"], 主要道路=m["主要道路"],
                                                       危險路口點=E.hot_junction_points(path))     # 這個時段的高風險路口（地圖畫圈用）
        prepare_context(SLOTS_NEEDED[0], WEEKEND, RAIN_PROB)

        # ---- 排行程 ----
        LUNCH_A, LUNCH_B, SUNSET_M = hm(LUNCH_FROM), hm(LUNCH_TO), hm(SUNSET)
        FACTOR, cands, fails = plan(SPOTS, t1)
        out["factor"], out["fails"] = FACTOR, dict(list(fails.items())[:5])
        out["shortened"] = [(s["name"], s["base_stay"], s["stay"]) for s in scaled(SPOTS, FACTOR) if "base_stay" in s] if FACTOR else []
        if cands:
            fastest = score_all(cands)
            seen, top = set(), []
            for c in cands:
                key = tuple(c["order"])
                if key not in seen:
                    seen.add(key); top.append(c)
                if len(top) == (top_n or TOP_N):
                    break
            rows = []
            for i, c in enumerate(top, 1):
                p, n = pros_cons(c, top[0], fastest)
                c["pros"], c["cons"] = p, n
                rows.append({"名次": i, "順序": " → ".join(c["order"]), "路線": c["route"], "分數": round(c["score"], 1),
                             "騎乘分鐘": round(c["ride"]), "風險指數": round(c["risk_index"]), "風險係數": round(c["風險係數"], 2),
                             "回到終點": fmt(c["end"]), "優點": "；".join(p) or "—", "缺點／提醒": "；".join(n) or "—"})
            out.update(table=pd.DataFrame(rows), top=top)
        else:
            # 第 2 層：列出選項，讓使用者自己選（不自動刪除景點）
            opts = []
            for s in SPOTS:
                if s.get("meal"):
                    continue
                f, cc, _ = plan([x for x in SPOTS if x is not s], t1)
                if cc:
                    score_all(cc)
                    b = cc[0]
                    opts.append({"選項": f"拿掉「{s['name']}」", "回到終點": fmt(b["end"]),
                                 "停留時間": "照原本" if f == 1 else f"縮短為 {f:.0%}", "騎乘分鐘": round(b["ride"]),
                                 "_f": f, "_score": b["score"]})
            opts.sort(key=lambda o: (-o["_f"], -o["_score"]))
            opts = opts[:3]
            if duration_h:
                cc, _ = enumerate_plans(SPOTS, min(t1 + EXTEND_MAX, 1439))
                if cc:
                    score_all(cc)
                    b = min(cc, key=lambda c: c["end"])
                    opts.append({"選項": f"返家時間延後到 {fmt(b['end'])}（多 {b['end'] - t1:.0f} 分）", "回到終點": fmt(b["end"]),
                                 "停留時間": "照原本", "騎乘分鐘": round(b["ride"]), "_f": 1, "_score": b["score"]})
                else:
                    out["flags"].append(f"返家時間延後 {EXTEND_MAX // 60} 小時也排不下，主要是景點營業時間不夠（關門太早）")
            out["suggestions"] = pd.DataFrame(opts).drop(columns=["_f", "_score"]) if opts else None
            out["error"] = ("時間不夠：停留時間縮短到最短還是排不下，請從建議選項中選一個（拿掉景點或延後返家）" if opts
                            else "拿掉任何一個景點都排不下，請減少更多景點或改出發時間")
            out["time_issues"] = time_issues(SPOTS, t1)
            if out["time_issues"]:
                out["error"] = "有地方在你的時間內去不了：\n" + "\n".join("・" + x for x in out["time_issues"]) + "\n" + out["error"]
        if RAIN_PROB >= RAIN_THRESHOLD:
            out["flags"].append("雨天：路面濕滑、煞車距離變長，請降低車速並加大車距")
            outdoor = [s["name"] for s in SPOTS if s["indoor"] != 1 and not s.get("meal")]
            alt = indoor_alternatives([s["name"] for s in SPOTS])
            if outdoor and alt:
                out["flags"].append(f"降雨機率 {RAIN_PROB:.0f}%：{'、'.join(outdoor)} 有室外區域，可以考慮換成室內景點，例如 {'、'.join(alt)}")
        elif RAIN_PROB >= 30:
            out["flags"].append("可能下雨，建議攜帶雨具")
        out["flags"].append("營業時間以官方公告為準；特殊休館日請看景點備註。")
        out["points"] = dict(POINTS)
        out["start_label"], out["end_label"] = rs["label"], re_["label"]
        out["depart"] = depart
        out["ok"] = bool(cands)
    if cands:
        try:                                   # 記錄排成功的景點組合，給「熱門行程」用；記錄失敗不影響排行程
            import popularity
            popularity.record(selected)
        except Exception as e:
            print("熱門紀錄失敗：", e)
    return out


def timeline(c):
    """一個行程（plan_trip 回傳的 top 裡的一個）的時間軸 DataFrame。騎車的每一段附 Google 地圖連結（近似路線）。"""
    lines = []
    for st in c["steps"]:
        if st["type"] == "騎車" and st["leg"]["分鐘"] == 0:
            lines.append({"時間": fmt(st["start"]), "項目": f"🚶 {st['frm']} → {st['to']}", "說明": "距離很近，步行即可",
                          "主要道路": "", "需注意": "", "Google地圖": ""})
        elif st["type"] == "騎車":
            lg = st["leg"]
            url = E.google_maps_url(lg["path"], 3)[0] if len(lg["path"]) > 1 else ""
            lines.append({"時間": f"{fmt(st['start'])}–{fmt(st['end'])}", "項目": f"🛵 {st['frm']} → {st['to']}",
                          "說明": f"{lg['分鐘']:.0f} 分、{lg['公里']:.1f} 公里、風險係數 {lg['風險係數']:.2f}（{st['slot']}）",
                          "主要道路": " → ".join(lg["主要道路"][:4]),
                          "需注意": "、".join(dict.fromkeys(lg["需注意路段"] + lg["需注意路口"])) or "無", "Google地圖": url})
        elif st["type"] == "參觀":
            s = st["spot"]
            if st.get("wait", 0) >= 5:
                lines.append({"時間": f"{fmt(st['arrive'])}–{fmt(st['start'])}", "項目": "⏳ 等開門" if not s.get("meal") else "⏳ 等用餐時間",
                              "說明": f"會提早到，大約要等 {st['wait']:.0f} 分（可以先在附近逛逛）", "主要道路": "", "需注意": "", "Google地圖": ""})
            lines.append({"時間": f"{fmt(st['start'])}–{fmt(st['end'])}", "項目": ("🍱 " if s.get("meal") else "📍 ") + s["name"],
                          "說明": f"停留 {s['stay']} 分" + (f"（原本 {s['base_stay']} 分）" if "base_stay" in s else ""),
                          "主要道路": "", "需注意": s["note"] or "", "Google地圖": ""})
        else:
            lines.append({"時間": f"{fmt(st['start'])}–{fmt(st['end'])}", "項目": "🍱 午餐", "說明": "地點自行安排（可用 lunch_suggestions 推薦）",
                          "主要道路": "", "需注意": "", "Google地圖": ""})
    return pd.DataFrame(lines)


def trip_google_url(result, c, max_waypoints=9, mode="two-wheeler"):
    """整趟行程的 Google 地圖連結：起點 → 依序經過每個景點 → 終點（景點當停靠點）。
    Google 的中途點上限：手機瀏覽器 3 個、其他 9 個；景點超過上限時只能分段開（請用 timeline 裡每一段的連結）。"""
    from urllib.parse import quote
    pts = result["points"]
    ll = lambda xy: f"{xy[1]:.6f},{xy[0]:.6f}"
    stops = [pts[n] for n in c["order"]]
    if len(stops) > max_waypoints:
        return None
    url = (f"https://www.google.com/maps/dir/?api=1&origin={ll(pts['起點'])}&destination={ll(pts['終點'])}&travelmode={mode}")
    if stops:
        url += "&waypoints=" + quote("|".join(ll(x) for x in stops), safe=",")
    return url


def lunch_suggestions(result, c, top=5, **kw):
    """方式 B：用這個行程「午餐前那個景點」的位置，查午餐時間有營業的附近餐廳（food_search.search_food）。
    回傳（說明文字, DataFrame 或 None）。行程沒有排午餐時回傳（說明, None）。"""
    from food_search import search_food
    last_spot = None
    for st in c["steps"]:
        if st["type"] == "參觀":
            last_spot = st["spot"]
        if st["type"] == "午餐":
            lunch_at = result["depart"].replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(minutes=st["start"])
            lon, lat = last_spot["xy"] if last_spot else result["points"]["起點"]
            where = last_spot["name"] if last_spot else result["start_label"]
            return f"午餐 {lunch_at:%H:%M}，在「{where}」附近", search_food(lat, lon, lunch_at, minutes=LUNCH_MIN, top=top, **kw)
    return "這個行程沒有安排午餐", None
