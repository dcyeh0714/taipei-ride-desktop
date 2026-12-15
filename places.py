"""地點輸入（機車、腳踏車共用）：起點、終點可以是「景點／地標名稱、地址、經緯度、地圖點選的座標」。

用法：
    from places import PlaceResolver
    resolver = PlaceResolver(snap=引擎的 snap 函式, places={"台北車站": (121.5170, 25.0478), ...})
    r = resolver.resolve("士林夜市")        # 回傳 dict：ok、label、lon、lat、source、node、snap_m、warnings、candidates、error
    resolver.search("夜市")                # 站內地點的候選清單（給下拉選單）

snap(lon, lat) 由各引擎提供：回傳 (最近路口的編號, 該路口的經度, 緯度)。機車、腳踏車的路網不同，所以各給各的。
地址搜尋：有 Google 金鑰用 Google Geocoding API（台灣地址準很多），沒有或查不到才用 OSM 的 Nominatim。
"""
import os
import re
import math
import difflib

import pandas as pd
import requests

from config import GOOGLE_API_KEY

TAIPEI_BBOX = (121.45, 24.96, 121.67, 25.21)      # 台北市範圍（經度最小, 緯度最小, 經度最大, 緯度最大），粗略的外框
SNAP_WARN_M, SNAP_FAIL_M = 300, 1000               # 離最近可騎道路超過 300 公尺警告、超過 1000 公尺視為失敗
UA = {"User-Agent": "moto-risk-route-planner-demo"}

ANCHORS = {"台北車站": (121.5170, 25.0478), "西門町": (121.5081, 25.0421), "忠孝敦化": (121.5495, 25.0412),
           "士林捷運站": (121.5256, 25.0936), "內湖科學園區": (121.5755, 25.0817)}      # 預設出發點 (經度, 緯度)

GEOCODE_LOG = []          # 最近一次地址搜尋的過程（用哪個服務、查了什麼、結果或錯誤）
_GEO_CACHE = {}           # 只快取「成功」的結果；失敗不快取，網路暫時不通時下次還能重查


def load_places(spots_csv, anchors=None):
    """站內地點：出發點 + 景點表。景點表的名稱欄可以叫「name」或「名稱」。回傳 {名稱: (經度, 緯度)}。"""
    places = dict(ANCHORS if anchors is None else anchors)
    if spots_csv and os.path.exists(spots_csv):
        spots = pd.read_csv(spots_csv, encoding="utf-8-sig")
        col = "name" if "name" in spots else "名稱"
        for _, r in spots.dropna(subset=["lon", "lat"]).iterrows():
            places.setdefault(str(r[col]), (float(r["lon"]), float(r["lat"])))
    return places


def hav_m(lon1, lat1, lon2, lat2):
    """兩點距離（公尺，平面近似；台北市範圍內夠準）。"""
    la = math.radians((lat1 + lat2) / 2)
    return math.hypot((lat2 - lat1) * 111320.0, (lon2 - lon1) * 111320.0 * math.cos(la))


# ---------- 地址搜尋 ----------
def _query_variants(q):
    """把地址整理成幾種寫法依序試：去郵遞區號、臺／台互換、「路名, 區, 市」的順序（Nominatim 比較吃這種）、只留路名。"""
    q0 = re.sub(r"^\s*\d{3,6}\s*", "", str(q).strip())
    q0 = re.sub(r"(?<=[區鄉鎮])[^區路街道巷弄段號]{1,4}里(?=[^里])", "", q0)       # 地址常夾「○○里」「○鄰」，地圖資料裡沒有，先拿掉
    q0 = re.sub(r"\d+鄰", "", q0)
    out = []
    for t in (q0, q0.replace("台", "臺"), q0.replace("臺", "台")):
        if t not in out:
            out.append(t)
    m = re.match(r"^(?P<city>[^市縣]{1,3}[市縣])?(?P<dist>[^區鄉鎮市]{1,3}[區鄉鎮市])?(?P<rest>.+)$", q0)
    if m and m.group("rest"):
        parts = [m.group("rest").strip()] + [p for p in (m.group("dist"), m.group("city")) if p]
        for t in (", ".join(parts), parts[0] + ", " + ", ".join(parts[1:]).replace("台", "臺") if len(parts) > 1 else ""):
            if t and t not in out:
                out.append(t)
        if m.group("dist") and parts[0] not in out:
            out.append(parts[0])                 # 只剩路名／門牌，靠台北範圍框住
    return out


def _geocode_google(q):
    r = requests.get("https://maps.googleapis.com/maps/api/geocode/json", timeout=15,
                     params={"address": q, "region": "tw", "language": "zh-TW", "key": GOOGLE_API_KEY,
                             "bounds": "24.96,121.45|25.21,121.67"})
    js = r.json()
    GEOCODE_LOG.append(f"Google｜{q}｜HTTP {r.status_code}｜status={js.get('status')}｜{js.get('error_message', '')}")
    if js.get("status") == "OK" and js.get("results"):
        x = js["results"][0]
        return x["geometry"]["location"]["lng"], x["geometry"]["location"]["lat"], x["formatted_address"]
    return None


def _geocode_osm(q, bounded):
    params = {"q": q, "format": "json", "limit": 1, "countrycodes": "tw", "accept-language": "zh-TW"}
    if bounded:
        params.update(viewbox="121.40,25.22,121.70,24.93", bounded=1)
    r = requests.get("https://nominatim.openstreetmap.org/search", headers=UA, params=params, timeout=15)
    try:
        js = r.json()
    except ValueError:
        GEOCODE_LOG.append(f"OSM｜{q}｜HTTP {r.status_code}｜回傳不是 JSON（可能被擋或超過使用頻率）：{r.text[:80]}")
        return None
    GEOCODE_LOG.append(f"OSM｜{q}｜{'框台北' if bounded else '不框'}｜HTTP {r.status_code}｜{len(js)} 筆")
    if js:
        return float(js[0]["lon"]), float(js[0]["lat"]), js[0]["display_name"]
    return None


def geocode(q):
    """地址或地名 → (lon, lat, 顯示名稱, 來源)；查不到或連不上回傳 None（原因看 GEOCODE_LOG）。"""
    q = str(q).strip()
    if q in _GEO_CACHE:
        return _GEO_CACHE[q]
    GEOCODE_LOG.clear()
    found = None
    try:
        if GOOGLE_API_KEY:
            for v in _query_variants(q)[:2]:
                g = _geocode_google(v)
                if g:
                    found = (*g, "Google")
                    break
        if not found:                                   # Google 沒金鑰、或沒查到 → 再用 OSM 試各種寫法
            for v in _query_variants(q):
                for bounded in (True, False):
                    g = _geocode_osm(v, bounded)
                    if g:
                        found = (*g, "OSM")
                        break
                if found:
                    break
    except Exception as e:                              # 連不上要讓使用者知道，不要悄悄當成「找不到」
        GEOCODE_LOG.append(f"連線失敗：{type(e).__name__}: {e}")
        return None
    if found:
        _GEO_CACHE[q] = found
    return found


def parse_coords(s):
    """接受 '25.04, 121.52'（緯度,經度）或 '121.52, 25.04'（經度,緯度）；回傳 (經度, 緯度)，不是座標回傳 None。"""
    try:
        a, b = [float(v) for v in str(s).replace("，", ",").replace(";", ",").split(",")]
    except ValueError:
        return None
    return (b, a) if 24 <= a <= 26 and 120 <= b <= 123 else (a, b)


class PlaceResolver:
    """把使用者的輸入整理成可以規劃路線的點。每個引擎各有一個（路網不同，snap 不同）。"""

    def __init__(self, snap, places):
        self.snap = snap            # snap(lon, lat) → (路口編號, 經度, 緯度)
        self.places = places        # {名稱: (經度, 緯度)}

    def add_place(self, name, lon, lat):
        """加一個站內地點（例如使用者搜尋後加入的自訂景點）。"""
        self.places[str(name)] = (float(lon), float(lat))

    def search(self, q, n=8):
        """依輸入的文字找站內地點（給下拉選單／候選清單用）：完全相同 > 開頭相同 > 包含 > 字形相近。"""
        q = str(q).strip()
        if not q:
            return []
        names = list(self.places)
        out = [x for x in names if x == q] + [x for x in names if x.startswith(q) and x != q] \
            + [x for x in names if q in x and not x.startswith(q)]
        for x in difflib.get_close_matches(q, names, n=n, cutoff=0.5):
            if x not in out:
                out.append(x)
        return out[:n]

    def resolve(self, x, allow_geocode=True):
        """x 可以是：站內地點名稱、地址、"緯度,經度" 字串、或 (經度, 緯度)（地圖點選拿到的）。
        回傳 dict：ok、label、lon、lat、source（座標／站內地點／地址搜尋）、node（路網上最近的路口）、
        snap_m（離該路口幾公尺）、warnings、candidates（名稱不唯一時給使用者選）、error（失敗原因）。"""
        P = self.places
        res = dict(ok=False, label=str(x), lon=None, lat=None, source=None, node=None, snap_m=None,
                   warnings=[], candidates=[], error=None)
        if isinstance(x, (tuple, list)) and len(x) >= 2:                       # 地圖點選或直接給座標 (lon, lat)
            res.update(lon=float(x[0]), lat=float(x[1]), source="座標", label=f"{float(x[1]):.5f}, {float(x[0]):.5f}")
        else:
            s = str(x).strip()
            c = parse_coords(s)
            if c:
                res.update(lon=c[0], lat=c[1], source="座標", label=f"{c[1]:.5f}, {c[0]:.5f}")
            elif s in P:
                res.update(lon=P[s][0], lat=P[s][1], source="站內地點", label=s)
            else:
                cand = self.search(s)
                subs = [n for n in cand if s in n]
                # 只有「打的字包含在地點名稱裡」或「字形非常接近（≥ 0.75）」才自動採用；
                # 原本 0.5 的門檻會把「新竹車站」對到「台北車站」，所以不夠像的改去查地址，候選清單照樣給使用者選
                close = difflib.get_close_matches(s, list(P), n=2, cutoff=0.75)
                if len(subs) == 1 or (not subs and len(close) == 1):
                    n = (subs or close)[0]
                    res.update(lon=P[n][0], lat=P[n][1], source="站內地點", label=n)
                    res["warnings"].append(f"「{s}」比對到「{n}」")
                elif len(subs) > 1:
                    res.update(candidates=subs, error=f"「{s}」符合多個地點，請從候選中選一個")
                    return res
                elif allow_geocode:
                    g = geocode(s)
                    if g is None:
                        why = GEOCODE_LOG[-1] if GEOCODE_LOG else ""
                        net = "連線失敗" in why
                        res.update(candidates=cand,
                                   error=f"找不到「{s}」。" + ("網路無法連上地址搜尋服務，請稍後再試，或改用下拉選單／在地圖上點選位置。" if net
                                                          else "地址搜尋沒有結果；請改用下拉選單選景點，或在地圖上點選位置。"))
                        return res
                    res.update(lon=g[0], lat=g[1], source=f"地址搜尋({g[3]})", label=g[2])
                    res["warnings"].append("地址搜尋的結果可能不準，請確認地圖上的位置")
                else:
                    res.update(candidates=cand, error=f"找不到「{s}」")
                    return res
        x0, y0, x1, y1 = TAIPEI_BBOX
        if not (x0 <= res["lon"] <= x1 and y0 <= res["lat"] <= y1):
            res["error"] = "這個位置不在台北市範圍內（目前只支援台北市）"
            return res
        node, nlon, nlat = self.snap(res["lon"], res["lat"])                # 路網上最近的路口
        d = hav_m(res["lon"], res["lat"], nlon, nlat)
        res.update(node=node, snap_m=round(d))
        if d > SNAP_FAIL_M:
            res["error"] = f"離最近的可通行道路 {d:.0f} 公尺，太遠了（可能在公園、山區或河濱），請改選道路附近的點"
            return res
        if d > SNAP_WARN_M:
            res["warnings"].append(f"離最近的可通行道路 {d:.0f} 公尺，起訖點會移到最近的路口")
        res["ok"] = True
        return res

    def xy(self, x):
        """回傳 (經度, 緯度)；輸入不合法就丟出 ValueError（訊息可以直接顯示給使用者）。"""
        r = self.resolve(x)
        if not r["ok"]:
            raise ValueError(r["error"] + (f" 候選：{'、'.join(r['candidates'])}" if r["candidates"] else ""))
        return (r["lon"], r["lat"])
