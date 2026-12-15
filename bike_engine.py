"""腳踏車路線引擎：起點 →（步行）借車站 →（騎車）還車站 →（步行）終點，三條路線（最短距離／車道優先／最低風險）。
由 bike_route_system_輸入版6.ipynb 整理而來（演算法、參數都沒有改；說明請看筆記本）。

★ import 這個模組時就會載入官方車道、腳踏車路網、風險表、YouBike 站（第一次約 30～90 秒，車道比對最久）。
  Streamlit 建議用 @st.cache_resource 包起來（見 README）。需要 geopandas、shapely、osmnx（pyproj 可有可無）。

★ 主要函式（給網頁用）：
  plan_bike(start, end, depart=None, rain_prob=None, use_google_time=False) → dict（見函式說明）
  draw_bike_map(...)：folium 地圖
  resolve_place(x) / search_places(q)：地點輸入（places.py）

★ 注意：set_costs() 會把成本寫到共用的路網 G 上，plan_bike() 已經用 LOCK 排隊。
  風險來自「機車」事故資料（新版路段＋路口風險表，和機車引擎同一份），換成全市百分位（0～1）使用，是相對指標，不是腳踏車事故機率。
  路線成本＝路段（長度 ×（1＋風險權重 × 路段百分位））＋ 路口（風險權重 × 200 公尺 × 路口百分位）。
"""
# ===== 1. 設定 =====
from pathlib import Path
import requests
from config import GOOGLE_API_KEY, DATA_DIR, data_path
from places import PlaceResolver, load_places, hav_m as _hav_m
BIKE_LANE_CSV = DATA_DIR / "台北市_自行車道-市區.csv"               # 官方自行車道資料（你下載的那份）
RISK_SEG_CSV  = data_path("seg_edge_risk_lookup.csv")    # 新版風險表：路段（和機車引擎同一份；沒有 .csv 時自動讀 .csv.gz）
RISK_NODE_CSV = data_path("node_edge_risk_lookup.csv")   # 新版風險表：路口
YOUBIKE_CSV   = DATA_DIR / "taipei_youbike_stations.csv"       # TDX 抓的 YouBike 站點
GRAPH_CACHE   = DATA_DIR / "bike_graph.graphml"         # 路網快取（自動產生）


# --- 風險表 ---
# 新版風險表的 risk_rate 是相對事故率（單位不直觀），這裡在「每個情境（時段×平假日×晴雨）」內換成全市百分位（0～1），
# 和舊版的 risk_pct 一樣是 0～1，所以 ALPHA、ALPHA_SAFE 的意思不變。
NODE_ZONE_M = 200       # 路口影響範圍（公尺）：經過一個路口，成本加上「ALPHA × 200 公尺 × 路口風險百分位」（和機車引擎同一個值）
NODE_HOT = 0.95         # 路口風險百分位 ≥ 0.95（全市前 5%）算「高風險路口」，轉彎指引與地圖會標出

# --- YouBike 欄位（None = 自動猜）---
YB_LAT_COL, YB_LON_COL, YB_NAME_COL = None, None, None

# --- 路線參數 ---
LANE_BUFFER_M = 15      # 官方車道與 OSM 道路中心線容許距離（公尺）
LANE_MATCH_RATIO = 0.5  # edge 有多少比例落在車道緩衝區內才算「有車道」
ALPHA = 1.0             # 風險權重：越大越避開危險路段
BETA  = 0.3             # 有車道的折扣：0.3 = 有車道的路段成本打 7 折（只用在「車道優先」路線）
ALPHA_SAFE = 3.0        # 「最低風險」路線的風險權重（不給車道折扣，只看風險；越大越繞路避開危險）

# 兩段座標與別的路段完全重複（官方填錯），排除
BAD_LANE_NAMES = ["懷寧街", "芳蘭路西側人行道"]

# --- 出發時間與天氣 ---
from datetime import datetime
MANUAL_RAIN_PROB = 0     # 天氣查不到時用的降雨機率 %
SPOTS_CSV = data_path("spots.csv")      # 景點表（給「站內地點」用）
YB_WARN_M = 800                          # 起點／終點離最近 YouBike 站超過幾公尺就提醒



# ===== 2. 官方自行車道：TWD97 → WGS84 =====
import math, json
import pandas as pd
import numpy as np
import geopandas as gpd
from shapely.geometry import LineString, MultiLineString

try:
    from pyproj import Transformer
    _tf = Transformer.from_crs(3826, 4326, always_xy=True)
    def twd97_to_wgs84(x, y): return _tf.transform(x, y)
except ImportError:
    def twd97_to_wgs84(x, y):   # 沒有 pyproj 時的備用公式（TM2, 中央經線 121）
        a, b, k0, dx = 6378137.0, 6356752.314245, 0.9999, 250000
        lon0 = math.radians(121); e = math.sqrt(1 - b**2/a**2); x -= dx
        mu = (y/k0) / (a*(1 - e**2/4 - 3*e**4/64 - 5*e**6/256))
        e1 = (1-math.sqrt(1-e**2))/(1+math.sqrt(1-e**2))
        fp = (mu + (3*e1/2-27*e1**3/32)*math.sin(2*mu) + (21*e1**2/16-55*e1**4/32)*math.sin(4*mu)
              + (151*e1**3/96)*math.sin(6*mu) + (1097*e1**4/512)*math.sin(8*mu))
        e2 = (e*a/b)**2; C1 = e2*math.cos(fp)**2; T1 = math.tan(fp)**2
        R1 = a*(1-e**2)/(1-e**2*math.sin(fp)**2)**1.5; N1 = a/math.sqrt(1-e**2*math.sin(fp)**2)
        D = x/(N1*k0)
        lat = fp - (N1*math.tan(fp)/R1)*(D**2/2 - (5+3*T1+10*C1-4*C1**2-9*e2)*D**4/24
                                          + (61+90*T1+298*C1+45*T1**2-3*C1**2-252*e2)*D**6/720)
        lon = lon0 + (D - (1+2*T1+C1)*D**3/6 + (5-2*C1+28*T1-3*C1**2+8*e2+24*T1**2)*D**5/120)/math.cos(fp)
        return math.degrees(lon), math.degrees(lat)

def to_geom(xs, ys):
    parts = []
    for px, py in zip(str(xs).split("#"), str(ys).split("#")):
        X = [float(v) for v in px.split(",") if v.strip()]
        Y = [float(v) for v in py.split(",") if v.strip()]
        if len(X) != len(Y) or len(X) < 2:
            continue
        parts.append(LineString([twd97_to_wgs84(x, y) for x, y in zip(X, Y)]))
    if not parts: return None
    return parts[0] if len(parts) == 1 else MultiLineString(parts)

raw = pd.read_csv(BIKE_LANE_CSV, dtype=str).dropna(how="all")
raw = raw[raw["路徑（X）"].notna() & ~raw["路段名稱"].isin(BAD_LANE_NAMES)].copy()
raw["lane_id"] = raw["路段序號"].fillna(pd.Series([f"NOID_{i}" for i in raw.index], index=raw.index))
raw["geometry"] = [to_geom(x, y) for x, y in zip(raw["路徑（X）"], raw["路徑（Y）"])]
lanes = gpd.GeoDataFrame(
    raw[["lane_id", "路段名稱", "自行車道類型", "自行車道寬度（M）", "自行車道長度（M）", "geometry"]]
      .rename(columns={"路段名稱": "lane_name", "自行車道類型": "lane_type",
                       "自行車道寬度（M）": "lane_width_m", "自行車道長度（M）": "lane_len_m"}),
    geometry="geometry", crs=4326).dropna(subset=["geometry"])
print("官方車道段數:", len(lanes))


# ===== 3. OSM 腳踏車路網 =====
import osmnx as ox

if GRAPH_CACHE.exists():
    G = ox.load_graphml(GRAPH_CACHE)
else:
    G = ox.graph_from_place("臺北市, 臺灣", network_type="bike")   # 已排除高速公路、bicycle=no 的路
    ox.save_graphml(G, GRAPH_CACHE)
print("節點:", len(G.nodes), " 路段:", len(G.edges))

edges = ox.graph_to_gdfs(G, nodes=False).reset_index()
edges["hw"] = edges["highway"].astype(str)


# ===== 3-1. 移除快速道路、公車專用道 =====
edges["name_s"] = edges["name"].astype(str)          # OSM 的 name 有時是 list，先轉字串

trunk = edges[edges["hw"].str.contains("motorway|trunk")]
print("motorway/trunk edge:", len(trunk))
# print(trunk[["name_s", "hw"]].drop_duplicates().head(30))   # 台灣很多一般省道市區段也標 trunk，腳踏車可以騎，不要全刪

# 只刪真的不能騎的：motorway、公車專用道（busway，例如仁愛路、信義路的公車專用道，腳踏車不能騎），或名稱有 快速/高架 的
bad = edges[edges["hw"].str.contains("motorway|busway") | edges["name_s"].str.contains("快速|高架")]
print("刪除:", len(bad), "筆（其中公車專用道", int(edges.loc[bad.index, "hw"].str.contains("busway").sum()), "筆）")
G.remove_edges_from(list(zip(bad["u"], bad["v"], bad["key"])))
# 刪掉之後，有些節點可能變成孤島（例如只連著公車專用道），只留彼此都到得了的最大一塊路網，避免找不到路線
import networkx as nx
main = max(nx.strongly_connected_components(G), key=len)
n_before = G.number_of_nodes()
G = G.subgraph(main).copy()
edges = edges.drop(bad.index)
edges = edges[edges["u"].isin(main) & edges["v"].isin(main)].reset_index(drop=True)
print(f"只留連通的路網：節點 {n_before} → {G.number_of_nodes()}")


# ===== 4. 標記有官方自行車道／自行車專用道的路段 =====
E = edges[["u", "v", "key", "geometry"]].to_crs(3826)
L = lanes.to_crs(3826).copy()
L["geometry"] = L.buffer(LANE_BUFFER_M)

inter = gpd.overlay(E, L[["lane_id", "lane_name", "lane_type", "geometry"]],
                    how="intersection", keep_geom_type=False)
inter["overlap_m"] = inter.length
best = (inter.sort_values("overlap_m", ascending=False)
             .drop_duplicates(["u", "v", "key"])[["u", "v", "key", "lane_id", "lane_name", "lane_type", "overlap_m"]])

edges = edges.drop(columns=[c for c in ["lane_id", "lane_name", "lane_type", "overlap_m"] if c in edges], errors="ignore")
edges = edges.merge(best, on=["u", "v", "key"], how="left")
edges["edge_len"] = E.length.values
edges["has_official_lane"] = (edges["overlap_m"].fillna(0) / edges["edge_len"]) >= LANE_MATCH_RATIO
edges["is_cycleway"] = edges["hw"].str.contains("cycleway")
edges["bike_friendly"] = edges["has_official_lane"] | edges["is_cycleway"]

km = lambda m: round(m.sum() / 1000, 1)
print("有官方車道:", km(edges.loc[edges.has_official_lane, "edge_len"]), "km")
print("自行車專用道(含河濱):", km(edges.loc[edges.is_cycleway, "edge_len"]), "km")
matched = set(best["lane_id"])
print("對不到 OSM 的官方車道（可能已拆除或位置偏移）:", len(set(lanes.lane_id) - matched), "段")


# ===== 5. 機車風險表 =====
import re
SCEN = ["slot", "weekend", "rain"]
risk_all = pd.read_csv(RISK_SEG_CSV, dtype={"edge_id": str}, usecols=["edge_id", *SCEN, "risk_rate"])
risk_all["risk_pct"] = risk_all.groupby(SCEN)["risk_rate"].rank(pct=True)      # 同一個情境內的全市百分位（0～1）
uv = risk_all["edge_id"].str.split("_", expand=True)
risk_all["u"], risk_all["v"] = uv[0].astype("int64"), uv[1].astype("int64")
edges["u"], edges["v"] = edges["u"].astype("int64"), edges["v"].astype("int64")

node_all = pd.read_csv(RISK_NODE_CSV, dtype={"edge_id": str}, usecols=["edge_id", "name", *SCEN, "risk_rate"])
node_all["risk_pct"] = node_all.groupby(SCEN)["risk_rate"].rank(pct=True)
node_all["node"] = node_all["edge_id"].astype("int64")                          # 路口表的 edge_id 就是路口（節點）id
NODE_NAME = node_all.drop_duplicates("node").set_index("node")["name"].to_dict()
_in_graph = set(G.nodes)
print(f"路段表 {risk_all['edge_id'].nunique()} 段；路口表 {node_all['node'].nunique()} 個路口，"
      f"其中 {sum(n in _in_graph for n in NODE_NAME)} 個在腳踏車路網上")

# 從時段字串裡抓出小時範圍，例如「早峰（6-9）」→ 6~9
SLOTS = {}
for sname in risk_all["slot"].unique():
    nums = re.findall(r"\d+", str(sname))
    if len(nums) >= 2:
        SLOTS[sname] = (int(nums[0]), int(nums[1]))
print("時段:", SLOTS)

def slot_of(hour):
    for sname, (a, b) in SLOTS.items():
        if (a <= hour < b) if a < b else (hour >= a or hour < b):   # 跨午夜的時段，例如 21-24 / 22-6
            return sname
    return list(SLOTS)[0]


# ===== 5.5 天氣（weather.py） =====
from weather import get_weather_at, rain_prob_of, format_weather, bike_weather_warnings, TZ


# ===== 6. 依出發時間＋天氣算成本 =====
SERVICE_PENALTY = 1.5   # service 道路（停車場通道、大樓車道、社區內部道路）成本 ×1.5：不禁止，但能不走就不走（Google 的自行車模式通常不走這些）

def set_costs(depart, rain_prob):
    global edges
    slot, weekend, p = slot_of(depart.hour), int(depart.weekday() >= 5), rain_prob / 100
    r = risk_all[(risk_all["slot"] == slot) & (risk_all["weekend"] == weekend)]
    r = r.groupby(["u", "v", "rain"])["risk_pct"].mean().unstack("rain")
    dry, wet = r.get(0), r.get(1)
    if dry is None: dry = wet
    if wet is None: wet = dry
    risk_now = ((1 - p) * dry + p * wet.reindex(dry.index).fillna(dry)).rename("risk").reset_index()

    e = edges.drop(columns=["risk"], errors="ignore").merge(risk_now, on=["u", "v"], how="left")
    low, mid = risk_now["risk"].quantile(0.1), risk_now["risk"].median()
    e["risk_filled"] = e["risk"].isna()
    e.loc[e["risk"].isna() & e["is_cycleway"], "risk"] = low
    e["risk"] = e["risk"].fillna(mid)

    # 路口：同樣用降雨機率混合晴天與雨天的百分位；不在路口表的節點視為非路口（0）
    nr = node_all[(node_all["slot"] == slot) & (node_all["weekend"] == weekend)].groupby(["node", "rain"])["risk_pct"].mean().unstack("rain")
    nd, nw = nr.get(0), nr.get(1)
    if nd is None: nd = nw
    if nw is None: nw = nd
    node_now = ((1 - p) * nd + p * nw.reindex(nd.index).fillna(nd)).to_dict()
    e["node_risk"] = e["v"].map(node_now).fillna(0.0)            # 這段路「進入的路口」的風險百分位

    r_norm = (e["risk"] / e["risk"].quantile(0.99)).clip(upper=1.5)
    svc = np.where(e["hw"].str.contains("service"), SERVICE_PENALTY, 1.0)
    e["short_cost"] = e["edge_len"] * svc                         # 最短距離（service 道路加成本）
    # 路段成本 + 路口成本：經過一個路口，等於多騎 NODE_ZONE_M 公尺 × 路口風險百分位 × 風險權重（車道折扣只算在路段上）
    e["bike_cost"] = (e["edge_len"] * (1 + ALPHA * r_norm) * np.where(e["bike_friendly"], 1 - BETA, 1)
                      + ALPHA * NODE_ZONE_M * e["node_risk"]) * svc                  # 車道優先：有車道打折
    e["safe_cost"] = (e["edge_len"] * (1 + ALPHA_SAFE * r_norm) + ALPHA_SAFE * NODE_ZONE_M * e["node_risk"]) * svc   # 最低風險：不看車道
    for row in e[["u", "v", "key", "bike_cost", "safe_cost", "short_cost", "edge_len", "risk", "risk_filled", "bike_friendly", "node_risk"]].itertuples(index=False):
        d = G[row.u][row.v][row.key]
        d["bike_cost"], d["safe_cost"], d["len_m"], d["risk"] = row.bike_cost, row.safe_cost, row.edge_len, row.risk
        d["short_cost"], d["node_risk"] = row.short_cost, row.node_risk
        d["risk_filled"], d["bike_friendly"] = bool(row.risk_filled), bool(row.bike_friendly)
    edges = e
    return {"時段": slot, "假日": bool(weekend), "降雨機率": rain_prob,
            "對到風險值比例_%": round((~e["risk_filled"]).mean() * 100, 1),
            "路口數（路口表）": int(sum(1 for n in node_now if n in _in_graph))}


# ===== 7. YouBike 站點 =====
yb = pd.read_csv(YOUBIKE_CSV)
def guess(cols, keys):
    for c in cols:
        if any(k in c.lower() for k in keys): return c
lat_c = YB_LAT_COL or guess(yb.columns, ["lat", "緯度"])
lon_c = YB_LON_COL or guess(yb.columns, ["lon", "lng", "經度"])
name_c = YB_NAME_COL or guess(yb.columns, ["name", "名稱", "sna", "站名"])
print("使用欄位:", lat_c, lon_c, name_c)
if name_c is None:                      # 找不到站名欄位 → 用編號代替
    name_c = "yb_name"
    yb["yb_name"] = "YouBike 站 " + yb.index.astype(str)
yb = yb.dropna(subset=[lat_c, lon_c]).rename(columns={lat_c: "lat", lon_c: "lon", name_c: "yb_name"})
yb[["lat", "lon"]] = yb[["lat", "lon"]].astype(float)

def nearest_station(lat, lon):
    d = (yb["lat"] - lat) ** 2 + ((yb["lon"] - lon) * math.cos(math.radians(lat))) ** 2
    return yb.loc[d.idxmin()]
print(len(yb), "站")


# ===== 7.5 地點輸入 =====
# ---- 地點輸入（共用模組 places.py；這裡只提供腳踏車路網的 snap） ----
_ids = np.array(list(G.nodes))
_xy = np.array([(G.nodes[n]["y"], G.nodes[n]["x"]) for n in _ids])          # (緯度, 經度)
def _snap(lon, lat):
    d = (_xy[:, 0] - lat) ** 2 + ((_xy[:, 1] - lon) * math.cos(math.radians(lat))) ** 2
    i = int(d.argmin())
    return _ids[i], _xy[i, 1], _xy[i, 0]

PLACES = load_places(SPOTS_CSV)
resolver = PlaceResolver(_snap, PLACES)
resolve_place = resolver.resolve
search_places = resolver.search


# ===== 8. 算路線 =====
node_ids = np.array(list(G.nodes))
node_xy = np.array([(G.nodes[n]["y"], G.nodes[n]["x"]) for n in node_ids])
def nearest_node(lat, lon):
    d = (node_xy[:, 0] - lat) ** 2 + ((node_xy[:, 1] - lon) * math.cos(math.radians(lat))) ** 2
    return node_ids[d.argmin()]

def route_stats(route, weight="bike_cost"):
    segs = [min(G[a][b].values(), key=lambda d: d[weight]) for a, b in zip(route[:-1], route[1:])]
    L = max(sum(s["len_m"] for s in segs), 1e-6)
    known = [s for s in segs if not s["risk_filled"]]          # 真的對到風險表的路段
    Lk = sum(s["len_m"] for s in known)
    return {"距離_km": round(L / 1000, 2),
            "有車道比例_%": round(sum(s["len_m"] for s in segs if s["bike_friendly"]) / L * 100, 1),
            "平均風險(僅有資料路段)": round(sum(s["risk"] * s["len_m"] for s in known) / Lk, 3) if Lk else None,
            "風險資料涵蓋率_%": round(Lk / L * 100, 1),
            "高風險路口": len(hot_junctions(route, weight)),     # 經過幾個全市前 5% 的路口（不含起訖點）
            "預估騎乘_分": round(L / 1000 / 12 * 60)}      # 以時速 12 km 估

def hot_junctions(route, weight="bike_cost"):
    """路線經過的高風險路口（路口風險百分位 ≥ NODE_HOT），回傳 [(節點, 百分位, 名稱)]，不含起訖點。"""
    out = []
    for a, b in zip(route[:-2], route[1:-1]):
        e = min(G[a][b].values(), key=lambda d: d[weight])
        if e.get("node_risk", 0) >= NODE_HOT:
            nm = NODE_NAME.get(b)
            out.append((b, e["node_risk"], nm if isinstance(nm, str) and nm else "無名路口"))
    return out

ROUTE_WEIGHT = {"最短距離": "short_cost",
                "車道優先（車道＋低風險）": "bike_cost",
                "最低風險（不看車道）": "safe_cost"}

def base_name(label):
    """合併後的標籤（例如「最短距離＝最低風險（不看車道）」）取第一個名稱，用來找權重、顏色等設定。"""
    return label.split("＝")[0]

def route_weight(label):
    return ROUTE_WEIGHT[base_name(label)]

MERGE_SHARE = 0.9       # 兩條路線共用的路段長度 ≥ 90%（以較長的那條算）就當成同一條，合併顯示


def _shared_ratio(a, b):
    """兩條路線（路口編號串）共用路段的長度比例（以較長的那條為分母）。"""
    ea, eb = set(zip(a[:-1], a[1:])), set(zip(b[:-1], b[1:]))
    seg = lambda e: min(d.get("length", 0) for d in G[e[0]][e[1]].values())
    la, lb = sum(seg(e) for e in ea), sum(seg(e) for e in eb)
    return sum(seg(e) for e in ea & eb) / max(la, lb, 1e-6)


def merge_same(raw):
    """相同或幾乎相同（共用 ≥ MERGE_SHARE）的路線合併成一條，標籤用「＝」連起來（和機車版一樣），
    表格和地圖就不會出現兩列幾乎一樣的路線。保留先出現的那條（順序：最短距離、車道優先、最低風險）。"""
    merged = {}
    for name, rt in raw.items():
        hit = next((k for k, v in merged.items() if v == rt or _shared_ratio(v, rt) >= MERGE_SHARE), None)
        if hit is None:
            merged[name] = rt
        else:
            merged[hit + "＝" + name] = merged.pop(hit)
    return merged

MAX_DETOUR_BIKE = 1.5   # 「車道優先」「最低風險」的距離超過最短距離 1.5 倍，就把風險權重減半重算（和機車的 MAX_DETOUR 同一個做法）


def _path_len(path):
    return sum(min(d.get("len_m", d.get("length", 0)) for d in G[u][v].values()) for u, v in zip(path[:-1], path[1:]))


def _capped_path(a, b, attr, base_len):
    """用 attr 成本找路；太繞（> MAX_DETOUR_BIKE × 最短距離）時，把「風險部分」的權重依序減半（1/2、1/4、1/8、1/16）再找。
    成本 = short_cost + f ×（attr 成本 − short_cost），f=1 就是原本的成本、f=0 就是最短距離。"""
    path = ox.shortest_path(G, a, b, weight=attr)
    for f in (0.5, 0.25, 0.125, 0.0625):
        if path is None or _path_len(path) <= MAX_DETOUR_BIKE * base_len:
            break
        w = lambda u, v, d, f=f: min(x["short_cost"] + f * (x[attr] - x["short_cost"]) for x in d.values())
        path = nx.shortest_path(G, a, b, weight=w)
    return path


def plan(origin, dest):
    s_from, s_to = nearest_station(*origin), nearest_station(*dest)
    a, b = nearest_node(s_from.lat, s_from.lon), nearest_node(s_to.lat, s_to.lon)
    short = ox.shortest_path(G, a, b, weight="short_cost")
    base_len = _path_len(short) if short else 0
    raw = {name: (short if w == "short_cost" else _capped_path(a, b, w, base_len)) for name, w in ROUTE_WEIGHT.items()}
    routes = merge_same(raw)
    table = pd.DataFrame({k: route_stats(v, route_weight(k)) for k, v in routes.items()}).T
    return s_from, s_to, routes, table


# ===== 9. 地圖（folium） =====
def draw_bike_map(routes, table, s_from, s_to, origin, dest, weather=None, depart=None):
    """folium 地圖：官方車道、YouBike 站、三條路線、高風險路段、步行段。origin / dest 是 (緯度, 經度)。"""
    import folium
    m = folium.Map(location=origin, zoom_start=14, tiles="OpenStreetMap")

    fg_lane = folium.FeatureGroup("官方自行車道", show=True)
    folium.GeoJson(lanes[["lane_name", "geometry"]].to_json(),
                   style_function=lambda f: {"color": "#2e7d32", "weight": 3, "opacity": 0.5},
                   tooltip=folium.GeoJsonTooltip(["lane_name"])).add_to(fg_lane)
    fg_lane.add_to(m)

    fg_yb = folium.FeatureGroup("YouBike 站", show=True)
    view = yb[(yb.lat.between(min(origin[0], dest[0]) - .02, max(origin[0], dest[0]) + .02)) &
              (yb.lon.between(min(origin[1], dest[1]) - .02, max(origin[1], dest[1]) + .02))]
    for r in view.itertuples():
        folium.CircleMarker((r.lat, r.lon), radius=3, color="#f9a825", fill=True, tooltip=r.yb_name).add_to(fg_yb)
    fg_yb.add_to(m)

    colors = {"最短距離": "#c62828", "車道優先（車道＋低風險）": "#1565c0", "最低風險（不看車道）": "#6a1b9a"}
    widths = {"最短距離": 3, "車道優先（車道＋低風險）": 6, "最低風險（不看車道）": 4}
    for name, rt in routes.items():
        pts = [(G.nodes[n]["y"], G.nodes[n]["x"]) for n in rt]
        folium.PolyLine(pts, color=colors[base_name(name)], weight=widths[base_name(name)],
                        tooltip=f"{name}：{table.loc[name].to_dict()}").add_to(m)

    # 每條路線經過的「高風險路段」（機車風險表的全市前 5%）用同色圓圈標在路段中點；沒有圈＝這條路線沒經過
    LEVELS = [edges.loc[~edges["risk_filled"], "risk"].quantile(q) for q in (0.95, 0.98, 0.995)]   # 高／很高／極高
    HOT_THR = LEVELS[0]
    LEVEL_NAME = ["高風險", "很高風險", "極高風險"]
    LEVEL_COLOR = ["#f59f00", "#c92a2a", "#111111"]   # 琥珀 → 紅 → 黑，越黑越危險
    radius = {"最短距離": 13, "車道優先（車道＋低風險）": 9, "最低風險（不看車道）": 5}
    for name, rt in routes.items():
        hot = []
        for a_, b_ in zip(rt[:-1], rt[1:]):
            d_ = min(G[a_][b_].values(), key=lambda x: x["bike_cost"])
            if not d_["risk_filled"] and d_["risk"] >= HOT_THR:
                hot.append((d_["risk"] * d_["len_m"], d_["risk"], (G.nodes[a_]["y"] + G.nodes[b_]["y"]) / 2, (G.nodes[a_]["x"] + G.nodes[b_]["x"]) / 2))
        hot.sort(reverse=True)
        for _, rk, la, lo in hot[:6]:
            lv = sum(rk >= t for t in LEVELS) - 1
            folium.CircleMarker((la, lo), radius=radius[base_name(name)], color=LEVEL_COLOR[lv], weight=4, fill=True, fill_color=LEVEL_COLOR[lv], fill_opacity=0.15,
                                tooltip=f"【{LEVEL_NAME[lv]}路段】{name}路線經過").add_to(m)

    # 高風險路口（路口風險全市前 5%）：用路線的顏色畫實心小圓點，提示文字寫路口名稱
    for name, rt in routes.items():
        for nd, pct, nm in hot_junctions(rt, route_weight(name))[:8]:
            folium.CircleMarker((G.nodes[nd]["y"], G.nodes[nd]["x"]), radius=6, color="#111", weight=2, fill=True,
                                fill_color=colors[base_name(name)], fill_opacity=0.9,
                                tooltip=f"【高風險路口】{nm}（全市前 {max(1, round((1 - pct) * 100))}%）｜{name}路線經過").add_to(m)

    html = ("<div style='position:fixed;bottom:30px;left:30px;z-index:9999;background:white;padding:6px 10px;border-radius:6px;font-size:13px'>"
            "<b>實心小圓點</b>＝高風險路口（全市前 5%）<br>"
            "<b>高風險路段</b>（圓圈顏色，越黑越危險；圈越大＝越短的路線）<br>"
            "<span style='color:#f59f00'>●</span> 高（前 5%）　<span style='color:#c92a2a'>●</span> 很高（前 2%）　<span style='color:#111'>●</span> 極高（前 0.5%）</div>")
    m.get_root().html.add_child(folium.Element(html))

    walk = dict(color="gray", weight=2, dash_array="6")
    folium.PolyLine([origin, (s_from.lat, s_from.lon)], **walk).add_to(m)
    folium.PolyLine([(s_to.lat, s_to.lon), dest], **walk).add_to(m)
    folium.Marker(origin, tooltip="起點", icon=folium.Icon(color="green")).add_to(m)
    folium.Marker(dest, tooltip="終點", icon=folium.Icon(color="red")).add_to(m)
    folium.Marker((s_from.lat, s_from.lon), tooltip=f"借車：{s_from.yb_name}", icon=folium.Icon(color="orange", icon="bicycle", prefix="fa")).add_to(m)
    folium.Marker((s_to.lat, s_to.lon), tooltip=f"還車：{s_to.yb_name}", icon=folium.Icon(color="orange", icon="bicycle", prefix="fa")).add_to(m)
    if weather and weather.get("ok") and depart is not None:
        html = f"<div style='position:fixed;top:10px;left:50px;z-index:9999;background:white;padding:6px 10px;border-radius:6px;font-size:13px'>{depart:%m/%d %H:%M} 出發｜{format_weather(weather)}</div>"
        m.get_root().html.add_child(folium.Element(html))
    folium.LayerControl().add_to(m)
    return m


# ===== 9.5 轉彎指引＋Google 地圖連結 =====
from urllib.parse import quote

# ---------- A. 轉彎指引（到路口要左轉還是右轉；有自行車道的路段會標示） ----------
def _L(e):
    return float(e.get("len_m") or e.get("length") or 0)

def _enames(e):
    n = e.get("name")
    if isinstance(n, float) or n is None:
        n = []
    elif isinstance(n, str):
        n = [n]
    n = [str(x) for x in n if str(x) != "nan"]
    if not n and e.get("highway") in ("cycleway", "path", "footway", "pedestrian") or (not n and e.get("highway") == ["cycleway", "path"]):
        n = ["自行車道／步道（無名）"]
    return n

def _best(u, v, weight):
    return min(G[u][v].values(), key=lambda d: d.get(weight, d.get("length", 0)))

def _edge_pts(u, v, e):
    g = e.get("geometry")
    if g is not None and hasattr(g, "coords"):
        pts = [(y, x) for x, y in g.coords]
        du = (pts[0][0] - G.nodes[u]["y"]) ** 2 + (pts[0][1] - G.nodes[u]["x"]) ** 2
        dv = (pts[-1][0] - G.nodes[u]["y"]) ** 2 + (pts[-1][1] - G.nodes[u]["x"]) ** 2
        return pts if du <= dv else pts[::-1]
    return [(G.nodes[u]["y"], G.nodes[u]["x"]), (G.nodes[v]["y"], G.nodes[v]["x"])]

def _bearing(p, q):
    la1, lo1, la2, lo2 = map(math.radians, (p[0], p[1], q[0], q[1]))
    y = math.sin(lo2 - lo1) * math.cos(la2)
    x = math.cos(la1) * math.sin(la2) - math.sin(la1) * math.cos(la2) * math.cos(lo2 - lo1)
    return (math.degrees(math.atan2(y, x)) + 360) % 360

def _turn_kind(diff):
    a = abs(diff)
    if a < 25:   return "直行"
    side = "右" if diff > 0 else "左"
    if a < 60:   return f"稍微向{side}"
    if a < 120:  return f"{side}轉"
    if a < 170:  return f"向{side}急轉"
    return "迴轉"

STRUCT_WORDS = ("隧道", "橋", "地下道", "涵洞", "高架", "匝道")

def _base(name):
    if not name:
        return None
    n = str(name).split("/")[0].strip()
    if any(w in n for w in STRUCT_WORDS):
        return None
    return re.sub(r"[一二三四五六七八九十]+段$", "", n) or None

def _hav(p, q):
    la = math.radians((p[0] + q[0]) / 2)
    return math.hypot((q[0] - p[0]) * 111320.0, (q[1] - p[1]) * 111320.0 * math.cos(la))

def _cross_street(node, avoid):
    found = []
    for nb_ in set(G.successors(node)) | set(G.predecessors(node)):
        for a, b in ((node, nb_), (nb_, node)):
            if G.has_edge(a, b):
                for e in G[a][b].values():
                    for n in _enames(e):
                        bn = _base(n)
                        if bn and bn not in avoid and bn not in found and "無名" not in bn:
                            found.append(bn)
    return found[0] if found else ""

def _hot_threshold():
    """路段風險全市前 5% 的門檻（和地圖上的圈圈同一個標準）。"""
    rs = [d["risk"] for _, _, d in G.edges(data=True) if "risk" in d and not d.get("risk_filled", True)]
    return float(np.quantile(rs, 0.95)) if rs else float("inf")

def turn_guidance(path, weight="bike_cost", look_m=40.0, min_run_m=30.0):
    """把一條騎乘路線整理成「沿著哪條路走多遠 → 在哪個路口怎麼轉」。
    有自行車道的比例會標出來；含高風險路段、會經過高風險路口（都是全市前 5%）的段落會加註提醒。"""
    thr = _hot_threshold()
    E = []
    for u, v in zip(path[:-1], path[1:]):
        e = _best(u, v, weight)
        names = _enames(e)
        E.append(dict(u=u, v=v, e=e, pts=_edge_pts(u, v, e), base=_base(names[0]) if names else None,
                      name=names[0] if names else ""))
    P, cum, start_i = [], [], []
    for d in E:
        start_i.append(len(P) if not P else len(P) - 1)
        for p in d["pts"]:
            if P and p == P[-1]:
                continue
            cum.append((cum[-1] + _hav(P[-1], p)) if P else 0.0)
            P.append(p)
    def pt_near(i, off):
        """沿整條路線，從第 i 個點往前（off>0）或往後（off<0）量 |off| 公尺的位置（在兩個點之間會內插，
        不會因為相鄰點離很遠就取到自己、算成「迴轉」）。"""
        target = min(max(cum[i] + off, 0.0), cum[-1])
        j = max(k for k in range(len(cum)) if cum[k] <= target)
        if j >= len(cum) - 1 or cum[j + 1] == cum[j]:
            return P[j]
        t = (target - cum[j]) / (cum[j + 1] - cum[j])
        return (P[j][0] + (P[j + 1][0] - P[j][0]) * t, P[j][1] + (P[j + 1][1] - P[j][1]) * t)
    def mk(kind, name, cross, base):
        return dict(指示=kind, 道路=name or "（無名稱道路）", 公尺=0.0, 路口=cross, _base=base, _lane=0.0, 高風險=False, 高風險路口=[])
    cur = next((d["base"] for d in E if d["base"]), "")
    steps = [mk("出發", E[0]["name"], "", cur)]
    def run_len(i):
        n, b = 0.0, E[i]["base"]
        for d in E[i:]:
            if d["base"] not in (b, None):
                break
            n += _L(d["e"])
        return n
    for i, d in enumerate(E):
        b = d["base"]
        if i > 0 and b and b != cur and run_len(i) >= min_run_m:
            si = start_i[i]
            diff = (_bearing(P[si], pt_near(si, look_m)) - _bearing(pt_near(si, -look_m), P[si]) + 540) % 360 - 180
            kind = _turn_kind(diff)
            steps.append(mk(kind if kind != "直行" else "繼續直行", d["name"], _cross_street(d["u"], {cur, b}), b))
            cur = b
        L = _L(d["e"])
        steps[-1]["公尺"] += L
        if d["e"].get("bike_friendly"):
            steps[-1]["_lane"] += L
        if not d["e"].get("risk_filled", True) and d["e"].get("risk", 0) >= thr:
            steps[-1]["高風險"] = True
        if i < len(E) - 1 and d["e"].get("node_risk", 0) >= NODE_HOT:          # 進入的路口是全市前 5%（終點不算）
            nm = _cross_street(d["v"], {d["base"], E[i + 1]["base"]}) or NODE_NAME.get(d["v"]) or "無名路口"
            if nm not in steps[-1]["高風險路口"]:
                steps[-1]["高風險路口"].append(nm if isinstance(nm, str) else "無名路口")
    for s in steps:
        s["有車道"] = s["公尺"] > 0 and s["_lane"] / s["公尺"] >= 0.5
    return steps

def format_steps(steps, s_from=None, s_to=None, origin=None, dest=None):
    lines = []
    if s_from is not None and origin is not None:
        lines.append(f"步行約 {_hav(origin, (s_from.lat, s_from.lon)):.0f} 公尺到 YouBike「{s_from.yb_name}」借車")
    for s in steps:
        dist = f"{s['公尺'] / 1000:.1f} 公里" if s["公尺"] >= 1000 else f"{s['公尺']:.0f} 公尺"
        if s["指示"] == "出發":
            txt = f"從 {s['道路']} 出發，直行 {dist}"
        else:
            at = f"在「{s['路口']}」路口" if s["路口"] else "在前方路口"
            txt = f"{at}{s['指示']}，進入 {s['道路']}，騎 {dist}"
        if s["有車道"]:
            txt += "　🚲 有自行車道"
        if s["高風險"]:
            txt += "　⚠️ 含高風險路段（全市前 5%），請減速、注意來車"
        if s.get("高風險路口"):
            txt += "　⚠️ 途中高風險路口：" + "、".join(s["高風險路口"]) + "（全市前 5%），請減速、注意轉彎車"
        lines.append(txt)
    if s_to is not None and dest is not None:
        lines.append(f"在「{s_to.yb_name}」還車，步行約 {_hav((s_to.lat, s_to.lon), dest):.0f} 公尺到終點")
    else:
        lines.append("抵達目的地")
    return "\n".join(f"{i}. {t}" for i, t in enumerate(lines, 1))

# ---------- B. 一條連結導到 Google 地圖（近似，不是我們算出來的路線的精確複製） ----------
# 重要限制（機車版實測驗證過）：Google 地圖的連結只能帶「起點、終點、中途點」，不能帶一條畫好的路線；
# 而且 Google 會把每個中途點當成「要停靠的地點」（常被換成附近的地址或店家），並在點與點之間自己選路。
# 所以中途點越多、越在小巷，實際路線繞得越多。因此這裡：借車站、還車站固定當中途點（各佔 1 個），
# 另外最多只加 MAX_SHAPE 個整形點（手機版名額只剩 1 個），而且只選在「有名字的大路口」、彼此和起訖點隔一段距離，不選小巷；
# 短於 SHORT_TRIP_M 的騎乘段不加整形點。「粗估重合」只是假設 Google 走最短路估的，僅供參考。
BIKE_ARTERIAL = {"primary", "primary_link", "secondary", "secondary_link", "tertiary", "tertiary_link", "trunk", "trunk_link"}
BIKE_MINOR = {"residential", "unclassified", "living_street", "road"}
MAX_SHAPE = 7                # 電腦版：Google 上限 9 個中途點，扣掉借車站、還車站剩 7 個；手機版只剩 1 個
MIN_WP_GAP_M = 800
SHORT_TRIP_M = 3000

def _hw(e):
    h = e.get("highway")
    return h[0] if isinstance(h, list) else h

def _is_alley(e):
    return any(("巷" in n or "弄" in n) for n in _enames(e))

def _junctions(path, cum, tier):
    """路線上適合當中途點的路口（至少 3 條路相連、前後兩段都有路名且不是巷弄）。tier 1＝兩段都是大馬路；tier 2＝放寬到一般有名字的路。"""
    ok = BIKE_ARTERIAL if tier == 1 else BIKE_ARTERIAL | BIKE_MINOR
    out = []
    for i in range(1, len(path) - 1):
        v = path[i]
        e1, e2 = _best(path[i - 1], v, "len_m"), _best(v, path[i + 1], "len_m")
        if _hw(e1) not in ok or _hw(e2) not in ok or _is_alley(e1) or _is_alley(e2):
            continue
        if not [n for n in _enames(e1) if "無名" not in n] or not [n for n in _enames(e2) if "無名" not in n]:
            continue
        if len(set(G.successors(v)) | set(G.predecessors(v))) < 3:
            continue
        out.append(v)
    return out

WP_METHOD = "turn"       # "turn"＝只在「轉彎點」放中途點（預設）；"overlap"＝用粗估重合率挑（舊做法）
MIN_TURN_DEG = 45        # 轉彎角度至少幾度才算轉彎點
MIN_TURN_GAP_M = 500     # 轉彎點與起訖點、彼此至少隔幾公尺（太近的點會讓 Google 繞進去）
MIN_TURN_DEG2 = 30       # 第二輪（一般道路）轉彎角度門檻（「稍微向左／右」也算）
MIN_TURN_GAP2_M = 300    # 第二輪轉彎點彼此至少隔幾公尺
MIN_TURN_END2_M = 150    # 第二輪轉彎點離借車站／還車站至少幾公尺（接近終點的最後一個轉彎也要標得到）
MIN_DEV_M = 150          # 轉彎點離「前後兩個已選點的連線」至少幾公尺才值得放（路線本來就接近直線的地方不放）

def _turn_deg(path, i):
    """路線在第 i 個節點轉了幾度（正＝右轉，負＝左轉）；用該節點前後各約 20 公尺內的幾何計算。"""
    u, v, w = path[i - 1], path[i], path[i + 1]
    p1, p2 = _edge_pts(u, v, _best(u, v, "len_m")), _edge_pts(v, w, _best(v, w, "len_m"))
    here = (G.nodes[v]["y"], G.nodes[v]["x"])
    before = next((p for p in reversed(p1[:-1]) if _hav(p, here) >= 20), p1[0])
    after = next((p for p in p2[1:] if _hav(p, here) >= 20), p2[-1])
    return (_bearing(here, after) - _bearing(before, here) + 540) % 360 - 180

def _dev_m(p, a, b):
    """點 p 到線段 a–b 的垂直距離（公尺）；點都是 (緯度, 經度)。"""
    k = math.cos(math.radians((a[0] + b[0]) / 2))
    px, py, ax, ay, bx, by = (p[1] * k, p[0], a[1] * k, a[0], b[1] * k, b[0])
    dx, dy = bx - ax, by - ay
    t = 0 if dx == dy == 0 else max(0, min(1, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy)) * 111320.0

def _turn_points(path, tier):
    """轉彎點：從一條有名字的路轉到另一條、轉角夠大、至少 3 條路相連。tier 1＝兩段都是大馬路；tier 2＝放寬到一般有名字、不是巷弄的路。"""
    ok = BIKE_ARTERIAL if tier == 1 else BIKE_ARTERIAL | BIKE_MINOR
    out = []
    for i in range(1, len(path) - 1):
        v = path[i]
        e1, e2 = _best(path[i - 1], v, "len_m"), _best(v, path[i + 1], "len_m")
        if _hw(e1) not in ok or _hw(e2) not in ok or _is_alley(e1) or _is_alley(e2):
            continue
        n1 = [n for n in _enames(e1) if "無名" not in n]
        n2 = [n for n in _enames(e2) if "無名" not in n]
        if not n1 or not n2 or _base(n1[0]) in (None, _base(n2[0])):
            continue                                                   # 沒換路（同一條路、橋、隧道）就不是轉彎點
        if len(set(G.successors(v)) | set(G.predecessors(v))) < 3 or abs(_turn_deg(path, i)) < (MIN_TURN_DEG if tier == 1 else MIN_TURN_DEG2):
            continue
        out.append(v)
    return out

def pick_waypoints(path, k=3, target=0.98, method=None):
    """path：騎乘段（借車站 → 還車站）的路口序列。挑最多 k 個整形點，回傳（中途點節點, 粗估重合率）。
    method="turn"：第一輪挑大馬路的轉彎點（每次挑離前後已選點連線最遠的，離連線不到 MIN_DEV_M 公尺就不放）；第二輪名額有剩再補一般道路的轉彎點（間距 MIN_TURN_GAP2_M、離借還車站至少 MIN_TURN_END2_M）；
    method="overlap"：每次補在「假設的 Google 路線最沒重現的那段」的中間路口。候選點都要離起訖點和彼此至少 MIN_WP_GAP_M。"""
    method = method or WP_METHOD
    if k <= 0 or len(path) < 3:
        return [], 1.0
    ours = list(zip(path[:-1], path[1:]))
    len_of = {(u, v): _L(_best(u, v, "len_m")) for u, v in ours}
    total = sum(len_of.values()) or 1.0
    if total < SHORT_TRIP_M:
        return [], 1.0
    cum = [0.0]
    for e in ours:
        cum.append(cum[-1] + len_of[e])
    idx = {n: i for i, n in enumerate(path)}
    anchors = [path[0], path[-1]]
    def proxy_edges(anch):
        es = set()
        for a, b in zip(anch[:-1], anch[1:]):
            p = ox.shortest_path(G, a, b, weight="len_m")
            es.update(zip(p[:-1], p[1:]))
        return es
    def far_enough(n, gap=None, end_gap=None):
        gap = gap or MIN_WP_GAP_M
        end_gap = gap if end_gap is None else end_gap
        d = cum[idx[n]]
        return d >= end_gap and total - d >= end_gap and all(abs(d - cum[idx[a]]) >= gap for a in anchors[1:-1])
    def overlap_of(anch):
        es = proxy_edges(anch)
        return sum(L for e, L in len_of.items() if e in es) / total
    if method == "turn":
        ll = lambda n: (G.nodes[n]["y"], G.nodes[n]["x"])
        # 第一輪：大馬路的轉彎點，每次挑「離前後兩個已選點連線最遠」的（Douglas–Peucker）；
        # 第二輪：名額還有剩，再補一般道路（不含巷弄）的轉彎點，間距放寬、離終點可以比較近
        for cand, gap, end_gap, dev_min in ((_turn_points(path, 1), MIN_TURN_GAP_M, MIN_TURN_GAP_M, MIN_DEV_M),
                                            (_turn_points(path, 2), MIN_TURN_GAP2_M, MIN_TURN_END2_M, 0.0)):
            while len(anchors) - 2 < k:
                best, best_dev = None, dev_min
                for a_, b_ in zip(anchors[:-1], anchors[1:]):
                    lo, hi = cum[idx[a_]], cum[idx[b_]]
                    for n in cand:
                        if lo < cum[idx[n]] < hi and n not in anchors and far_enough(n, gap, end_gap):
                            d = _dev_m(ll(n), ll(a_), ll(b_))
                            if d > best_dev or (best is None and dev_min == 0.0):
                                best, best_dev = n, d
                if best is None:
                    break
                anchors.append(best)
                anchors.sort(key=lambda n: idx[n])
        return anchors[1:-1], overlap_of(anchors)
    cand1, cand2 = _junctions(path, cum, 1), _junctions(path, cum, 2)
    overlap = 0.0
    for _ in range(k + 1):
        es = proxy_edges(anchors)
        overlap = sum(L for e, L in len_of.items() if e in es) / total
        if overlap >= target or len(anchors) - 2 >= k:
            break
        runs, run = [], []
        for e in ours:
            if e in es:
                if run: runs.append(run); run = []
            else:
                run.append(e)
        if run: runs.append(run)
        pick = None
        for rn in sorted(runs, key=lambda r: -sum(len_of[x] for x in r)):
            lo, hi = cum[idx[rn[0][0]]], cum[idx[rn[-1][1]]]
            mid = (lo + hi) / 2
            for cands in (cand1, cand2):
                opts = [n for n in cands if lo <= cum[idx[n]] <= hi and n not in anchors and far_enough(n)]
                if opts:
                    pick = min(opts, key=lambda n: abs(cum[idx[n]] - mid)); break
            if pick is not None:
                break
        if pick is None:
            break
        anchors.append(pick)
        anchors.sort(key=lambda n: idx[n])
    return anchors[1:-1], overlap

def google_maps_url(route, s_from, s_to, origin, dest, max_waypoints=3):
    """起點 →（借車站）→ 整形點 →（還車站）→ 終點，合成一條連結，travelmode=bicycling。
    max_waypoints 是 Google 的中途點上限（手機 3、其他 9），借車站和還車站各佔 1 個，剩下的名額最多用 MAX_SHAPE 個整形點。
    回傳（連結, 粗估重合率, 整形點數）。"""
    k = min(max(max_waypoints - 2, 0), MAX_SHAPE)
    wps, overlap = pick_waypoints(route, k)
    ll = lambda lat, lon: f"{lat:.6f},{lon:.6f}"
    pts = [ll(s_from.lat, s_from.lon)] + [ll(G.nodes[n]["y"], G.nodes[n]["x"]) for n in wps] + [ll(s_to.lat, s_to.lon)]
    url = ("https://www.google.com/maps/dir/?api=1&origin=" + ll(*origin) + "&destination=" + ll(*dest)
           + "&travelmode=bicycling&waypoints=" + quote("|".join(pts), safe=","))
    return url, overlap, len(wps)



# ===== 9.6 Google Routes API 的自行車時間 =====
# ---- 用 Google Routes API 取得「我們這條騎乘路線」的自行車時間 ----
# 做法和機車版一樣：借車站 → 還車站，加上 9.5 節挑的轉彎點，先當「經過點」（只經過），查不到改「停靠點」，再減少點數。
# 自行車模式不看即時路況（Google 規定 BICYCLE 不能設定路況選項），所以時間是「平常騎多久」。
# 只換掉騎乘時間；腳踏車版的風險是沿路的平均風險，和騎多久無關，所以風險不變。
# 步行段（起點→借車站、還車站→終點）用直線距離 × 1.3、時速 4.5 公里估。
# 需要：Google Cloud 啟用「Routes API」，金鑰同第 1 節（GOOGLE_API_KEY）。Google 的自行車路線是 beta，畫面上要提醒使用者。
ROUTES_API_URL = "https://routes.googleapis.com/directions/v2:computeRoutes"
GOOGLE_VIA_MAX = 7                 # 最多幾個經過點
GOOGLE_VIA_OFFSET_M = 30           # 經過點放在轉彎後新那條路上離路口幾公尺
GOOGLE_FREE_TOL = 0.05             # 「最短距離」路線改用 Google 自己選的路時，距離要相差 5% 以內才採用
GOOGLE_DIST_WARN = 0.15            # Google 的距離和我們差超過 15% 會提醒
WALK_KMH, WALK_DETOUR = 4.5, 1.3   # 步行時速、直線距離換算實際步行距離的倍數
ROUTES_CALLS = {"n": 0}
_ROUTE_CACHE = {}

def _via_location(path, n):
    i = path.index(n)
    if i + 1 >= len(path):
        return {"latLng": {"latitude": G.nodes[n]["y"], "longitude": G.nodes[n]["x"]}}
    m = path[i + 1]
    pts = _edge_pts(n, m, _best(n, m, "len_m"))
    total = sum(_hav(a, b) for a, b in zip(pts[:-1], pts[1:]))
    want, acc = min(GOOGLE_VIA_OFFSET_M, total / 2), 0.0
    p, q = pts[0], pts[-1]
    for a, b in zip(pts[:-1], pts[1:]):
        d = _hav(a, b)
        if acc + d >= want and d > 0:
            t = (want - acc) / d
            p, q = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t), b
            break
        acc += d
    heading = int(round(_bearing(p, q) if p != q else _bearing(pts[0], pts[-1]))) % 360
    return {"latLng": {"latitude": p[0], "longitude": p[1]}, "heading": heading}

def _google_bike_once(path, n_via, via=True):
    wps = pick_waypoints(path, n_via)[0] if n_via > 0 else []
    key = (tuple(path), n_via, via)
    if key in _ROUTE_CACHE:
        return _ROUTE_CACHE[key]
    pt = lambda n: {"location": {"latLng": {"latitude": G.nodes[n]["y"], "longitude": G.nodes[n]["x"]}}}
    body = {"origin": pt(path[0]), "destination": pt(path[-1]),
            "intermediates": [{"location": _via_location(path, n), "via": via} for n in wps],
            "travelMode": "BICYCLE", "languageCode": "zh-TW", "units": "METRIC"}
    headers = {"Content-Type": "application/json", "X-Goog-Api-Key": GOOGLE_API_KEY,
               "X-Goog-FieldMask": "routes.duration,routes.distanceMeters"}
    try:
        ROUTES_CALLS["n"] += 1
        r = requests.post(ROUTES_API_URL, json=body, headers=headers, timeout=15)
        js = r.json()
    except Exception as e:
        return None, None, f"連線失敗：{type(e).__name__}: {e}"
    if r.status_code != 200:
        err = js.get("error", {}) if isinstance(js, dict) else {}
        return None, None, f"Google 回傳 {r.status_code}：{err.get('status', '')} {err.get('message', '')}".strip()
    if not js.get("routes"):
        return None, None, "Google 找不到這條路線"
    rt = js["routes"][0]
    out = (float(str(rt["duration"]).rstrip("s")) / 60, rt.get("distanceMeters", 0) / 1000, "ok")
    _ROUTE_CACHE[key] = out
    return out

def google_bike_time(path, allow_free=False):
    """騎乘段（借車站 → 還車站）的 Google 自行車時間。回傳（分鐘, 公里, 說明）；查不到分鐘是 None。
    allow_free 只給「最短距離」路線：最後可以退回「不帶點、讓 Google 自己選路」（Google 自己選的通常就是最短的那條）。"""
    if not GOOGLE_API_KEY:
        return None, None, "沒有設定 GOOGLE_API_KEY"
    msgs, tried = [], set()
    for n_via in (GOOGLE_VIA_MAX, 4, 2):
        wps = tuple(pick_waypoints(path, n_via)[0])
        if wps in tried:
            continue
        tried.add(wps)
        for via in ((True, False) if wps else (True,)):
            out = _google_bike_once(path, n_via, via)
            kind = "經過點" if via else "停靠點"
            if out[0] is not None:
                return out[0], out[1], "ok" if (via and n_via == GOOGLE_VIA_MAX) else f"ok（用 {len(wps)} 個{kind}才查到）"
            msgs.append(f"{len(wps)} 個{kind}：{out[2]}")
            if "PERMISSION" in out[2] or "API key" in out[2] or "連線失敗" in out[2] or "403" in out[2]:
                return None, None, "；".join(msgs)
    if allow_free:
        out = _google_bike_once(path, 0, True)
        if out[0] is not None:
            mine = sum(_L(_best(u, v, "len_m")) for u, v in zip(path[:-1], path[1:])) / 1000
            if mine > 0 and abs(out[1] - mine) / mine <= GOOGLE_FREE_TOL:
                return out[0], out[1], "ok（改用 Google 自己選的路；距離和我們相近）"
            msgs.append(f"Google 自己選的路 {out[1]:.1f} 公里，和我們的 {mine:.1f} 公里差太多，不採用")
    return None, None, "；".join(msgs)

def walk_min(a, b):
    """兩點（緯度, 經度）之間的步行分鐘（直線距離 × WALK_DETOUR、時速 WALK_KMH）。"""
    return _hav(a, b) * WALK_DETOUR / 1000 / WALK_KMH * 60

def apply_google_times_bike(table, routes, s_from, s_to, origin, dest):
    """把每條路線的騎乘時間換成 Google 的，加上步行時間算全程。回傳（新表, 提醒清單）。
    有的查到、有的查不到時，查不到的用「查到的那幾條 Google ÷ 我們」的平均比例換算，三條路線才能放在一起比。"""
    got, notes = {}, []
    for name, rt in routes.items():
        got[name] = google_bike_time(rt, allow_free=("最短距離" in name.split("＝")))
        if got[name][0] is None:
            notes.append(f"{name}：查不到 Google 時間（{got[name][2]}）")
        elif got[name][2] != "ok":
            notes.append(f"{name}：{got[name][2]}")
    ratios = [g[0] / table.loc[k, "預估騎乘_分"] for k, g in got.items() if g[0] is not None and table.loc[k, "預估騎乘_分"] > 0]
    fill = float(np.mean(ratios)) if ratios else None
    walk = walk_min(origin, (s_from.lat, s_from.lon)) + walk_min((s_to.lat, s_to.lon), dest)
    t2 = table.copy()
    for name in routes:
        gm, gkm, _ = got[name]
        ours = float(table.loc[name, "預估騎乘_分"])
        if gm is not None:
            ride, src = gm, "Google"
            km = float(table.loc[name, "距離_km"])
            if km > 0 and abs(gkm - km) / km > GOOGLE_DIST_WARN:
                notes.append(f"{name}：Google 的距離 {gkm:.1f} 公里和我們的 {km:.1f} 公里差比較多，它騎的路可能不同，時間僅供參考")
        elif fill is not None:
            ride, src = ours * fill, f"換算（其他路線 Google÷我們 ×{fill:.2f}）"
        else:
            ride, src = ours, "我們估的（時速 12 公里）"
        t2.loc[name, "騎乘_分"] = round(ride, 1)
        t2.loc[name, "時間來源"] = src
        t2.loc[name, "Google公里"] = round(gkm, 2) if gm is not None else np.nan
        t2.loc[name, "步行_分"] = round(walk, 1)
        t2.loc[name, "全程_分"] = round(ride + walk, 1)
    if ratios:
        notes.append("騎乘時間來自 Google 地圖（自行車路線為 beta，可能缺少部分自行車道，請注意實際路況）")
    return t2, notes



# =====================================================================
# 給網頁用的主要函式
# =====================================================================
import threading
LOCK = threading.RLock()


def _station(s):
    return dict(name=s.yb_name, lat=float(s.lat), lon=float(s.lon))


def plan_bike(start, end, depart=None, rain_prob=None, use_weather=True, use_google_time=False):
    """腳踏車路線：一次做完所有步驟。start、end 的寫法和機車版一樣（名稱、地址、"緯度,經度"、(經度, 緯度)）。
    回傳 dict：
      ok, error
      start, end                 地點解析結果（places.py 的 dict）
      weather, rain_prob         天氣與實際用的降雨機率
      warnings                   要顯示的提醒（天氣、離 YouBike 站太遠）
      borrow, giveback           借車站、還車站 {name, lat, lon}
      table                      比較表（DataFrame，index 是路線標籤）
      routes                     {路線標籤: 路口編號串}
      latlon                     {路線標籤: [(緯度, 經度), ...]}（畫線用）
      guidance                   {路線標籤: 轉彎指引文字（含步行借車、還車）}
      google_url                 {路線標籤: {"mobile": 連結, "desktop": 連結}}
      context                    set_costs 的回傳（時段、假日、降雨機率、風險資料涵蓋率）
      notes                      其他提醒
      _objs                      (s_from, s_to, origin, dest)，給 draw_bike_map 用
    """
    depart = depart or datetime.now(TZ).replace(tzinfo=None)
    out = dict(ok=False, error=None, warnings=[], notes=[])
    a, b = resolve_place(start), resolve_place(end)
    out.update(start=a, end=b)
    for role, r in (("起點", a), ("終點", b)):
        if not r["ok"]:
            out["error"] = f"{role}：{r['error']}" + (f"（候選：{'、'.join(r['candidates'])}）" if r["candidates"] else "")
            return out
    origin, dest = (a["lat"], a["lon"]), (b["lat"], b["lon"])
    weather = {"ok": False}
    if rain_prob is None:
        if use_weather:
            weather = get_weather_at(origin[0], origin[1], depart)
            rain_prob = rain_prob_of(weather, manual=MANUAL_RAIN_PROB)
            if not weather.get("ok"):
                out["notes"].append(f"查不到天氣，降雨機率當作 {MANUAL_RAIN_PROB}%")
        else:
            rain_prob = MANUAL_RAIN_PROB
    out.update(weather=weather, rain_prob=rain_prob)
    out["warnings"] += bike_weather_warnings(weather)
    for role, p in (("起點", origin), ("終點", dest)):
        st_ = nearest_station(*p)
        dm = _hav_m(p[1], p[0], st_.lon, st_.lat)
        if dm > YB_WARN_M:
            out["warnings"].append(f"{role}離最近的 YouBike 站「{st_.yb_name}」約 {dm:.0f} 公尺，建議改搭其他交通接駁")
    with LOCK:
        ctx = set_costs(depart, rain_prob)
        s_from, s_to, routes, table = plan(origin, dest)
        if s_from.yb_name == s_to.yb_name:
            out["error"] = "起點和終點附近是同一個 YouBike 站，用走的就可以了。"
            return out
        if use_google_time:
            table, notes = apply_google_times_bike(table, routes, s_from, s_to, origin, dest)
            out["notes"] += notes
        guidance, urls, latlon = {}, {}, {}
        for name, rt in routes.items():
            w_ = route_weight(name)
            guidance[name] = format_steps(turn_guidance(rt, weight=w_), s_from, s_to, origin, dest)
            urls[name] = {"mobile": google_maps_url(rt, s_from, s_to, origin, dest, 3)[0],
                          "desktop": google_maps_url(rt, s_from, s_to, origin, dest, 9)[0]}
            latlon[name] = [(G.nodes[n]["y"], G.nodes[n]["x"]) for n in rt]
        # 經過的高風險路口（全市前 5%），依危險程度取前 6 個；手機版地圖畫圈用
        junctions = {name: [dict(lat=G.nodes[n]["y"], lon=G.nodes[n]["x"], name=nm, level=0, level_name="高風險路口")
                            for n, pct, nm in sorted(hot_junctions(rt, route_weight(name)), key=lambda x: -x[1])[:6]]
                     for name, rt in routes.items()}
    out.update(ok=True, context=ctx, junctions=junctions, borrow=_station(s_from), giveback=_station(s_to), table=table, routes=routes,
               latlon=latlon, guidance=guidance, google_url=urls, _objs=(s_from, s_to, origin, dest))
    out["notes"].append("風險來自機車事故資料，是相對指數，不是腳踏車事故機率；Google 地圖連結是近似路線，實際路線可能略有不同。")
    return out
