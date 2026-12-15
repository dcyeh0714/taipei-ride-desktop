"""機車路線引擎：起點到終點的三條路線（最快／平衡／最安全）＋風險指數＋風險具體化＋轉彎指引＋Google 地圖連結。
由 route_engine_new13.ipynb 整理而來（演算法、參數都沒有改；說明請看筆記本）。

★ import 這個模組時就會載入路網、風險表、歷史事故（第一次約 20～60 秒），之後同一個程式裡不會重載。
  Streamlit 建議這樣用（載入時顯示轉圈圈，且所有使用者共用同一份）：
      @st.cache_resource
      def get_moto():
          import moto_engine
          return moto_engine

★ 主要函式（給網頁用）：
  plan_route(start, end, depart=None, rain_prob=None, w=0.5, use_google_time=False) → dict
      一次做完：地點解析 → 天氣 → 三條路線 → 風險具體化 → 轉彎指引 → Google 地圖連結。見函式說明。
  resolve_place(x) / search_places(q)：地點輸入（places.py）
  draw_routes(routes, table)：folium 地圖（streamlit-folium 的 st_folium(m) 可以直接顯示）

★ 注意：prepare_context() 會把風險寫到共用的路網 G 上，所以同時兩個人查詢會互相蓋掉。
  plan_route() 已經用 LOCK 排隊；自己直接呼叫 find_routes() 時，請包在 `with LOCK:` 裡。
"""
# ===== 1. 設定 =====
import os, re, math
from datetime import datetime
import numpy as np
import pandas as pd
import networkx as nx
import osmnx as ox

import requests
from config import GOOGLE_API_KEY, data_path
from places import PlaceResolver, load_places, ANCHORS

RISK_SEG_CSV = data_path("seg_edge_risk_lookup.csv")     # 新版風險表：路段
RISK_NODE_CSV = data_path("node_edge_risk_lookup.csv")   # 新版風險表：路口
SPOTS_CSV = data_path("spots.csv")          # 景點表（給「站內地點」用；名稱欄 name 或 名稱 都可以）
PLACE = "Taipei, Taiwan"
GRAPH_CACHE = data_path("taipei_drive.graphml")

# --- 路網與時間 ---
SPEED_CAP_KMH = 50
CONGESTION_FACTOR = 0.65               # 用 Google 地圖校準（見 build_travel_matrix.ipynb 第 7 步）
# 尖峰係數：各時段的「速度倍率」（1.0 = 校準基準，即白天非尖峰；<1 代表比較塞、騎得比較慢）
# 這些數字是「假設值」，請用 Google 地圖（機車模式）在不同時段量幾組起訖點來校準，見第 2 節說明
PEAK_MULT = {            # (平日, 假日)
    "深夜": (1.25, 1.25),
    "早峰": (0.80, 1.05),
    "上午": (1.00, 0.95),
    "午間": (0.95, 0.90),
    "下午": (1.00, 0.90),
    "晚峰": (0.80, 0.90),
    "夜間": (1.10, 1.00),
}
MAIN_PEAK_EXTRA = 0.9    # 尖峰時段（倍率<1）時，主幹道額外再乘這個值（主幹道塞得比巷弄更明顯）；設 1.0 代表不區分
BAN_HIGHWAY = {"motorway", "motorway_link", "busway"}   # busway＝公車專用道，機車不能走（風險表也沒有這些路段）
BAN_NAME_KEYWORDS = ["高架", "快速道路", "快速公路", "國道", "匝道"]   # 匝道多半連到高架／快速道路，機車不能走
KEEP_NAMES = []                        # 被誤刪的路名可填這裡

# --- 風險 ---
NODE_ZONE_M = 200                      # 路口影響範圍（公尺）：通過一個路口，視為在路口風險區騎了這麼長（同學用三年資料校準）
SEG_ZONE_M = 286                       # 路段影響範圍（公尺）：校準成和舊算法一樣，最快路線的路口風險占比中位數約 78%
                                       # （40 組 3–9 公里起訖點；路段 = 風險率 × 0.286 km × 騎乘小時）
Z_CAP = 30.0                          # 相對風險強度上限，避免單一路段把成本拉到無限大
RISK_CAP_PCT = 0.99                    # 極端值截斷（第 99 百分位）
RAIN_THRESHOLD = 50                    # 降雨機率 ≥ 這個值才顯示「雨天」警示；風險本身是用降雨機率連續混合晴天與雨天
HIGH_REL = 3.0                         # 相對風險 ≥ 3 倍的路段，列入「需注意路段」
# 風險算法：
#   "raw"           原樣使用同學的風險表（大馬路天然較高）
#   "class_neutral" 只在「同道路等級」內比較（不因為是大馬路就扣分，只找出同類型道路中事故特別多的路段）
#   "blend"         兩者各一半（幾何平均）
RISK_MODE = "blend"      # 決定採用 blend；raw / class_neutral 留給第 9 節做敏感度分析
LAMBDAS = {"最快": 0.0, "平衡": 0.5, "最安全": 2.0}
MAX_DETOUR = 1.8                       # 路線時間超過最快路線 1.8 倍就縮小 λ（避免繞太遠）



# ===== 2. 載入路網、移除機車不能走的路、計算騎乘時間 =====
try:
    ox.settings.useful_tags_way = list(set(list(ox.settings.useful_tags_way) + ["motorroad"]))
except Exception:
    pass

if os.path.exists(GRAPH_CACHE):
    G = ox.load_graphml(GRAPH_CACHE)
    print("已讀取存檔：", GRAPH_CACHE)
else:
    G = ox.graph_from_place(PLACE, network_type="drive")
    ox.save_graphml(G, GRAPH_CACHE)
    print("已下載並存檔：", GRAPH_CACHE)

def as_list(v):
    return [] if v is None else (v if isinstance(v, list) else [v])

def edge_names(d):
    return [str(n) for n in as_list(d.get("name")) if n is not None]

def is_banned(d):
    names = edge_names(d)
    if any(n in KEEP_NAMES for n in names):
        return False
    if set(as_list(d.get("highway"))) & BAN_HIGHWAY:
        return True
    if str(d.get("motorroad", "")).lower() == "yes":
        return True
    return any(k in n for n in names for k in BAN_NAME_KEYWORDS)

bad = [(u, v, k) for u, v, k, d in G.edges(keys=True, data=True) if is_banned(d)]
removed = {}
for u, v, k in bad:
    for n in (edge_names(G[u][v][k]) or ["（無名稱）"]):
        removed[n] = removed.get(n, 0) + float(G[u][v][k].get("length", 0))
def ban_reason(d):
    r = []
    if set(as_list(d.get("highway"))) & BAN_HIGHWAY: r.append("highway=" + "/".join(as_list(d.get("highway"))))
    if str(d.get("motorroad", "")).lower() == "yes": r.append("motorroad=yes")
    hit = [k for n in edge_names(d) for k in BAN_NAME_KEYWORDS if k in n]
    if hit: r.append("路名含「" + hit[0] + "」")
    return "、".join(r)
removed_df = pd.DataFrame([{"路名": "/".join(edge_names(G[u][v][k])) or "（無名稱）", "長度": float(G[u][v][k].get("length", 0)),
                            "原因": ban_reason(G[u][v][k]), "ref": G[u][v][k].get("ref", ""), "highway": G[u][v][k].get("highway", ""),
                            "lon": G.nodes[u]["x"], "lat": G.nodes[u]["y"]} for u, v, k in bad])
G.remove_edges_from(bad)
print(f"已移除 {len(bad)} 段機車不能走的路（被移除的路名看 removed_df）")

try:
    G = ox.routing.add_edge_speeds(G)
except AttributeError:
    G = ox.add_edge_speeds(G)
for u, v, k, d in G.edges(keys=True, data=True):
    d["v_base"] = min(float(d.get("speed_kph", 30)), SPEED_CAP_KMH) * CONGESTION_FACTOR   # 基準速度 km/h（尚未套用尖峰係數）
    d["moto_time"] = float(d["length"]) / (max(d["v_base"], 5.0) / 3.6)                  # 秒；之後會依出發時間重算
comp = max(nx.strongly_connected_components(G), key=len)
G = G.subgraph(comp).copy()
print(f"路網：路口 {G.number_of_nodes()} 個，路段 {G.number_of_edges()} 段")


# ===== 3. 載入風險表（路段＋路口） =====
# 新版風險表（同學的交接檔）：路段表 + 路口表。只讀需要的欄位，載入比較快。
seg_raw = pd.read_csv(RISK_SEG_CSV, dtype={"edge_id": str},
                      usecols=["edge_id", "highway", "slot", "weekend", "rain", "risk_rate", "risk_level"])
nod_raw = pd.read_csv(RISK_NODE_CSV, dtype={"edge_id": str},
                      usecols=["edge_id", "name", "slot", "weekend", "rain", "risk_rate"])
risk = seg_raw                                   # 下面的檢查沿用這個名稱
SLOT_RANGE = {s: tuple(int(x) for x in re.search(r"(\d+)-(\d+)點", s).groups()) for s in risk["slot"].unique()}
print("路段表：", f"{risk['edge_id'].nunique()} 個路段 × {risk.groupby('edge_id').size().iloc[0]} 種情境",
      "｜路口表：", f"{nod_raw['edge_id'].nunique()} 個路口")
print("時段：", list(SLOT_RANGE))

# 轉成字典：(時段, 平假日, 雨) → {id: 風險值}，之後每次查詢直接取用，不用再篩選整張表
SEG_HW = seg_raw.drop_duplicates("edge_id").set_index("edge_id")["highway"].to_dict()
NODE_NAME = nod_raw.drop_duplicates("edge_id").set_index("edge_id")["name"].to_dict()
SEG_RATE, SEG_LEVEL, NODE_RATE = {}, {}, {}
for (s_, w_, r_), g in seg_raw.groupby(["slot", "weekend", "rain"]):
    SEG_RATE[(s_, int(w_), int(r_))] = g.set_index("edge_id")["risk_rate"].to_dict()
    SEG_LEVEL[(s_, int(w_), int(r_))] = g.set_index("edge_id")["risk_level"].to_dict()
for (s_, w_, r_), g in nod_raw.groupby(["slot", "weekend", "rain"]):
    NODE_RATE[(s_, int(w_), int(r_))] = g.set_index("edge_id")["risk_rate"].to_dict()

graph_ids = {(f"{u}_{v}_{k}"): float(d["length"]) for u, v, k, d in G.edges(keys=True, data=True)}
table_ids = set(risk["edge_id"].unique())
hit = [i for i in graph_ids if i in table_ids]
print(f"路網路段 {len(graph_ids)} 段，其中 {len(hit)} 段（{len(hit) / len(graph_ids):.1%}）在風險表找得到；"
      f"以長度計 {sum(graph_ids[i] for i in hit) / sum(graph_ids.values()):.1%}")
print(f"風險表 {len(table_ids)} 段，其中 {len(set(hit))} 段（{len(set(hit)) / len(table_ids):.1%}）出現在目前的路網（其餘多半是被移除的高架／快速道路）")
node_ids_tbl = set(nod_raw["edge_id"].unique())
n_hit = sum(1 for n in G.nodes if str(n) in node_ids_tbl)
print(f"路網路口 {G.number_of_nodes()} 個，其中 {n_hit} 個在路口風險表找得到（找不到的視為非路口，路口風險 = 0）")



# ===== 4. 依「出發時間、降雨機率」準備風險情境；路口等待、轉彎 =====
NODE_LEVEL_THR = (float("inf"),) * 3   # 路口危險等級門檻：全市前 5% / 2% / 0.5%（高／很高／極高），每次準備情境時更新
NODE_HIGH_THR = float("inf")      # 「高風險路口」門檻，每次準備情境時更新
NODE_HIGH_PCT = 0.95              # 地圖上標圈圈、轉彎指引加註的門檻：全市路口風險率的第幾百分位（0.95＝前 5%；想多標一點就改 0.90＝前 10%）
NODE_LEVEL_PCT = (0.95, 0.98, 0.995)   # 圈圈顏色等級（高／很高／極高）的百分位

def slot_of(hour):
    for s, (a, b) in SLOT_RANGE.items():
        if a <= hour < b:
            return s

def context_of(depart, rain_prob):
    return slot_of(depart.hour), int(depart.weekday() >= 5), int(rain_prob >= RAIN_THRESHOLD)

hw_of = lambda d: (as_list(d.get("highway")) or ["unclassified"])[0]

MAIN_CLASSES = {"primary", "primary_link", "secondary", "secondary_link", "trunk", "trunk_link"}

def apply_time_factor(slot, weekend):
    """依時段與平日／假日，重算每個路段的騎乘時間 moto_time（尖峰係數）。"""
    name = re.split(r"[（(]", str(slot))[0].strip()          # 風險表的時段寫成「晚峰（18-21點）」，只取前面的「晚峰」
    if name not in PEAK_MULT:
        print(f"⚠️ 時段「{slot}」不在 PEAK_MULT 裡，尖峰係數未套用（請檢查 PEAK_MULT 的時段名稱）")
    m = PEAK_MULT.get(name, (1.0, 1.0))[int(weekend)]
    for u, v, k, d in G.edges(keys=True, data=True):
        mult = m * (MAIN_PEAK_EXTRA if (m < 1 and hw_of(d) in MAIN_CLASSES) else 1.0)
        v_kmh = max(d["v_base"] * mult * SPEED_SCALE, 5.0)
        d["move_time"] = float(d["length"]) / (v_kmh / 3.6)                 # 純行駛時間（秒）
        d["moto_time"] = (d["move_time"] + d.get("junc_delay", 0.0)) * TIME_FACTOR   # ＋進入路口的等待（紅綠燈、減速），再乘整體倍數
    return m

CLUSTER_EDGE_M = 30     # 大路口常被 OSM 拆成好幾個節點（每個方向、每條車道各一個）；有路段相連、距離 ≤ 30 公尺的節點合併成「同一個路口」

def build_junction_clusters():
    parent = {n: n for n in G.nodes}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for u, v, d in G.edges(data=True):
        if u != v and d["length"] <= CLUSTER_EDGE_M:
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
    members = {}
    for n in G.nodes:
        members.setdefault(find(n), []).append(n)
    return {n: r for r, ms in members.items() for n in ms}, members

NODE_CLUSTER, CLUSTER_MEMBERS = build_junction_clusters()
CLUSTER_RATE, NODE_RATE_NOW = {}, {}          # 路口（合併後）的風險率、每個節點目前情境的風險率；每次準備情境時更新

def junction_name(cid):
    """合併後路口的名稱：用裡面風險率最高的那個節點的名稱。"""
    best = max(CLUSTER_MEMBERS.get(cid, [cid]), key=lambda n: NODE_RATE_NOW.get(str(n), 0.0))
    nm = NODE_NAME.get(str(best))
    return nm if isinstance(nm, str) and nm else "無名路口"

# ---- 行駛時間：路口等待＋轉彎（讓時間更接近實際；參數可用 Google 地圖的時間校正，見 5.8 節） ----
# 路網檔沒有紅綠燈資料，所以用「大路口」（兩條以上不同名稱的大路交會）代替號誌路口。
SPEED_SCALE = 1.0        # 行駛速度倍數（保留給進階調整；一般不用動）
SIGNAL_DELAY_S = 20.0    # 每經過一個大路口，平均多等幾秒（紅燈機率 × 等待時間）
MINOR_DELAY_S = 3.0      # 每經過一個一般路口，減速多花幾秒
LEFT_TURN_S = 25.0       # 在大路口左轉再多幾秒（機車在大路口常要兩段式左轉）；只用在時間估計，不影響選路
RIGHT_TURN_S = 5.0       # 在大路口右轉再多幾秒
TIME_FACTOR = 1.0        # 整體時間倍數：用 Google 地圖的時間校正（5.8 節）；所有路段同乘，不影響選路
TIMING_JSON = data_path("timing_calibration.json")   # 5.8 節的校正結果；有這個檔就自動套用
SIGNAL_CLASSES = {"primary", "primary_link", "secondary", "secondary_link", "tertiary", "tertiary_link", "trunk", "trunk_link"}

if os.path.exists(TIMING_JSON):
    import json as _json
    _t = _json.load(open(TIMING_JSON, encoding="utf-8"))
    if "TIME_FACTOR" in _t:
        TIME_FACTOR = float(_t["TIME_FACTOR"])
        print(f"已套用行駛時間校正（{TIMING_JSON}）：整體時間 ×{TIME_FACTOR:.2f}")
    else:
        print(f"⚠️ {TIMING_JSON} 是舊版的校正結果（三個參數），已不使用；請重跑 5.8 節產生新的")

def _road_base(n):
    return re.sub(r"[一二三四五六七八九十]+段$", "", str(n).strip())

def find_major_clusters():
    """大路口：路口（合併後）連到的路段裡，至少兩條「不同名稱」的大路。"""
    out = set()
    for cid, ms in CLUSTER_MEMBERS.items():
        names = set()
        for n in ms:
            for a, b in list(G.in_edges(n)) + list(G.out_edges(n)):
                if NODE_CLUSTER.get(a) == NODE_CLUSTER.get(b):
                    continue
                for d in G[a][b].values():
                    if hw_of(d) in SIGNAL_CLASSES:
                        names.update(_road_base(x) for x in as_list(d.get("name")) if x)
        if len(names) >= 2:
            out.add(cid)
    return out

MAJOR_CLUSTER = find_major_clusters()

def set_junction_delays():
    """每條路段「進入下一個路口」的等待：大路口 SIGNAL_DELAY_S、一般路口 MINOR_DELAY_S；同一個大路口裡的節點之間不重複加。"""
    deg = {n: len(set(G.successors(n)) | set(G.predecessors(n))) for n in G.nodes}
    for u, v, k, d in G.edges(keys=True, data=True):
        cu, cv = NODE_CLUSTER.get(u, u), NODE_CLUSTER.get(v, v)
        if cu == cv:
            d["junc_delay"], d["junc_kind"] = 0.0, ""
        elif cv in MAJOR_CLUSTER:
            d["junc_delay"], d["junc_kind"] = SIGNAL_DELAY_S, "major"
        elif deg[v] >= 3:
            d["junc_delay"], d["junc_kind"] = MINOR_DELAY_S, "minor"
        else:
            d["junc_delay"], d["junc_kind"] = 0.0, ""

set_junction_delays()
print(f"大路口（當作有紅綠燈）{len(MAJOR_CLUSTER):,} 個")

def _brg(a, b):
    y1, x1, y2, x2 = G.nodes[a]["y"], G.nodes[a]["x"], G.nodes[b]["y"], G.nodes[b]["x"]
    return math.degrees(math.atan2((x2 - x1) * math.cos(math.radians(y1)), y2 - y1)) % 360

def path_turns(path):
    """路線在大路口的左轉、右轉次數（用進入路口前一段、離開路口後一段的方向比較；大路口的多個節點視為一個）。"""
    left = right = 0
    i = 1
    while i < len(path) - 1:
        cid = NODE_CLUSTER.get(path[i], path[i])
        j = i
        while j + 1 < len(path) - 1 and NODE_CLUSTER.get(path[j + 1], path[j + 1]) == cid:
            j += 1
        if cid in MAJOR_CLUSTER:
            diff = (_brg(path[j], path[j + 1]) - _brg(path[i - 1], path[i]) + 540) % 360 - 180
            if diff <= -45:
                left += 1
            elif diff >= 45:
                right += 1
        i = j + 1
    return left, right

def prepare_context(slot, weekend, rain_prob, mode=None):
    """把這個情境的風險寫到每個路段：
       R_seg  路段風險 = 風險率/1000 × 影響範圍(SEG_ZONE_M) × 騎過的時間(小時)
              （原本是「× 路長 × 時間」，路長算了兩次，同一條路切段方式不同風險就不同；
               改成和路口同一種算法：周圍固定範圍 × 停留時間，和路長成正比）
       R_node 路口風險 = 路口風險率/1000 × 通過路口的時間(小時)（路口當作 NODE_ZONE_M 公尺的影響範圍）
       R      = R_seg + R_node（同學的路線風險算法；相對指標，不是事故機率）
       rel    = 每小時風險強度 ÷ 全市平均（1.0 = 同情境的全市平均），用在路線搜尋的成本
       降雨：用降雨機率 p 混合晴天與雨天的風險 =（1−p）×晴天 + p×雨天。"""
    global NODE_HIGH_THR, NODE_LEVEL_THR, CLUSTER_RATE, NODE_RATE_NOW
    mode = mode or RISK_MODE
    weekend = int(weekend)
    speed_mult = apply_time_factor(slot, weekend)
    p = min(max(float(rain_prob), 0.0), 100.0) / 100.0
    rain_flag = int(rain_prob >= RAIN_THRESHOLD)
    sd, sw = SEG_RATE[(slot, weekend, 0)], SEG_RATE[(slot, weekend, 1)]
    nd, nw = NODE_RATE[(slot, weekend, 0)], NODE_RATE[(slot, weekend, 1)]
    lvl = SEG_LEVEL[(slot, weekend, rain_flag)]
    seg_mix = {e: (1 - p) * r + p * sw.get(e, r) for e, r in sd.items()}
    nod_mix = {n: (1 - p) * r + p * nw.get(n, r) for n, r in nd.items()}
    cap = float(np.quantile(list(seg_mix.values()), RISK_CAP_PCT))
    ncap = float(np.quantile(list(nod_mix.values()), RISK_CAP_PCT))
    NODE_RATE_NOW = dict(nod_mix)          # 只用來排「路口危險等級」和路口名稱，不封頂；
                                           # （若用封頂後的值，前 1% 的路口全都等於上限，會和「前 0.5%」門檻相同，全部被判成「極高」）
                                           # 路線計算用的是下面 d["node_rate"]（仍封頂在第 99 百分位），不受影響
    # 合併後的路口只用來「同一個路口只畫一個圈、只報一次名稱」。
    # 危險等級用裡面「最高的那個節點」的風險率，門檻也用全市「節點」的百分位，兩邊用同一把尺。
    # （不要用「各節點相加」：大路口被 OSM 拆成 6～8 個節點，相加後幾乎都會超過全市前 0.5%，
    #   而全市大部分路口只有 1～2 個節點，等於拿大路口的總和跟小路口的單點比，大路口會全部變成「極高」。）
    CLUSTER_RATE = {}
    for cid, ms in CLUSTER_MEMBERS.items():
        if any(str(n) in NODE_RATE_NOW for n in ms):
            CLUSTER_RATE[cid] = max(NODE_RATE_NOW.get(str(n), 0.0) for n in ms)
    _vals = list(NODE_RATE_NOW.values())
    NODE_HIGH_THR = float(np.quantile(_vals, NODE_HIGH_PCT))     # 高風險路口門檻：全市路口節點的前 (1−NODE_HIGH_PCT)
    NODE_LEVEL_THR = tuple(float(np.quantile(_vals, q)) for q in NODE_LEVEL_PCT)
    by_hw = {}
    for e, r in seg_mix.items():
        by_hw.setdefault(SEG_HW.get(e, "unclassified"), []).append(r)
    hw_median = {h: float(np.median(v)) for h, v in by_hw.items()}
    overall = float(np.median(list(seg_mix.values())))
    imputed, edges = 0, []
    for u, v, k, d in G.edges(keys=True, data=True):
        eid = f"{u}_{v}_{k}"
        r = seg_mix.get(eid)
        if r is None:                                  # 風險表沒有：用同道路等級的中位數補
            r, d["level_high"] = hw_median.get(hw_of(d), overall), False
            imputed += 1
        else:
            d["level_high"] = (lvl.get(eid) == "高")
        d["risk_raw"] = min(r, cap)
        d["node_rate"] = min(nod_mix.get(str(v), 0.0), ncap)   # 終點路口的風險；不在路口表的節點視為 0
        edges.append(d)
    # 路段風險的三種算法（見第 9 節）：用「相對風險的比值」調整，路口風險不動
    total_len = sum(d["length"] for d in edges)
    mean_risk = sum(d["risk_raw"] * d["length"] for d in edges) / total_len
    cls_len, cls_sum = {}, {}
    for d in edges:
        h = hw_of(d)
        cls_len[h] = cls_len.get(h, 0) + d["length"]
        cls_sum[h] = cls_sum.get(h, 0) + d["risk_raw"] * d["length"]
    for d in edges:
        h = hw_of(d)
        d["rel_raw"] = d["risk_raw"] / mean_risk
        # 該等級的路網長度至少 5 公里才單獨標準化，否則沿用整體
        d["rel_cls"] = d["risk_raw"] / (cls_sum[h] / cls_len[h]) if cls_len[h] >= 5000 else d["rel_raw"]
    def renorm(key):
        m = sum(d[key] * d["length"] for d in edges) / total_len
        for d in edges:
            d[key] /= m
    renorm("rel_cls")
    for d in edges:
        d["rel_blend"] = math.sqrt(d["rel_raw"] * d["rel_cls"])
    renorm("rel_blend")
    key = {"raw": "rel_raw", "class_neutral": "rel_cls", "blend": "rel_blend"}[mode]
    for d in edges:
        km = max(d["length"], 1.0) / 1000.0
        h = d["moto_time"] / 3600.0
        adj = d[key] / d["rel_raw"] if d["rel_raw"] > 0 else 1.0
        d["h"] = h
        d["R_seg"] = d["risk_raw"] / 1000.0 * (SEG_ZONE_M / 1000.0) * h * adj
        d["R_node"] = d["node_rate"] / 1000.0 * (NODE_ZONE_M / 1000.0) * h / km     # 通過路口的時間 = 影響範圍 ÷ 速度
        d["R"] = d["R_seg"] + d["R_node"]
    ref = sum(d["R"] for d in edges) / sum(d["h"] for d in edges)             # 全市平均「每小時風險」
    for d in edges:
        d["rel"] = min(d["R"] / d["h"] / ref, Z_CAP)
    return dict(slot=slot, weekend=weekend, rain=rain_flag, rain_prob=rain_prob, mode=mode, speed_mult=speed_mult,
                cap=round(cap, 2), imputed=imputed, mean_risk=round(mean_risk, 3))



# ===== 5.0 風險具體化：風險等級＋歷史事故件數 =====
# ---- 風險具體化：把歷史機車事故對到路網，算「這條路線沿途每年幾件、比一般騎乘路線多還少」 ----
# 資料：accident_fixed.csv（原表，每位當事人一列）。用「事故ID」合併成一件一筆，只留「涉及機車」的事故。
# 只用 112、113 年：114 年的原表每件事故只留第一位當事人，機車若是第二、三位當事人就看不出來，件數會嚴重少算。
# 第一次執行會把結果存成 accident_counts.csv，之後直接讀（部署時也只要放這個小檔）。
ACC_CSV = data_path("accident_fixed.csv")
ACC_COUNTS_CSV = data_path("accident_counts.csv")
ACC_YEARS = (112, 113)
ACC_SNAP_M = 40          # 事故座標離最近的路口／路段超過幾公尺就不算（多半是快速道路、高架橋或座標有誤）
ACC_BASE_N = 150         # 比較基準：隨機抽幾組 3–9 公里的起訖點，用「最短距離路線」當作一般騎乘路線
ACC_BASE_JSON = data_path("accident_baseline.json")
ACC_SLOT_CSV = data_path("accident_slot_stats.csv")   # 各時段的事故件數與死亡比例（夜間警示用）
ACC_MIN_SLOT = 5         # 這個時段最快路線沿途事故少於幾件，就改用全天件數比較（件數太少，百分比會亂跳）
ACC_STEP_M = 15          # 把路段切成每 15 公尺一個點，用來找「最近的路段」
RISK_LEVELS = [(0.8, "低"), (1.25, "中"), (2.0, "高"), (float("inf"), "極高")]   # 依風險係數（1.0＝同情境全市平均）分級

def _ukey(u, v):
    """路段不分方向（雙向道是兩條邊，但事故算在「那段路」上）。"""
    return (u, v) if str(u) <= str(v) else (v, u)

def _xy(lon, lat):
    return np.c_[np.asarray(lon) * 111320.0 * math.cos(math.radians(25.05)), np.asarray(lat) * 111320.0]

def build_accident_counts():
    from scipy.spatial import cKDTree
    cols = ["發生年度", "事故ID", "發生時-Hours", "是否路口", "涉及機車", "座標-X", "座標-Y", "死亡人數", "受傷人數"]
    d = pd.read_csv(ACC_CSV, usecols=cols, low_memory=False)
    d = d[d["發生年度"].isin(ACC_YEARS)]
    acc = d.groupby("事故ID").agg(年=("發生年度", "first"), 路口=("是否路口", "first"), 機車=("涉及機車", "max"),
                                  lon=("座標-X", "first"), lat=("座標-Y", "first"),
                                  時=("發生時-Hours", "first"), 死亡=("死亡人數", "max")).reset_index()
    acc = acc[(acc["機車"] == 1) & acc["lon"].notna() & acc["lat"].notna()]
    n_all = len(acc)
    acc["slot"] = [slot_of(int(h)) if h == h else None for h in acc["時"]]
    # 各時段：平均每小時幾件、每千件中有幾件死亡事故（夜間警示用：件數少主要是車少，但每件事故比較嚴重）
    st = []
    for sl, (lo, hi) in SLOT_RANGE.items():
        g = acc[acc["slot"] == sl]
        st.append({"slot": sl, "件數": len(g), "每小時每天件數": len(g) / (hi - lo) / len(ACC_YEARS) / 365,
                   "每千件死亡事故": (g["死亡"] > 0).mean() * 1000 if len(g) else np.nan})
    pd.DataFrame(st).to_csv(ACC_SLOT_CSV, index=False, encoding="utf-8-sig")
    # 路口：最近的節點 → 合併後的路口（大路口被 OSM 拆成好幾個節點，事故算在整個路口）
    nodes = list(G.nodes)
    ntree = cKDTree(_xy([G.nodes[n]["x"] for n in nodes], [G.nodes[n]["y"] for n in nodes]))
    # 路段：每條（不分方向的）路段沿線每 15 公尺取一點
    pts, keys, seen = [], [], set()
    for u, v, k, e in G.edges(keys=True, data=True):
        key = _ukey(u, v)
        if key in seen or u == v:
            continue
        seen.add(key)
        g_ = e.get("geometry")
        line = [(x, y) for x, y in g_.coords] if g_ is not None and hasattr(g_, "coords") else \
               [(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])]
        for (x1, y1), (x2, y2) in zip(line[:-1], line[1:]):
            seg_m = math.hypot((x2 - x1) * 100900, (y2 - y1) * 111320)
            for t in np.linspace(0, 1, max(int(seg_m // ACC_STEP_M), 1) + 1):
                pts.append((x1 + (x2 - x1) * t, y1 + (y2 - y1) * t)); keys.append(key)
    etree = cKDTree(_xy([p[0] for p in pts], [p[1] for p in pts]))
    q = _xy(acc["lon"].values, acc["lat"].values)
    nd, ni = ntree.query(q)
    ed, ei = etree.query(q)
    rows, dropped = [], 0
    for is_j, sl, dn, inn, de, iee in zip(acc["路口"].values == "路口", acc["slot"].values, nd, ni, ed, ei):
        if is_j and dn <= ACC_SNAP_M:                                   # 路口事故 → 最近的路口
            c_ = NODE_CLUSTER.get(nodes[inn], nodes[inn]); rows.append(("node", str(c_), "", sl))
        elif de <= ACC_SNAP_M:                                          # 路段事故（或找不到路口的路口事故）→ 最近的路段
            a_, b_ = keys[iee]; rows.append(("edge", str(a_), str(b_), sl))
        else:
            dropped += 1
    out = pd.DataFrame(rows, columns=["kind", "a", "b", "slot"]).value_counts().rename("件數").reset_index()
    out["每年件數"] = out["件數"] / len(ACC_YEARS)
    out.to_csv(ACC_COUNTS_CSV, index=False, encoding="utf-8-sig")
    print(f"機車死傷事故 {n_all} 件（{ACC_YEARS[0]}–{ACC_YEARS[-1]} 年），對上路網 {n_all - dropped} 件，"
          f"離路網超過 {ACC_SNAP_M} 公尺而略過 {dropped} 件（{dropped / max(n_all, 1):.1%}）→ 存成 {ACC_COUNTS_CSV}")
    return out

def load_accident_counts():
    global ACC_EDGE, ACC_NODE, ACC_EDGE_SLOT, ACC_NODE_SLOT, CITY_ACC_PER_KM, CITY_ACC_PER_YEAR, SLOT_STATS
    tab = pd.read_csv(ACC_COUNTS_CSV, dtype={"a": str, "b": str}) if os.path.exists(ACC_COUNTS_CSV) else None
    if tab is None or "slot" not in tab or not os.path.exists(ACC_SLOT_CSV):   # 舊版的表沒有時段欄 → 重建
        tab = build_accident_counts()
    SLOT_STATS = pd.read_csv(ACC_SLOT_CSV).set_index("slot")
    tab["a"], tab["b"] = tab["a"].astype(str), tab["b"].fillna("").astype(str)
    name2node = {str(n): n for n in G.nodes}
    ACC_EDGE, ACC_NODE, ACC_EDGE_SLOT, ACC_NODE_SLOT = {}, {}, {}, {}      # 全天、以及各時段（每年平均件數）
    for kind, a, b, sl, y in zip(tab["kind"], tab["a"], tab["b"], tab["slot"], tab["每年件數"]):
        if kind == "node" and a in name2node:
            k_, tot, by = name2node[a], ACC_NODE, ACC_NODE_SLOT.setdefault(sl, {})
        elif kind == "edge" and a in name2node and b in name2node:
            k_, tot, by = _ukey(name2node[a], name2node[b]), ACC_EDGE, ACC_EDGE_SLOT.setdefault(sl, {})
        else:
            continue
        tot[k_] = tot.get(k_, 0.0) + y
        by[k_] = by.get(k_, 0.0) + y
    seen, km = set(), 0.0
    for u, v, e in G.edges(data=True):
        k_ = _ukey(u, v)
        if k_ not in seen and u != v:
            seen.add(k_); km += float(e["length"]) / 1000
    CITY_ACC_PER_YEAR = sum(ACC_EDGE.values()) + sum(ACC_NODE.values())
    CITY_ACC_PER_KM = CITY_ACC_PER_YEAR / km
    load_baseline()
    print(f"歷史機車死傷事故：每年約 {CITY_ACC_PER_YEAR:,.0f} 件對上路網；路網 {km:,.0f} 公里（不分方向，含很多巷弄）"
          f"→ 全路網平均每公里每年 {CITY_ACC_PER_KM:.1f} 件")
    print(f"一般騎乘路線（隨機 {len(BASE_PER_KM)} 組 3–9 公里的最短路線）：每公里每年 中位數 {BASE_MEDIAN:.1f} 件"
          f"（25%～75%：{np.percentile(BASE_PER_KM, 25):.1f}～{np.percentile(BASE_PER_KM, 75):.1f}）← 路線比較用這個")

def load_baseline():
    """比較基準：真的騎得到的路線一定會經過很多大路口，拿「全路網平均」（含大量沒事故的巷弄）比會讓每條路線都高好幾倍。
    所以改跟「一般騎乘路線」比：隨機抽起訖點，用最短距離路線算每公里年事故，取分布。結果存成 accident_baseline.json。"""
    global BASE_PER_KM, BASE_MEDIAN
    import json as _json, random as _random
    if os.path.exists(ACC_BASE_JSON):
        BASE_PER_KM = _json.load(open(ACC_BASE_JSON, encoding="utf-8"))["per_km"]
    else:
        rnd, nodes, BASE_PER_KM = _random.Random(42), list(G.nodes), []
        wlen = lambda u, v, dd: min(float(e["length"]) for e in dd.values())
        tries = 0
        while len(BASE_PER_KM) < ACC_BASE_N and tries < ACC_BASE_N * 6:
            tries += 1
            a, b = rnd.sample(nodes, 2)
            straight = math.hypot((G.nodes[a]["x"] - G.nodes[b]["x"]) * 100900, (G.nodes[a]["y"] - G.nodes[b]["y"]) * 111320)
            if not 2500 <= straight <= 7000:
                continue
            try:
                p = nx.shortest_path(G, a, b, weight=wlen)
            except nx.NetworkXNoPath:
                continue
            km_ = sum(min(float(e["length"]) for e in G[u][v].values()) for u, v in zip(p[:-1], p[1:])) / 1000
            if 3 <= km_ <= 9:
                s_, n_ = route_accidents(p)
                BASE_PER_KM.append((s_ + n_) / km_)
        _json.dump({"per_km": BASE_PER_KM, "years": list(ACC_YEARS)}, open(ACC_BASE_JSON, "w", encoding="utf-8"))
    BASE_MEDIAN = float(np.median(BASE_PER_KM))

def route_accidents(path, slot=None):
    """路線沿途的歷史機車死傷事故（每年平均）：路段上的 + 經過的路口（同一個路口只算一次；不含起點、終點）。
    slot 給時段名稱就只算那個時段發生的事故；None＝全天。"""
    E_ = ACC_EDGE if slot is None else ACC_EDGE_SLOT.get(slot, {})
    N_ = ACC_NODE if slot is None else ACC_NODE_SLOT.get(slot, {})
    seg = sum(E_.get(k_, 0.0) for k_ in {_ukey(a, b) for a, b in zip(path[:-1], path[1:])})
    clusters = {NODE_CLUSTER.get(n, n) for n in path[1:-1]}
    node = sum(N_.get(c_, 0.0) for c_ in clusters)
    return seg, node

def risk_level(coef):
    for thr, name in RISK_LEVELS:
        if coef < thr:
            return name
    return RISK_LEVELS[-1][1]

def base_percentile(per_km):
    """這條路線的每公里年事故，在一般騎乘路線裡排第幾（0～100，越大越危險）。"""
    return float(np.mean(np.asarray(BASE_PER_KM) <= per_km) * 100)

def night_warning(slot):
    """件數少的時段（多半是深夜、清晨）每件事故比較嚴重：死亡比例是白天最低時段的 2 倍以上就提醒。"""
    if slot not in SLOT_STATS.index:
        return ""
    r = SLOT_STATS["每千件死亡事故"]
    day_min = r[[s_ for s_ in r.index if SLOT_RANGE[s_][0] >= 6]].min()
    ratio = r[slot] / day_min if day_min > 0 else np.nan
    if ratio >= 2:
        busy = SLOT_STATS["每小時每天件數"].max() / SLOT_STATS.loc[slot, "每小時每天件數"]
        return (f"⚠️ {slot}事故件數只有最忙時段的約 {1 / busy:.0%}，主要是因為路上車少，不代表比較安全；"
                f"這個時段每件事故的死亡比例是白天的約 {ratio:.0f} 倍，請放慢車速、注意路口。")
    return ""

def explain_risk(row):
    """把一列結果翻成給使用者看的說明。"""
    per_day = row["全天年事故"] / 365
    day_txt = (f"平均每天約 {per_day:.1f} 件" if per_day >= 0.5 else f"平均每 {1 / per_day:.0f} 天約 1 件") if per_day > 0 else "幾乎沒有"
    txt = (f"【{row['風險等級']}風險】這個時段的風險係數 {row['風險係數']}（1.0＝同時段全市平均）。"
           f"這條路線沿途，{ACC_YEARS[0]}–{ACC_YEARS[-1]} 年{day_txt}機車死傷事故。")
    if row.get("跟最快比") not in (None, "", "—"):
        txt += row["跟最快比"]
    return txt

load_accident_counts()



# ===== 5. 路線引擎 =====
def nearest_node(lon, lat):
    return ox.distance.nearest_nodes(G, X=[lon], Y=[lat])[0]

def best_edge(u, v, lam):
    return min(G[u][v].values(), key=lambda e: e["moto_time"] * (1 + lam * e["rel"]))

def shortest(s, t, lam):
    weight = lambda u, v, dd: min(e["moto_time"] * (1 + lam * e["rel"]) for e in dd.values())
    return nx.shortest_path(G, s, t, weight=weight)

ALLEY = {"residential", "living_street", "unclassified", "road", "service"}
MAIN = {"primary", "primary_link", "secondary", "secondary_link", "trunk", "trunk_link"}

def metrics(path, lam):
    sec = length = rel_h = h_sum = high_len = alley_len = main_len = R = R_seg = R_node = 0.0
    seg, roads, node_hits = {}, [], {}
    for u, v in zip(path[:-1], path[1:]):
        e = best_edge(u, v, lam)
        sec += e["moto_time"]; length += e["length"]
        R += e["R"]; R_seg += e["R_seg"]; R_node += e["R_node"]
        rel_h += e["rel"] * e["h"]; h_sum += e["h"]
        high_len += e["length"] if e["level_high"] else 0
        h = hw_of(e)
        alley_len += e["length"] if h in ALLEY else 0
        main_len += e["length"] if h in MAIN else 0
        names = edge_names(e)
        if e["rel"] >= HIGH_REL and e["length"] >= 20:
            for n in (names or ["（無名稱）"]):
                seg[n] = seg.get(n, 0) + e["rel"] * e["length"]
        for n in names:
            if not roads or roads[-1] != n:
                roads.append(n)
        if v != path[-1] and e["R_node"] > 0:
            c_ = NODE_CLUSTER.get(v, v)
            node_hits[c_] = node_hits.get(c_, 0.0) + e["R_node"]          # 同一個路口的多個節點合併計算
    watch = [n for n, _ in sorted(seg.items(), key=lambda x: -x[1])[:3]]
    top_nodes = []
    for c_, rn in sorted(node_hits.items(), key=lambda x: -x[1])[:3]:
        top_nodes.append(junction_name(c_))
    n_left, n_right = path_turns(path)
    turn_s = (n_left * LEFT_TURN_S + n_right * RIGHT_TURN_S) * TIME_FACTOR
    sec += turn_s
    n_major = sum(1 for u, v in zip(path[:-1], path[1:]) if best_edge(u, v, lam).get("junc_kind") == "major")
    L = length or np.nan
    return dict(分鐘=sec / 60, 公里=length / 1000, 大路口數=n_major, 左轉=n_left, 右轉=n_right, R=R, R_seg=R_seg, R_node=R_node,
                風險係數=rel_h / h_sum if h_sum else np.nan, 路口占比=R_node / R if R else np.nan,
                高風險路段占比=high_len / L, 巷弄占比=alley_len / L, 主幹道占比=main_len / L,
                主要道路=roads, 需注意路段=watch, 需注意路口=top_nodes)

def pick_route(routes, name):
    """routes 的標籤可能是「最快＝平衡」這種合併標籤，用名稱找出對應的路線。"""
    for label, r in routes.items():
        if name in label.split("＝"):
            return r

def build_table(uniq, slot, w=0.5):
    """由路線細節做出比較表（find_routes 和 7.6 節的 Google 時間都會呼叫）。
    每條路線需要：分鐘、公里、R、風險係數…；有 Google 時間時，分鐘和 R 已經換成用 Google 時間算的。"""
    base = next(r for lab, r in uniq.items() if "最快" in lab.split("＝"))
    t_min = min(r["分鐘"] for r in uniq.values()); R_min = min(r["R"] for r in uniq.values())
    rows = []
    for label, r in uniq.items():
        idx = r["R"] / base["R"] * 100 if base["R"] > 0 else np.nan
        extra_km = r["公里"] - base["公里"]
        drop = 100 - idx
        cp = drop / extra_km if (extra_km > 0.05 and drop > 0) else None      # 風險CP值：每多走 1 公里，風險指數降多少
        score = 100 * (w * t_min / r["分鐘"] + (1 - w) * R_min / r["R"])
        rows.append({"路線": label, "騎乘分鐘": round(r["分鐘"], 1), "公里": round(r["公里"], 1),
                     "風險指數": round(idx), "風險係數": round(r["風險係數"], 2),
                     "路口風險占比": f"{r['路口占比']:.0%}", "高風險路段占比": f"{r['高風險路段占比']:.0%}",
                     "主幹道占比": f"{r['主幹道占比']:.0%}", "巷弄占比": f"{r['巷弄占比']:.0%}",
                     "多走公里": round(extra_km, 1), "風險CP值": round(cp, 1) if cp else "—",
                     "路線分數": round(score, 1),
                     "需注意路段": "、".join(r["需注意路段"]) or "無", "需注意路口": "、".join(r["需注意路口"]) or "無",
                     "主要道路": " → ".join(r["主要道路"][:6])})
        if "ACC_EDGE" in globals():                    # 風險具體化（5.0 節）：風險等級＋歷史事故件數
            a_seg, a_node = route_accidents(r["path"])                 # 全天
            s_seg, s_node = route_accidents(r["path"], slot)           # 只算這個出發時段
            per_km = (a_seg + a_node) / r["公里"] if r["公里"] > 0 else np.nan
            rows[-1].update({"風險等級": risk_level(r["風險係數"]), "全天年事故": round(a_seg + a_node, 1),
                             "時段年事故": round(s_seg + s_node, 1), "路口年事故": round(a_node, 1),
                             "每天件數": round((a_seg + a_node) / 365, 2), "每公里年事故": round(per_km, 1),
                             "比一般路線": round((per_km / BASE_MEDIAN - 1) * 100),
                             "危險度百分位": round(base_percentile(per_km))})
    table = pd.DataFrame(rows).sort_values("路線分數", ascending=False).reset_index(drop=True)
    if "全天年事故" in table:
        # 跟「同一趟的最快路線」比：用同一個時段的件數（車流差不多，比較公平）；這個時段件數太少就改用全天
        fr_ = table[table["路線"].str.split("＝").apply(lambda x: "最快" in x)].iloc[0]
        col = "時段年事故" if fr_["時段年事故"] >= ACC_MIN_SLOT else "全天年事故"
        def vs_fast(row):
            if "最快" in row["路線"].split("＝"):
                return "—"
            f0, x = fr_[col], row[col]
            more_min = row["騎乘分鐘"] - fr_["騎乘分鐘"]
            if f0 <= 0:
                return "—"
            d = (f0 - x) / f0 * 100
            when = "這個時段" if col == "時段年事故" else "全天（這個時段資料太少）"
            t_ = f"多騎約 {more_min:.0f} 分鐘" if more_min >= 0.5 else "時間差不多"
            if abs(d) < 3:
                return f"和最快路線比，{when}沿途事故差不多（{t_}）。"
            return f"和最快路線比，{when}沿途事故{'少' if d > 0 else '多'} {abs(d):.0f}%（{t_}）。"
        table["跟最快比"] = table.apply(vs_fast, axis=1)
        table["說明"] = table.apply(explain_risk, axis=1)
    return table

def find_routes(start_xy, end_xy, depart, rain_prob=0, w=0.5):
    """回傳（比較表, 路線細節, 情境資訊）。w：0＝全看安全，1＝全看速度。
    風險指數 = 這條路線的總風險（路段＋路口）÷ 最快路線的總風險 × 100（最快 = 100）。"""
    slot, weekend, _ = context_of(depart, rain_prob)
    ctx = prepare_context(slot, weekend, rain_prob)
    s, t = nearest_node(*start_xy), nearest_node(*end_xy)
    routes, base_time = {}, None
    for name, lam0 in LAMBDAS.items():
        lam = lam0
        for _ in range(5):
            path = shortest(s, t, lam)
            m = metrics(path, lam)
            if base_time is None:
                base_time = m["分鐘"]
            if m["分鐘"] <= MAX_DETOUR * base_time or lam == 0:
                break
            lam /= 2                                   # 繞太遠，縮小 λ 再試
        routes[name] = dict(path=path, lam=lam, **m)
    # 路徑完全相同的合併
    seen, merged = {}, {}
    for name, r in routes.items():
        key = tuple(r["path"])
        if key in seen:
            merged[seen[key]] = merged[seen[key]] + "＝" + name
        else:
            seen[key] = name; merged[name] = name
    uniq = {merged[n]: routes[n] for n in routes if n in merged}
    table = build_table(uniq, slot, w)
    flags = []
    if ctx["slot"] in [x for x in SLOT_RANGE if SLOT_RANGE[x][0] >= 21 or SLOT_RANGE[x][1] <= 6]:
        flags.append("夜間騎乘：能見度較低，請注意路口與慢速車輛")
    if ctx["speed_mult"] < 1:
        peak = re.split(r"[（(]", str(ctx["slot"]))[0].strip() in ("早峰", "晚峰")      # 時段寫成「晚峰（18-21點）」
        why = "尖峰時段" if peak and not ctx.get("weekend") else ("假日車多" if ctx.get("weekend") else "車多時段")
        flags.append(f"{why}：已用速度倍率 {ctx['speed_mult']} 估算騎乘時間（比平常慢）")
    if "SLOT_STATS" in globals() and night_warning(ctx["slot"]):
        flags.append(night_warning(ctx["slot"]))
    if ctx["rain"]:
        flags.append("雨天：路面濕滑、煞車距離變長，請降低車速並加大車距")
    elif rain_prob >= 30:
        flags.append("可能下雨，建議攜帶雨具")
    return table, uniq, dict(ctx, flags=flags)



# ===== 5.6 地點輸入 =====
# ---- 地點輸入（共用模組 places.py；這裡只提供機車路網的 snap） ----
def _snap(lon, lat):
    """給一個 (經度, 緯度)，回傳 (最近路口的編號, 該路口的經度, 緯度)。"""
    n = nearest_node(lon, lat)
    return n, G.nodes[n]["x"], G.nodes[n]["y"]

PLACES = load_places(SPOTS_CSV)
resolver = PlaceResolver(_snap, PLACES)
resolve_place = resolver.resolve          # resolve_place("士林夜市") → dict（見 places.py）
search_places = resolver.search
place_xy = resolver.xy


# ===== 5.8 行駛時間校正（開發用） =====
# 開發用：在 notebook 或 python 裡執行 calibrate_timing()，會更新 timing_calibration.json；網頁不會自動執行。
# ---- 用 Google 地圖的時間校正行駛時間（單一整體倍數） ----
# 照 google_times.csv 的清單，在 Google 地圖查「機車」的行駛時間填進去（同一天、同一個時段內查完）。
# 這裡用同樣的起訖點、同樣的出發時間算我們的「最快路線」時間，取「Google ÷ 我們」的中位數當整體倍數 TIME_FACTOR。
# 用中位數而不是三個參數一起擬合：資料只有十幾筆，參數一多就會互相抵換（例如路口等 60 秒、速度反而變快），
# 而且有幾組 Google 走的路和我們不同，中位數比較不會被這幾組帶偏。
# 結果存成 timing_calibration.json，之後重跑筆記本會自動套用（第 4 節）。所有路段同乘一個倍數，不影響選路與風險指數的比較。
GOOGLE_TIMES_CSV = data_path("google_times.csv")

def _our_fastest(row):
    a, b = resolve_place(row["起點座標"]), resolve_place(row["終點座標"])
    # 日期、時間的寫法都接受：2026/12/9 17:32、2026-12-09 17:32（Excel 存檔常把日期改成 / 格式）
    depart = pd.to_datetime(f"{str(row['查詢日期']).strip()} {str(row['查詢時間']).strip()}").to_pydatetime()
    tb, rt, _ = find_routes((a["lon"], a["lat"]), (b["lon"], b["lat"]), depart, 0)
    return pick_route(rt, "最快")["分鐘"]

def calibrate_timing(csv=GOOGLE_TIMES_CSV):
    global TIME_FACTOR
    import json as _json
    df = pd.read_csv(csv, dtype=str)
    df = df[df["google_分鐘"].fillna("").str.strip() != ""].copy()
    df["google_分鐘"] = df["google_分鐘"].astype(float)
    if len(df) < 6:
        print(f"⚠️ 只有 {len(df)} 筆有填 Google 時間，至少要 6 筆（建議 12 筆以上）才校正"); return None
    old = TIME_FACTOR
    TIME_FACTOR = 1.0                                          # 先算「沒校正」的時間
    raw = np.array([_our_fastest(r) for _, r in df.iterrows()])
    g = df["google_分鐘"].values
    TIME_FACTOR = float(np.median(g / raw))
    after = raw * TIME_FACTOR                                  # 所有路段同乘一個倍數，路線不會變，時間直接等比例放大
    out = df[["編號", "起點", "終點", "google_分鐘"]].copy()
    out["校正前"], out["校正後"], out["Google÷我們"] = raw.round(1), after.round(1), (g / raw).round(2)
    print(out.to_string(index=False))
    print(f"\n平均誤差（分鐘）：校正前 {np.mean(np.abs(raw - g)):.1f} → 校正後 {np.mean(np.abs(after - g)):.1f}；"
          f"平均偏差：校正前 {np.mean(raw - g):+.1f} → 校正後 {np.mean(after - g):+.1f}（負的＝我們比 Google 快）")
    big = out[(out["Google÷我們"] - TIME_FACTOR).abs() > 0.35 * TIME_FACTOR]
    if len(big):
        print("差很多的幾組（多半是 Google 走的路和我們不同，可以點連結對照）：" + "、".join(f"{r.編號}" for r in big.itertuples()))
    _json.dump(dict(TIME_FACTOR=TIME_FACTOR, n=len(df)), open(TIMING_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"校正結果：整體時間 ×{TIME_FACTOR:.2f}（原本 ×{old:.2f}）→ 已存成 {TIMING_JSON}；請重跑第 6 節以後的格子")
    return out


# ===== 7. 地圖（folium） =====
LEVEL_NAME = ["高風險", "很高風險", "極高風險"]
LEVEL_COLOR = ["#f59f00", "#c92a2a", "#111111"]   # 琥珀 → 紅 → 黑，越黑越危險

def hot_junction_points(path, top=6):
    """路線經過的高風險路口（全市前 5%，用目前準備好的情境），依危險程度排序取前 top 個。
    回傳 [dict(node, lat, lon, level=0/1/2（高／很高／極高）, level_name, name)]；地圖（電腦版、手機版）共用。不含起訖點。"""
    hot, seen_c = [], set()
    for b_ in path[1:-1]:
        cid = NODE_CLUSTER.get(b_, b_)
        if cid in seen_c:
            continue
        rate = CLUSTER_RATE.get(cid, 0.0)                      # 合併後路口的風險率（大路口被拆成的多個節點已相加）
        if rate >= NODE_HIGH_THR:
            seen_c.add(cid); hot.append((rate, b_, cid))
    hot.sort(reverse=True)
    out = []
    for rate, nd, cid in hot[:top]:
        lv = max(sum(rate >= t for t in NODE_LEVEL_THR) - 1, 0)
        nm = junction_name(cid)
        out.append(dict(node=nd, lat=G.nodes[nd]["y"], lon=G.nodes[nd]["x"], level=lv, level_name=LEVEL_NAME[lv],
                        name=nm if isinstance(nm, str) and nm else "無名路口"))
    return out


def draw_routes(routes, table):
    import folium
    colors = {"最快": "#e03131", "平衡": "#f08c00", "最安全": "#2b8a3e"}
    first = next(iter(routes.values()))["path"]
    mid = first[len(first) // 2]
    m = folium.Map(location=(G.nodes[mid]["y"], G.nodes[mid]["x"]), zoom_start=13, tiles=None)

    # 底圖：Colab 裡 OpenStreetMap 官方圖磚常被擋（403），CARTO 現在需要金鑰，所以預設用 Esri。
    # 地圖右上角的圖層按鈕可以切換底圖，不需要重跑。
    ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/"
    bases = [
        ("Esri 街道圖", ESRI + "World_Street_Map/MapServer/tile/{z}/{y}/{x}", "Tiles © Esri", True),
        ("Esri 淺灰底圖", ESRI + "Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}", "Tiles © Esri", False),
        ("OpenTopoMap", "https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", "© OpenTopoMap, © OpenStreetMap contributors", False),
    ]
    for name, url, attr, show in bases:
        folium.TileLayer(tiles=url, attr=attr, name=name, overlay=False, control=True, show=show, max_zoom=19).add_to(m)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap（Colab 內常被擋）", overlay=False, show=False).add_to(m)

    # 每條路線一個圖層（右上角可勾選顯示／隱藏）；重疊的路段用「左右平移」並排顯示，才不會互相遮住
    try:
        from folium.plugins import PolyLineOffset
    except ImportError:
        PolyLineOffset = None
    offsets = {"最快": -4, "平衡": 0, "最安全": 4}
    best = table["路線分數"].max()
    for label, r in routes.items():
        key = label.split("＝")[0]
        c = colors.get(key, "#1c7ed6")
        pts = [(G.nodes[n]["y"], G.nodes[n]["x"]) for n in r["path"]]
        row = table[table["路線"] == label].iloc[0]
        tip = f"{label}｜{row['騎乘分鐘']} 分、風險指數 {row['風險指數']}（最快=100）、分數 {row['路線分數']}"
        group = folium.FeatureGroup(name=f"{label}（{row['騎乘分鐘']} 分、風險指數 {row['風險指數']}）")
        if PolyLineOffset is not None:
            PolyLineOffset(pts, color=c, weight=5, opacity=0.95, offset=offsets.get(key, 0), tooltip=tip).add_to(group)
        else:  # 沒有平移功能時，用「由粗到細」疊起來，重疊處也看得到每一條
            w = {"最快": 12, "平衡": 8, "最安全": 4}.get(key, 6)
            folium.PolyLine(pts, color=c, weight=w, opacity=0.95, tooltip=tip).add_to(group)
        # 這條路線經過的高風險路口（全市前 5%）用圓圈標出：顏色＝危險等級（越黑越危險），圈的大小＝哪條路線（最快最大）。
        # 沒有圈 = 這條路線沒經過全市前 5% 的高風險路口（不是沒畫）。
        radius = {"最快": 13, "平衡": 9, "最安全": 5}.get(key, 8)
        for j in hot_junction_points(r["path"]):
            lv = j["level"]                                                 # 0=高 1=很高 2=極高
            folium.CircleMarker((j["lat"], j["lon"]), radius=radius, color=LEVEL_COLOR[lv], weight=4,
                                fill=True, fill_color=LEVEL_COLOR[lv], fill_opacity=0.15,
                                tooltip=f"【{j['level_name']}】{key}路線經過：{j['name']}").add_to(group)
        group.add_to(m)
    p0 = routes[next(iter(routes))]["path"]
    folium.Marker((G.nodes[p0[0]]["y"], G.nodes[p0[0]]["x"]), tooltip="起點").add_to(m)
    folium.Marker((G.nodes[p0[-1]]["y"], G.nodes[p0[-1]]["x"]), tooltip="終點").add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    legend = (
        '<div style="position: fixed; bottom: 30px; left: 30px; z-index: 9999; background: white; '
        'padding: 8px 12px; border: 1px solid #999; border-radius: 6px; font-size: 13px;">'
        '<b>路線</b>（重疊處並排顯示）<br><span style="color:#e03131">━</span> 最快　'
        '<span style="color:#f08c00">━</span> 平衡　<span style="color:#2b8a3e">━</span> 最安全<br><b>路口危險等級</b>（圓圈顏色，越黑越危險；圈越大＝越快的路線）<br><span style="color:#f59f00">●</span> 高（全市前 5%）　<span style="color:#c92a2a">●</span> 很高（前 2%）　<span style="color:#111">●</span> 極高（前 0.5%）</div>')
    m.get_root().html.add_child(folium.Element(legend))
    return m


# ===== 7.5 轉彎指引＋Google 地圖連結 =====
from urllib.parse import quote

# ---------- A. 轉彎指引（到路口要左轉還是右轉） ----------
def _edge_pts(u, v, e):
    """這段路的座標 [(lat, lon), ...]；有彎曲的幾何就用幾何，沒有就用兩端路口。"""
    g = e.get("geometry")
    if g is not None and hasattr(g, "coords"):
        pts = [(y, x) for x, y in g.coords]
        # 幾何的方向有時和 u→v 相反，用離 u 近的那一端當起點
        du = (pts[0][0] - G.nodes[u]["y"]) ** 2 + (pts[0][1] - G.nodes[u]["x"]) ** 2
        dv = (pts[-1][0] - G.nodes[u]["y"]) ** 2 + (pts[-1][1] - G.nodes[u]["x"]) ** 2
        return pts if du <= dv else pts[::-1]
    return [(G.nodes[u]["y"], G.nodes[u]["x"]), (G.nodes[v]["y"], G.nodes[v]["x"])]

def _bearing(p, q):
    """從 p 走到 q 的方位角（0～360，北 = 0，順時針）"""
    la1, lo1, la2, lo2 = map(math.radians, (p[0], p[1], q[0], q[1]))
    y = math.sin(lo2 - lo1) * math.cos(la2)
    x = math.cos(la1) * math.sin(la2) - math.sin(la1) * math.cos(la2) * math.cos(lo2 - lo1)
    return (math.degrees(math.atan2(y, x)) + 360) % 360

def _turn_kind(diff):
    """diff：轉向角（正 = 右轉，負 = 左轉）"""
    a = abs(diff)
    if a < 25:   return "直行"
    side = "右" if diff > 0 else "左"
    if a < 60:   return f"稍微向{side}"
    if a < 120:  return f"{side}轉"
    if a < 170:  return f"向{side}急轉"
    return "迴轉"

STRUCT_WORDS = ("隧道", "橋", "地下道", "涵洞", "高架", "匝道")      # 橋、隧道這類名稱視為「同一條路的一部分」，不單獨報

def _base(name):
    """路名去掉「X段」與別名，例如「中山北路三段/中山橋」→「中山北路」；橋、隧道回傳 None（沿用目前的路）。"""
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
    """這個路口交會的其他道路名稱（排除我們正在走的路與要進入的路）。"""
    found = []
    for nb_ in set(G.successors(node)) | set(G.predecessors(node)):
        for a, b in ((node, nb_), (nb_, node)):
            if G.has_edge(a, b):
                for e in G[a][b].values():
                    for n in edge_names(e):
                        bn = _base(n)
                        if bn and bn not in avoid and bn not in found:
                            found.append(bn)
    return found[0] if found else ""

def turn_guidance(path, lam=0.0, look_m=40.0, min_run_m=30.0):
    """把一條路線整理成「沿著哪條路走多遠 → 在哪個路口怎麼轉」。
    - 只在「換到另一條路」時報一次（X 段變 Y 段、橋、隧道不算），過短的小段併進前後；
    - 轉向角用路口前後各 look_m 公尺的方向計算（比只看兩個路口連線準，彎路、雙向分隔道也不會亂報）；
    - 路線上風險屬全市前 5% 的路口，會列在該段的「高風險路口」。"""
    E = []
    for u, v in zip(path[:-1], path[1:]):
        e = best_edge(u, v, lam)
        names = edge_names(e)
        E.append(dict(u=u, v=v, e=e, pts=_edge_pts(u, v, e), base=_base(names[0]) if names else None,
                      name=names[0] if names else ""))
    # 把全部座標接成一條線，記下每條邊的起點在第幾個點、累積距離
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
    cur = next((d["base"] for d in E if d["base"]), "")
    seen_hot = set()
    steps = [dict(指示="出發", 道路=E[0]["name"] or "（無名稱道路）", 公尺=0.0, 路口="", 高風險路口=[], _base=cur)]
    def run_len(i):
        n, b = 0.0, E[i]["base"]
        for d in E[i:]:
            if d["base"] not in (b, None):
                break
            n += d["e"]["length"]
        return n
    for i, d in enumerate(E):
        b = d["base"]
        if i > 0 and b and b != cur and run_len(i) >= min_run_m:
            si = start_i[i]
            diff = (_bearing(P[si], pt_near(si, look_m)) - _bearing(pt_near(si, -look_m), P[si]) + 540) % 360 - 180
            kind = _turn_kind(diff)
            cross = _cross_street(d["u"], {cur, b})
            steps.append(dict(指示=kind if kind != "直行" else "繼續直行", 道路=d["name"], 公尺=0.0,
                              路口=cross, 高風險路口=[], _base=b))
            cur = b
        steps[-1]["公尺"] += d["e"]["length"]
        cid_ = NODE_CLUSTER.get(d["v"], d["v"])
        if i < len(E) - 1 and cid_ not in seen_hot and CLUSTER_RATE.get(cid_, 0.0) >= NODE_HIGH_THR:        # 走過這條邊的終點路口（合併後）
            seen_hot.add(cid_)
            nxt = E[i + 1]
            lab = _cross_street(d["v"], {d["base"], nxt["base"]}) or (NODE_NAME.get(str(d["v"])) if isinstance(NODE_NAME.get(str(d["v"])), str) else "")
            steps[-1]["高風險路口"].append(lab or "無名路口")
    return steps

def format_steps(steps):
    lines = []
    for i, s in enumerate(steps, 1):
        dist = f"{s['公尺'] / 1000:.1f} 公里" if s["公尺"] >= 1000 else f"{s['公尺']:.0f} 公尺"
        if s["指示"] == "出發":
            txt = f"從 {s['道路']} 出發，直行 {dist}"
        else:
            at = f"在「{s['路口']}」路口" if s["路口"] else "在前方路口"
            txt = f"{at}{s['指示']}，進入 {s['道路']}，行駛 {dist}"
        if s["高風險路口"]:
            txt += "　⚠️ 途中高風險路口：" + "、".join(s["高風險路口"]) + "（全市前 5%，請減速、注意來車）"
        lines.append(f"{i}. {txt}")
    lines.append(f"{len(steps) + 1}. 抵達目的地")
    return "\n".join(lines)

# ---------- B. 一條連結導到 Google 地圖（近似，不是我們算出來的路線的精確複製） ----------
# 重要限制（用你的實測驗證過）：Google 地圖的連結只能帶「起點、終點、中途點」，不能帶一條畫好的路線；
# 而且 Google 會把每個中途點當成「要停靠的地點」（常被換成附近的地址或店家），並在點與點之間自己選路。
# 所以中途點越多、越在小巷，實際路線繞得越多（實測：5～6 個中途點時，距離比我們多 2～3 成，還會繞進小尾巴）。
# 因此這裡的做法是：① 中途點越少越好（手機最多 2 個、電腦最多 3 個整形點）；
# ② 只選在「大馬路與大馬路的路口」、且彼此和起訖點都隔一段距離，不選小巷、不選緊貼起訖點的點。
# 「粗估重合」只是假設 Google 走我們路網上的最短時間路線估的，僅供參考，不代表 Google 真的會這樣走。
ARTERIAL = MAIN | {"tertiary", "tertiary_link"}                  # 可當中途點的道路等級（大馬路）
MAX_SHAPE_POINTS = {3: 2, 9: 8}                                   # Google 中途點上限 → 實際最多用幾個整形點
MIN_WP_GAP_M = 800                                                # 中途點之間、與起訖點之間至少隔多遠（沿路線量）
MIN_WP_GAP2_M = 500                                               # 放寬到小街的轉彎點時，間距降到這個值
SHORT_TRIP_M = 3000                                               # 短於這個距離就不放中途點

def _arterial_junctions(path, len_m):
    """路線上「大馬路 ↔ 大馬路」的路口（至少 3 條路相連），回傳 {節點: 沿路線的累積距離}。"""
    out = {}
    for i in range(1, len(path) - 1):
        v = path[i]
        e1, e2 = best_edge(path[i - 1], v, 0), best_edge(v, path[i + 1], 0)
        if hw_of(e1) not in ARTERIAL or hw_of(e2) not in ARTERIAL:
            continue
        if len(set(G.successors(v)) | set(G.predecessors(v))) < 3:
            continue
        out[v] = len_m[i]
    return out

WP_METHOD = "turn"      # "turn"＝只在「轉彎點」放中途點（預設）；"overlap"＝用粗估重合率挑（舊做法）
MIN_TURN_DEG = 45       # 轉彎角度至少幾度才算轉彎點
MIN_TURN_GAP_M = 500    # 轉彎點與起訖點、彼此至少隔幾公尺（太近的點會讓 Google 繞進去）
MINOR_ROADS = {"tertiary", "tertiary_link", "residential", "unclassified", "living_street"}   # 第二層候選：一般有名字的路（不含巷弄）
MIN_TURN_END2_M = 150   # 第二層轉彎點離起點／終點至少幾公尺（接近終點的最後一個轉彎也要標得到）
MIN_TURN_GAP2_M = 300   # 第二層（一般道路）轉彎點的間距要求：可以比大路口近一點，才標得到接近終點的連續轉彎
MIN_TURN_DEG2 = 30      # 第二層轉彎角度門檻（「稍微向左／右」也算，像南寧路接和平西路）
MIN_DEV_M = 150         # 轉彎點離「前後兩個已選點的連線」至少幾公尺才值得放（路線本來就接近直線的地方不放）

def _turn_deg(path, i):
    """路線在第 i 個節點轉了幾度（正＝右轉，負＝左轉）；用該節點前後各約 20 公尺內的幾何計算。"""
    u, v, w = path[i - 1], path[i], path[i + 1]
    p1, p2 = _edge_pts(u, v, best_edge(u, v, 0)), _edge_pts(v, w, best_edge(v, w, 0))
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

def _turn_candidates(path, tier=1):
    """路線上適合當中途點的「轉彎點」：換到另一條路、轉角夠大、至少 3 條路相連、前後都不是巷弄。
    tier 1：大路轉大路、轉角 ≥ MIN_TURN_DEG；tier 2：放寬到一般有名字的路、轉角 ≥ MIN_TURN_DEG2。"""
    ok = ARTERIAL if tier == 1 else ARTERIAL | MINOR_ROADS
    deg = MIN_TURN_DEG if tier == 1 else MIN_TURN_DEG2
    out = []
    for i in range(1, len(path) - 1):
        v = path[i]
        e1, e2 = best_edge(path[i - 1], v, 0), best_edge(v, path[i + 1], 0)
        if hw_of(e1) not in ok or hw_of(e2) not in ok:
            continue
        n1, n2 = edge_names(e1), edge_names(e2)
        if any(("巷" in n or "弄" in n) for n in n1 + n2):
            continue
        b1, b2 = (_base(n1[0]) if n1 else None), (_base(n2[0]) if n2 else None)
        if not b1 or not b2 or b1 == b2:
            continue                                                   # 沒換路（同一條路、橋、隧道）就不是轉彎點
        if len(set(G.successors(v)) | set(G.predecessors(v))) < 3 or abs(_turn_deg(path, i)) < deg:
            continue
        out.append(v)
    return out

def pick_waypoints(path, k=2, target=0.98, method=None):
    """挑最多 k 個整形點。回傳（中途點節點, 粗估重合率）。
    method="turn"：候選＝轉彎點（大路轉大路、轉角 ≥ MIN_TURN_DEG），每次挑「離前後兩個已選點連線最遠」的轉彎點（離連線不到 MIN_DEV_M 公尺就不放）；
    method="overlap"：每次補在「假設的 Google 路線最沒重現的那段」的中間大路口。候選點都要離起訖點和彼此夠遠（turn：MIN_TURN_GAP_M；overlap：MIN_WP_GAP_M）。"""
    method = method or WP_METHOD
    ours = list(zip(path[:-1], path[1:]))
    len_of = {(u, v): best_edge(u, v, 0)["length"] for u, v in ours}
    total = sum(len_of.values())
    if k <= 0 or total < SHORT_TRIP_M:
        return [], 1.0
    cum = [0.0]
    for e in ours:
        cum.append(cum[-1] + len_of[e])
    idx = {n: i for i, n in enumerate(path)}
    anchors = [path[0], path[-1]]
    def proxy_edges(anch):
        es = set()
        for a, b in zip(anch[:-1], anch[1:]):
            p = shortest(a, b, 0)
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
        cand = _turn_candidates(path)
        ll = lambda n: (G.nodes[n]["y"], G.nodes[n]["x"])
        # 第一輪：大路口的轉彎點，每次挑「離前後兩個已選點連線最遠」的（Douglas–Peucker）；第二輪：名額還有剩，再補一般道路的轉彎點
        for cand, gap, end_gap, dev_min in ((_turn_candidates(path, 1), MIN_TURN_GAP_M, MIN_TURN_GAP_M, MIN_DEV_M),
                                            (_turn_candidates(path, 2), MIN_TURN_GAP2_M, MIN_TURN_END2_M, 0.0)):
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
    cand = _arterial_junctions(path, cum)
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
            opts = [n for n in cand if lo <= cum[idx[n]] <= hi and n not in anchors and far_enough(n)]
            if opts:
                pick = min(opts, key=lambda n: abs(cum[idx[n]] - mid)); break
        if pick is None:
            break
        anchors.append(pick)
        anchors.sort(key=lambda n: idx[n])
    return anchors[1:-1], overlap

def google_maps_url(path, max_waypoints=3, mode="two-wheeler"):
    """回傳（連結, 粗估重合率, 中途點座標）。max_waypoints 是 Google 的上限（手機 3、其他 9），實際只用 MAX_SHAPE_POINTS 個。
    mode：two-wheeler（機車）、driving、bicycling、walking。"""
    wps, overlap = pick_waypoints(path, MAX_SHAPE_POINTS.get(max_waypoints, 2))
    ll = lambda n: f"{G.nodes[n]['y']:.6f},{G.nodes[n]['x']:.6f}"
    url = ("https://www.google.com/maps/dir/?api=1&origin=" + ll(path[0]) + "&destination=" + ll(path[-1])
           + "&travelmode=" + mode)
    if wps:
        url += "&waypoints=" + quote("|".join(ll(n) for n in wps), safe=",")
    return url, overlap, [(G.nodes[n]["y"], G.nodes[n]["x"]) for n in wps]



# ===== 7.6 Google Routes API 的機車時間 =====
# ---- 用 Google Routes API 取得「我們這條路線」的機車行駛時間（含即時路況） ----
# 做法：起點、終點，加上 7.5 節挑出的轉彎點當「經過點」（via：只經過、不停靠），用 TWO_WHEELER（機車）模式查時間。
# 選路還是我們的引擎；Google 只提供時間。風險（路段風險率 × 公里 × 停留時間）也依 Google 時間等比例重算。
# 需要：Google Cloud 啟用「Routes API」，金鑰（5.6 節的 GOOGLE_API_KEY）的 API 限制要包含它。
# 注意：Google 說明機車路線目前是 beta，不一定是機車的最佳路徑，畫面上要提醒使用者；TWO_WHEELER 的計費比開車高。
from datetime import timezone, timedelta
ROUTES_API_URL = "https://routes.googleapis.com/directions/v2:computeRoutes"
GOOGLE_VIA_MAX = 8                 # 最多幾個經過點（越多越貼近我們的路線）
GOOGLE_VIA_OFFSET_M = 30         # 經過點放在「轉彎後新那條路上」離路口幾公尺（放在路口正中央，Google 常會對到上方的高架橋或對向車道而算不出路線）
GOOGLE_FREE_TOL = 0.05          # 最快路線改用「Google 自己選的路」時，距離要和我們相差 5% 以內才採用
GOOGLE_DIST_WARN = 0.15            # Google 回傳的距離和我們差超過 15%，代表它走的路和我們不太一樣
ROUTES_CALLS = {"n": 0}            # 這次執行呼叫了幾次（對照免費額度）
_ROUTE_CACHE = {}                  # 同一條路線、同一個出發時間（到分鐘）只查一次

def google_route_time(path, depart=None, allow_free=False):
    """回傳（分鐘, 公里, 說明）；失敗時分鐘是 None，說明寫原因。depart 是台北時間（沒有時區的 datetime）。
    依序試：經過點（via，只經過不停靠）→ 停靠點（stopover，和在 Google 地圖上手動加點一樣）→ 減少點數再試。
    allow_free=True（只給「最快」路線）：最後再試不帶任何點、讓 Google 自己選路；Google 自己選的就是它的最快路線，
    所以其他路線不能用這招（否則安全路線會拿到最快路線的時間）。"""
    if not GOOGLE_API_KEY:
        return None, None, "沒有設定 GOOGLE_API_KEY"
    msgs, tried = [], set()
    for n_via in (GOOGLE_VIA_MAX, 4, 2):
        wps = tuple(pick_waypoints(path, n_via)[0])
        if wps in tried:                                   # 這條路線能用的轉彎點本來就比較少時，不重送一模一樣的請求
            continue
        tried.add(wps)
        for via in ((True, False) if wps else (True,)):
            out = _google_route_once(path, depart, n_via, via)
            kind = "經過點" if via else "停靠點"
            if out[0] is not None:
                return out[0], out[1], "ok" if (via and n_via == GOOGLE_VIA_MAX) else f"ok（用 {len(wps)} 個{kind}才查到）"
            msgs.append(f"{len(wps)} 個{kind}：{out[2]}")
            if "PERMISSION" in out[2] or "API key" in out[2] or "連線失敗" in out[2] or "403" in out[2]:
                return None, None, "；".join(msgs)         # 金鑰、權限、網路的問題，重試也沒用
    if allow_free:
        out = _google_route_once(path, depart, 0, True)
        if out[0] is not None:
            mine = sum(best_edge(u, v, 0)["length"] for u, v in zip(path[:-1], path[1:])) / 1000
            if mine > 0 and abs(out[1] - mine) / mine <= GOOGLE_FREE_TOL:
                return out[0], out[1], "ok（改用 Google 自己選的路；距離和我們相近）"
            msgs.append(f"Google 自己選的路 {out[1]:.1f} 公里，和我們的 {mine:.1f} 公里差太多，不採用")
    return None, None, "；".join(msgs)

def _via_location(path, n):
    """經過點：轉彎後新那條路上、離路口 GOOGLE_VIA_OFFSET_M 公尺的位置，附上行進方向（heading，0＝北、90＝東）。"""
    i = path.index(n)
    if i + 1 >= len(path):
        return {"latLng": {"latitude": G.nodes[n]["y"], "longitude": G.nodes[n]["x"]}}
    m = path[i + 1]
    pts = _edge_pts(n, m, best_edge(n, m, 0))                       # [(lat, lon), ...]，從 n 往 m
    total = sum(_hav(a, b) for a, b in zip(pts[:-1], pts[1:]))
    want, acc = min(GOOGLE_VIA_OFFSET_M, total / 2), 0.0
    p, q = pts[0], pts[1]
    for a, b in zip(pts[:-1], pts[1:]):
        d = _hav(a, b)
        if acc + d >= want and d > 0:
            t = (want - acc) / d
            p, q = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t), b
            break
        acc += d
        p, q = b, b
    heading = int(round(_bearing(p, q) if p != q else _bearing(pts[0], pts[-1]))) % 360
    return {"latLng": {"latitude": p[0], "longitude": p[1]}, "heading": heading}

def _google_route_once(path, depart, n_via, via=True, travel_mode="TWO_WHEELER"):
    wps = pick_waypoints(path, n_via)[0] if n_via > 0 else []
    key = (tuple(path), depart.strftime("%Y%m%d%H%M") if depart else "", n_via, via, travel_mode)
    if key in _ROUTE_CACHE:
        return _ROUTE_CACHE[key]
    pt = lambda n: {"location": {"latLng": {"latitude": G.nodes[n]["y"], "longitude": G.nodes[n]["x"]}}}
    body = {"origin": pt(path[0]), "destination": pt(path[-1]),
            "intermediates": [{"location": _via_location(path, n), "via": via} for n in wps],
            "travelMode": travel_mode, "routingPreference": "TRAFFIC_AWARE", "languageCode": "zh-TW", "units": "METRIC"}
    if depart is not None:
        utc = (depart - timedelta(hours=8)).replace(tzinfo=timezone.utc)          # 台北時間 → UTC
        if utc > datetime.now(timezone.utc) + timedelta(minutes=1):               # 過去的時間 Google 不收，就用「現在」
            body["departureTime"] = utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    headers = {"Content-Type": "application/json", "X-Goog-Api-Key": GOOGLE_API_KEY,
               "X-Goog-FieldMask": "routes.duration,routes.staticDuration,routes.distanceMeters"}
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
        return None, None, "Google 找不到這條路線（可能是經過點機車不能走）"
    rt = js["routes"][0]
    out = (float(str(rt["duration"]).rstrip("s")) / 60, rt.get("distanceMeters", 0) / 1000, "ok")
    _ROUTE_CACHE[key] = out
    return out

def apply_google_times(table, routes, ctx, depart, w=0.5):
    """把每條路線的時間換成 Google 的，風險依時間等比例重算，重新做比較表。回傳（新表, 新路線細節, 提醒清單）。
    三條路線一定要用「同一種」時間比較（不然風險指數會失真：時間被縮短的那條，風險也跟著變小）：
    有的查到、有的查不到時，查不到的用「查到的那幾條 Google ÷ 我們」的平均比例換算；全部查不到就都用我們估的。"""
    got, notes = {}, []
    for label, r in routes.items():
        gm, gkm, msg = google_route_time(r["path"], depart, allow_free="最快" in label.split("＝"))
        got[label] = (gm, gkm, msg)
        if gm is None:
            notes.append(f"{label}：查不到 Google 時間（{msg}）")
        elif msg != "ok":
            notes.append(f"{label}：{msg}")
    ratios = [g[0] / routes[k]["分鐘"] for k, g in got.items() if g[0] is not None and routes[k]["分鐘"] > 0]
    fill = float(np.mean(ratios)) if ratios else None
    new = {}
    for label, r in routes.items():
        gm, gkm, msg = got[label]
        r2 = dict(r, 我們估的分鐘=r["分鐘"], 時間來源="我們估的", Google公里=np.nan)
        if gm is not None:
            ratio, src = gm / r["分鐘"] if r["分鐘"] > 0 else 1.0, "Google"
            r2["Google公里"] = gkm
            if r["公里"] > 0 and abs(gkm - r["公里"]) / r["公里"] > GOOGLE_DIST_WARN:
                notes.append(f"{label}：Google 的距離 {gkm:.1f} 公里和我們的 {r['公里']:.1f} 公里差比較多，它走的路可能不同，時間僅供參考")
        elif fill is not None:
            ratio, src = fill, f"換算（其他路線 Google÷我們 ×{fill:.2f}）"
        else:
            ratio, src = 1.0, "我們估的"
        r2.update(分鐘=r["分鐘"] * ratio, R=r["R"] * ratio, R_seg=r["R_seg"] * ratio, R_node=r["R_node"] * ratio, 時間來源=src)
        new[label] = r2
    t2 = build_table(new, ctx["slot"], w)
    extra = pd.DataFrame([{"路線": k, "我們估的分鐘": round(v["我們估的分鐘"], 1), "時間來源": v["時間來源"],
                           "Google公里": round(v["Google公里"], 1) if v["Google公里"] == v["Google公里"] else "—"} for k, v in new.items()])
    t2 = t2.merge(extra, on="路線", how="left")
    if ratios:
        notes.append("騎乘時間來自 Google 地圖（機車路線為 beta，不一定是機車的最佳路徑，請注意實際路況與交通號誌）")
    return t2, new, notes


def google_diagnose(path, depart=None):
    """診斷：同一條路線用幾種寫法各查一次（會多花幾次呼叫），並印出經過點的 Google 地圖連結，看點落在哪條路上。"""
    wps = pick_waypoints(path, GOOGLE_VIA_MAX)[0]
    print(f"經過點 {len(wps)} 個（點連結看它落在哪條路上；應該在我們路線轉彎後的那條路上）：")
    for n in wps:
        loc = _via_location(path, n)["latLng"]
        print(f"  https://www.google.com/maps/search/?api=1&query={loc['latitude']:.6f},{loc['longitude']:.6f}")
    for mode in ("TWO_WHEELER", "DRIVE"):
        for via in (True, False):
            _ROUTE_CACHE.pop((tuple(path), depart.strftime("%Y%m%d%H%M") if depart else "", GOOGLE_VIA_MAX, via, mode), None)
            out = _google_route_once(path, depart, GOOGLE_VIA_MAX, via, mode)
            res = f"{out[0]:.1f} 分、{out[1]:.1f} 公里" if out[0] is not None else out[2]
            print(f"  {mode:11s}｜{'經過點(via)' if via else '停靠點(stopover)'}：{res}")


# =====================================================================
# 給網頁用的主要函式
# =====================================================================
import threading
LOCK = threading.RLock()          # prepare_context 會改共用的路網 G：同一時間只讓一個查詢跑

from weather import get_weather_at, rain_prob_of, format_weather


def path_latlon(path):
    """路線（路口編號串）→ [(緯度, 經度), ...]，給地圖畫線用。"""
    return [(G.nodes[n]["y"], G.nodes[n]["x"]) for n in path]


def plan_route(start, end, depart=None, rain_prob=None, w=0.5, use_weather=True, use_google_time=False):
    """機車路線：一次做完所有步驟。
    start, end：站內地點名稱、地址、"緯度,經度" 字串，或 (經度, 緯度)（地圖點選）。
    depart：出發時間（datetime，台北時間；None＝現在）。
    rain_prob：降雨機率 %；None＝用天氣預報自動帶入（use_weather=True 時），查不到就當 0。
    w：安全偏好（0＝全看安全，1＝全看速度）。
    use_google_time：True＝用 Google Routes API 的機車時間取代我們估的（要金鑰；每次約呼叫 3 次，會計費）。

    回傳 dict：
      ok, error                    失敗時 ok=False，error 是可以直接顯示的訊息
      start, end                   地點解析結果（places.py 的 dict，含 label、warnings）
      weather                      天氣 dict（weather.py；查不到時 ok=False）
      rain_prob                    實際用的降雨機率
      table                        比較表（DataFrame，每列一條路線；欄位見 build_table）
      routes                       {路線標籤: 路線細節}；細節含 path（路口編號）、latlon（畫線用）、分鐘、公里…
      ctx                          情境（時段、平假日、雨天、flags＝要顯示的警示文字清單）
      guidance                     {路線標籤: 轉彎指引文字}
      google_url                   {路線標籤: {"mobile": 連結, "desktop": 連結}}（近似路線，要註明可能不同）
      notes                        其他提醒（例如 Google 時間的來源）
    """
    depart = depart or datetime.now()
    out = dict(ok=False, error=None, notes=[])
    a, b = resolve_place(start), resolve_place(end)
    out.update(start=a, end=b)
    for role, r in (("起點", a), ("終點", b)):
        if not r["ok"]:
            out["error"] = f"{role}：{r['error']}" + (f"（候選：{'、'.join(r['candidates'])}）" if r["candidates"] else "")
            return out
    if a["node"] == b["node"]:
        out["error"] = "起點和終點太近（對到同一個路口），請選遠一點的地點。"
        return out
    weather = {"ok": False}
    if rain_prob is None:
        if use_weather:
            weather = get_weather_at(a["lat"], a["lon"], depart)
            rain_prob = rain_prob_of(weather, manual=0)
            if not weather.get("ok"):
                out["notes"].append("查不到天氣，降雨機率當作 0%")
        else:
            rain_prob = 0
    out.update(weather=weather, rain_prob=rain_prob)
    with LOCK:
        table, routes, ctx = find_routes((a["lon"], a["lat"]), (b["lon"], b["lat"]), depart, rain_prob, w)
        if use_google_time:
            table, routes, notes = apply_google_times(table, routes, ctx, depart, w)
            out["notes"] += notes
        guidance, urls = {}, {}
        for label, r in routes.items():
            r["latlon"] = path_latlon(r["path"])
            r["junctions"] = hot_junction_points(r["path"])          # 這次情境的高風險路口（手機版地圖畫圈用）
            guidance[label] = format_steps(turn_guidance(r["path"], r.get("lam", 0.0)))
            urls[label] = {"mobile": google_maps_url(r["path"], 3)[0], "desktop": google_maps_url(r["path"], 9)[0]}
    out.update(ok=True, table=table, routes=routes, ctx=ctx, guidance=guidance, google_url=urls)
    out["notes"].append("Google 地圖連結是近似路線：Google 會自己在中途點之間選路，實際路線可能與推薦略有不同，請以我們的地圖與轉彎指引為準。")
    return out
