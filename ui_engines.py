"""Streamlit 畫面：最終版引擎（排行程、機車路線、腳踏車路線）。
引擎用 @st.cache_resource 只載入一次、所有使用者共用；腳踏車引擎要用到才載入（省記憶體）。
這個檔案只放畫面；演算法在 moto_engine.py / bike_engine.py / planner.py（和筆記本一致）。"""
import os
from datetime import datetime, timedelta, time

import pandas as pd
from weather import format_weather
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RISK_ICON = {"低": "🟢", "中": "🟡", "高": "🟠", "極高": "🔴"}


@st.cache_resource(show_spinner="第一次開啟要載入路網與風險資料，約 20～60 秒…")
def get_moto():
    import moto_engine
    return moto_engine


@st.cache_resource(show_spinner="載入腳踏車路網與自行車道，約 1～2 分鐘…")
def get_bike():
    import bike_engine
    return bike_engine


@st.cache_resource(show_spinner="載入景點與營業時間…")
def get_planner():
    import planner
    return planner


@st.cache_data
def load_hot():
    import hotspot
    return hotspot.load(DATA)


def has_key():
    from config import GOOGLE_API_KEY
    return bool(GOOGLE_API_KEY)


def show_map(m, key, height=420):
    from streamlit_folium import st_folium
    st_folium(m, height=height, use_container_width=True, returned_objects=[], key=key)


def depart_input(prefix, default_time=None):
    """出發日期＋時間。路線頁預設「現在出發」（台灣時間；勾著時按下查詢那一刻的時間），取消勾選才用自己設定的時間；
    行程頁傳 default_time=time(9, 0)（和手機版一樣預設早上 9 點）。時間可以直接打字，例如 14:30。
    （路線頁的輸入在 st.form 裡，表單內不能放一般按鈕，所以用勾選框。）"""
    now = datetime.now().replace(second=0, microsecond=0)
    kd, kt = prefix + "_d", prefix + "_t"
    st.session_state.setdefault(kd, now.date())
    st.session_state.setdefault(kt, default_time or now.time())
    cols = st.columns([2, 2, 1] if default_time is None else [1, 1], vertical_alignment="bottom")
    d = cols[0].date_input("出發日期", min_value=now.date() - timedelta(days=7), max_value=now.date() + timedelta(days=15), key=kd)
    t = cols[1].time_input("出發時間", step=300, key=kt, help="可以直接打字，例如 14:30；下拉選單每 5 分鐘一格")
    if default_time is None and cols[2].checkbox("🕒 現在出發", value=True, key=prefix + "_now",
                                                 help="勾著：用按下查詢那一刻的時間。想查別的時間，取消勾選再設定日期和時間"):
        return datetime.now().replace(second=0, microsecond=0)
    return datetime.combine(d, t)


def road_path(a, b):
    """沿著機車路網的最短路線：a, b 為 dict(lat, lng)。回傳（[(lat, lng), ...], 公里）。
    用路長當權重（不受情境影響、不需要鎖），只用來畫圖和找順路的店。"""
    import networkx as nx
    M = get_moto()
    G = M.G
    s, t = M.nearest_node(a["lng"], a["lat"]), M.nearest_node(b["lng"], b["lat"])
    path = nx.shortest_path(G, s, t, weight=lambda u, v, dd: min(e["length"] for e in dd.values()))
    coords, km = [(a["lat"], a["lng"])], 0.0
    for u, v in zip(path[:-1], path[1:]):
        e = min(G[u][v].values(), key=lambda e: e["length"])
        km += e["length"] / 1000
        geom = e.get("geometry")
        if geom is not None and hasattr(geom, "coords"):
            coords += [(y, x) for x, y in geom.coords]
        else:
            coords += [(G.nodes[u]["y"], G.nodes[u]["x"]), (G.nodes[v]["y"], G.nodes[v]["x"])]
    coords.append((b["lat"], b["lng"]))
    return coords, km


def rain_input(prefix):
    """預設自動查天氣預報；查不到時當作不下雨。想自己指定就勾起來。"""
    if st.checkbox("自己指定降雨機率（不勾＝自動查天氣預報）", key=prefix + "_rain_on"):
        return float(st.slider("降雨機率 %", 0, 100, 0, 10, key=prefix + "_rain"))
    return None


def place_input(label, default, key, extra=()):
    """起點／終點：可以從清單選，也可以直接打名稱、地址或「緯度,經度」。"""
    opts = list(dict.fromkeys(list(extra) + [default]))
    try:
        return st.selectbox(label, opts, index=opts.index(default), key=key, accept_new_options=True, help="可以直接輸入地址或「緯度,經度」")
    except TypeError:                                   # 舊版 Streamlit 沒有 accept_new_options
        return st.text_input(label, default, key=key, help="景點名稱、地址，或「緯度,經度」")


def _anchor_names():
    import places
    return list(places.ANCHORS)


# ═════════════════════════ 自訂景點（Google 搜尋）═════════════════════════
def custom_spot_box():
    """搜尋 → 選一個 → 加進行程。自訂景點只存在這次瀏覽（Google 條款不允許長期保存店家資料）。"""
    import custom_spot as cs
    lst = st.session_state.setdefault("cs_list", [])
    with st.expander("找不到想去的地方？自己搜尋加進來" + (f"（已加入 {len(lst)} 個）" if lst else "")):
        if not has_key():
            st.info("這個功能需要 Google 地圖的搜尋金鑰。管理者在 Streamlit 的 Secrets 設定 GOOGLE_API_KEY 之後就能用。")
        else:
            c1, c2 = st.columns([4, 1])
            q = c1.text_input("景點或店家名稱", key="cs_q", placeholder="例如：張大千先生紀念館")
            if c2.button("搜尋", key="cs_go", use_container_width=True):
                cands, err = cs.search_places(q)
                st.session_state["cs_cands"], st.session_state["cs_err"] = cands, err
            cands = st.session_state.get("cs_cands") or []
            if st.session_state.get("cs_err") and not cands:
                st.warning(st.session_state["cs_err"])
            if cands:
                i = st.radio("選一個", range(len(cands)), key="cs_pick", format_func=lambda k: f"{cands[k]['名稱']}｜{cands[k]['地址']}")
                d_stay, d_io, _, _ = cs._defaults(cands[i])
                pid = cands[i].get("place_id", i)
                c3, c4 = st.columns(2)
                stay = c3.number_input("預計停留（分鐘）", 15, 300, int(d_stay), step=15, key=f"cs_stay_{pid}", help="Google 沒有提供停留時間，這裡依地點類型給預設值，可以自己改。")
                io = c4.selectbox("室內／室外", list(cs.IO_CODE), index=list(cs.IO_CODE).index(d_io), key=f"cs_io_{pid}")
                if st.button("加進行程", key="cs_add"):
                    spot = cs.build_spot(cands[i], stay_min=int(stay), io=io)
                    if all(x["name"] != spot["name"] for x in lst):
                        lst.append(spot)
                    st.session_state["cs_cands"] = []
                    st.rerun()
        for k, s in enumerate(list(lst)):
            a, b = st.columns([5, 1])
            a.markdown(f"📌 **{s['name']}**　停留 {s['stay_min']} 分｜{s.get('user_note') or '營業時間以 Google 為準'}")
            if b.button("移除", key=f"cs_del_{k}"):
                lst.pop(k)
                st.rerun()
        if lst:
            st.caption("自訂景點只在這次瀏覽有效，重新整理就沒了。")


# ═════════════════════════ 自選餐廳（午餐／晚餐）═════════════════════════
MEAL_SLOTS = {"午餐": ("11:30", "13:30"), "晚餐": ("17:30", "20:00")}
_pname = lambda p: (p.get("displayName") or {}).get("text", "")


def meal_box():
    """勾選「自己選餐廳」：午餐／晚餐各自用 Google 搜尋、選定一家，排行程時一起排（用餐時段內抵達）。
    不勾＝照原本：自動預留 1 小時午餐，排好之後再看附近／順路的餐廳。回傳 plan_trip 的 meals 參數（沒選就是 None）。"""
    on = st.checkbox("自己選要吃的餐廳（午餐／晚餐一起排進行程）", key="meal_on",
                     help="不勾的話，會自動預留 1 小時午餐；排好之後可以看那時附近的餐廳。")
    if not on:
        return None
    if not has_key():
        st.info("這個功能需要 Google 地圖的搜尋金鑰。管理者在 Streamlit 的 Secrets 設定 GOOGLE_API_KEY 之後就能用。")
        return None
    from food_search import find_restaurant
    picks = st.session_state.setdefault("meal_pick", {})
    for meal, (a, b) in MEAL_SLOTS.items():
        with st.container(border=True):
            st.markdown(f"**{meal}**（{a}–{b} 之間抵達；不想指定就留空）")
            p = picks.get(meal)
            if p:
                c1, c2 = st.columns([5, 1])
                c1.markdown(f"🍜 **{_pname(p)}**｜{p.get('formattedAddress', '')}")
                if c2.button("換一家", key=f"meal_clear_{meal}", use_container_width=True):
                    picks.pop(meal, None)
                    st.rerun()
                continue
            c1, c2 = st.columns([4, 1])
            q = c1.text_input(f"{meal}餐廳", key=f"meal_q_{meal}", placeholder="店名，例如：鼎泰豐", label_visibility="collapsed")
            if c2.button("搜尋", key=f"meal_go_{meal}", use_container_width=True) and q.strip():
                st.session_state[f"meal_c_{meal}"] = find_restaurant(q.strip())
            cands = st.session_state.get(f"meal_c_{meal}")
            if cands == []:
                st.warning("找不到這家店，換個關鍵字試試。")
            elif cands:
                i = st.radio("選一家（連鎖店請看地址）", range(len(cands)), key=f"meal_r_{meal}",
                             format_func=lambda k, c=cands: f"{_pname(c[k])}｜{c[k].get('formattedAddress', '')}｜⭐ {c[k].get('rating', '—')}")
                if st.button(f"選這家當{meal}", key=f"meal_ok_{meal}"):
                    picks[meal] = cands[i]
                    st.session_state[f"meal_c_{meal}"] = None
                    st.rerun()
    meals = [{"餐別": m, "時段": MEAL_SLOTS[m], "停留": 60, "place": p} for m, p in picks.items() if p]
    return meals or None


# ═════════════════════════ 排行程 ═════════════════════════
IO_LABEL = {"1": "　🏠室內", "2": "　🏠室內外"}


def _set_trip_spots(names):
    st.session_state["trip_spots"] = names


STAY_OPTS = [20, 30, 45, 60, 90, 120, 150, 180, 240]
_fmt_min = lambda m: (f"{m // 60} 小時" + (f" {m % 60} 分" if m % 60 else "")) if m >= 60 else f"{m} 分"


def stay_box(picked, customs, default_stay):
    """自訂停留時間（選填）：每個已選的地方可以改要待多久；改過的不會被自動縮短。回傳 plan_trip 的 stay_override（{名稱: 分鐘}）。"""
    rows = [(n, int(default_stay.get(n, 60))) for n in picked] + [(c["name"], int(c.get("stay_min") or 60)) for c in customs]
    if not rows:
        return {}
    out = {}
    n_set = sum(1 for n, _ in rows if st.session_state.get(f"stay_{n}"))
    with st.expander("⏱️ 調整每個地方待多久（選填）" + (f"・已自訂 {n_set} 個" if n_set else ""), expanded=n_set > 0):
        st.caption("不改就用建議時間，時間不夠時系統會自動縮短；自己設定的時間不會被縮短。")
        for n, d in rows:
            v = st.selectbox(n, [0] + STAY_OPTS, key=f"stay_{n}",
                             format_func=lambda m, d=d: f"建議 {_fmt_min(d)}" if m == 0 else _fmt_min(m))
            if v:
                out[n] = int(v)
    return out


def render_trip():
    P = get_planner()
    hot = load_hot()
    import hotspot
    import popularity
    st.markdown("#### 🧭 行程規劃")
    st.caption("選 1～6 個想去的地方（建議 2～4 個），系統會比較每一種順序，排出時間和風險比較好的行程（機車）。營業時間、午餐、天氣都會考慮。")
    t = P.spots_tbl.copy()
    counts = popularity.spot_counts()
    t["_v"] = pd.to_numeric(t.get("瀏覽人次"), errors="coerce").fillna(0)
    t["_hot"] = t["name"].map(counts).fillna(0)
    names = t.sort_values(["_hot", "_v"], ascending=False)["name"].tolist()      # 站內熱門的排前面，其次是觀光署瀏覽人次
    io_of = dict(zip(t["name"], t["indoor"].astype(str)))
    custom_spot_box()
    lst = st.session_state.get("cs_list", [])
    room = max(6 - len(lst), 1)
    combos = [c for c in popularity.top_combos(3) if all(n in io_of for n in c["spots"]) and len(c["spots"]) <= room]
    if combos:
        st.markdown("**🔥 熱門行程**　其他使用者最常一起排的景點，點一下帶入")
        for col, cb in zip(st.columns(len(combos)), combos):
            col.button("🔥 " + "＋".join(cb["spots"]) + f"（{cb['count']} 次）", key="hot_" + "|".join(cb["spots"]),
                       on_click=_set_trip_spots, args=(cb["spots"],), use_container_width=True)
    # 景點選單放在表單外面：選了之後下面的「停留時間」才會馬上跟著變
    picked = st.multiselect(f"想去的景點（最多 {room} 個；🔥＝站內熱門）", names, max_selections=room, key="trip_spots", placeholder="輸入名稱搜尋，例如：故宮",
                            format_func=lambda n: ("🔥 " if counts.get(n) else "") + n + IO_LABEL.get(io_of.get(n, ""), ""))
    stay_override = stay_box(picked, lst, dict(zip(t["name"], pd.to_numeric(t["stay_min"], errors="coerce").fillna(60).astype(int))))
    meals = meal_box()
    with st.form("trip_form"):
        start = place_input("出發地", "台北車站", "trip_start", extra=_anchor_names())
        depart = depart_input("trip", default_time=time(9, 0))
        c1, c2 = st.columns(2)
        hours = c1.selectbox("幾點前要回到終點", [None, 4, 6, 8, 10, 12], key="trip_hours",
                             format_func=lambda h: f"最多玩 {h} 小時" if h else "不限（最晚 22:00 回到終點，建議）",
                             help="不知道要多久就選「不限」，排好之後會告訴你整趟大約要多久。傍晚才開的地方（例如夜市）會排在開門之後。")
        w = c2.slider("安全 ←→ 速度", 0.0, 1.0, 0.5, 0.1, key="trip_w", help="0＝只看安全，1＝只看速度")
        rain = rain_input("trip")
        go = st.form_submit_button("排行程", use_container_width=True, type="primary")
    if go:
        if len(picked) + len(lst) < 1:
            st.warning("請至少選 1 個景點")
        else:
            with st.spinner("比較每一種順序中（景點越多越久）…"):
                st.session_state["trip_R"] = P.plan_trip(start, picked, depart, duration_h=hours, w=w, rain_prob=rain, meals=meals, custom_spots=list(lst) or None,
                                                             stay_override=stay_override or None)
    R = st.session_state.get("trip_R")
    if not R:
        return
    for n in R.get("closed", []):
        st.warning(f"{n} 當天沒有營業，已從清單移除")
    for m in R.get("meal_info", []):
        if m.get("message"):
            st.info(f"{m['餐別']}：{m['message']}")
        elif m.get("chosen"):
            st.success(f"{m['餐別']}：{m['chosen']['name']}（{m['chosen']['address']}）")
    if R.get("day_text"):
        st.caption(f"📅 {R['day_text']}")
    if not R["ok"]:
        st.error(str(R["error"]).replace("\n", "  \n"))
        if R.get("suggestions") is not None:
            st.dataframe(R["suggestions"], hide_index=True, use_container_width=True)
        return
    if R["factor"] is not None and R["factor"] < 1:
        st.info("時間不太夠，景點停留時間縮短為原本的 {:.0%}".format(R["factor"]))
    for f in R["flags"]:
        st.caption("⚠️ " + f)
    labels = [f"第 {i + 1} 名" for i in range(len(R["top"]))]
    for tab, c, (_, row) in zip(st.tabs(labels), R["top"], R["table"].iterrows()):
        with tab:
            a, b, d, e = st.columns(4)
            total = c["end"] - c["steps"][0]["start"]
            a.metric("整趟約", f"{int(total // 60)} 小時 {int(total % 60)} 分", help=f"{P.fmt(c['steps'][0]['start'])} 出發；含停留、騎車、用餐" + (f"、等開門約 {c['wait']:.0f} 分" if c["wait"] >= 5 else ""))
            e.metric("騎乘時間", f"{row['騎乘分鐘']} 分")
            b.metric("風險指數", row["風險指數"], help="騎乘時間最短的行程＝100；越低越安全（相對指標，不是事故機率）")
            d.metric("回到終點", row["回到終點"])
            st.write("**順序**：" + row["順序"])
            st.write("👍 " + row["優點"])
            st.write("👀 " + row["缺點／提醒"])
            url = P.trip_google_url(R, c, 3)
            if url:
                st.link_button("整趟在 Google 地圖開啟（近似路線）", url, use_container_width=True)
            st.dataframe(P.timeline(c).drop(columns=["Google地圖"]), hide_index=True, use_container_width=True)
            show_map(P.draw_itinerary(c, R["points"]), f"trip_map_{row['名次']}")
            with st.expander("各景點周邊的事故狀況（近 3 年）"):
                for nm in c["order"]:
                    xy = R["points"].get(nm)
                    if xy is None or nm.startswith(("午餐：", "晚餐：")):
                        continue
                    bl = hotspot.blurb(hot, xy[1], xy[0])
                    st.markdown(f"**{nm}**　{bl['text']}" + (f" _{bl['note']}_" if bl["note"] else ""))
                st.caption("來源：112–114 年台北市機車事故（第 1 當事人為機車），景點周圍 300 公尺。「全市平均」＝事故數按面積平均的圓。")
            if has_key() and any(s["type"] == "午餐" for s in c["steps"]):
                if st.button("推薦午餐附近餐廳（Google，會計費）", key=f"lunch_{row['名次']}"):
                    txt, df = P.lunch_suggestions(R, c)
                    st.write(txt)
                    if df is not None and len(df):
                        st.dataframe(df[["店名", "類別", "評分", "評論數", "距離(公尺)", "當天營業時間", "地圖連結"]], hide_index=True, use_container_width=True)
                    else:
                        st.info("附近找不到符合條件的餐廳。")
    st.caption("營業時間：目前使用預設值（尚未提供官方 hours.csv），實際請以官方公告為準。" if _hours_are_default() else "營業時間以官方公告為準。")


def _hours_are_default():
    try:
        h = get_planner().hours_tbl
        return "來源" in h and h["來源"].astype(str).str.startswith("預設值").any()
    except Exception:
        return False


# ═════════════════════════ 機車／腳踏車路線 ═════════════════════════
def render_route():
    st.markdown("#### 🛣️ 路線推薦")
    st.caption("輸入起點和終點，比較最快、最安全的路線。風險來自歷史機車事故，是相對指標，不是事故機率。")
    tab_m, tab_b = st.tabs(["🛵 機車", "🚲 腳踏車（YouBike）"])
    spots = get_planner().spots_tbl["name"].tolist()
    with tab_m:
        M = get_moto()
        with st.form("moto_form"):
            start = place_input("起點", "台北車站", "m_start", extra=_anchor_names() + spots)
            end = place_input("終點", "士林夜市", "m_end", extra=spots)
            depart = depart_input("m")
            c1, c2 = st.columns(2)
            w = c1.slider("安全 ←→ 速度", 0.0, 1.0, 0.5, 0.1, key="m_w")
            rain = rain_input("m")
            go = st.form_submit_button("找機車路線", use_container_width=True, type="primary")
        if go:
            with st.spinner("計算路線中…"):
                st.session_state["moto_R"] = M.plan_route(start, end, depart=depart, rain_prob=rain, w=w)
        r = st.session_state.get("moto_R")
        if r:
            if not r["ok"]:
                st.error(r["error"])
            else:
                for x in (r["start"], r["end"]):
                    for wm in x["warnings"]:
                        st.warning(wm)
                if r["weather"].get("ok"):
                    st.caption("🌤 " + format_weather(r["weather"]))
                for f in r["ctx"]["flags"]:
                    st.warning(f)
                tb = r["table"]
                best = tb.iloc[0]
                a, b, d = st.columns(3)
                a.metric("推薦路線", best["路線"])
                b.metric("騎乘時間", f"{best['騎乘分鐘']:.0f} 分")
                d.metric("風險指數", f"{best['風險指數']}", help="最快路線＝100；越低越安全")
                if "說明" in tb:
                    st.info(best["說明"])
                show_map(M.draw_routes(r["routes"], tb), "moto_map")
                for _, row in tb.iterrows():
                    lab = row["路線"]
                    with st.expander(f"{RISK_ICON.get(row.get('風險等級'), '')} {lab}｜{row['騎乘分鐘']:.0f} 分、{row['公里']} 公里、風險指數 {row['風險指數']}"):
                        if "說明" in row:
                            st.write(row["說明"])
                        st.write(f"需注意路口：{row['需注意路口']}")
                        st.text(r["guidance"][lab])
                        st.link_button("在 Google 地圖開啟（近似路線）", r["google_url"][lab]["mobile"], use_container_width=True)
                for n in r["notes"]:
                    st.caption("ℹ️ " + n)
    with tab_b:
        st.caption("第一次使用要載入腳踏車路網（約 1～2 分鐘），請稍候。風險來自機車事故資料，僅供參考。")
        with st.form("bike_form"):
            start = place_input("起點", "大安森林公園", "b_start", extra=_anchor_names() + spots)
            end = place_input("終點", "國立中正紀念堂", "b_end", extra=spots)
            depart = depart_input("b")
            rain = rain_input("b")
            go = st.form_submit_button("找腳踏車路線", use_container_width=True, type="primary")
        if go:
            try:
                B = get_bike()
            except Exception as e:                       # 例如缺少 data/台北市_自行車道-市區.csv
                st.error(f"腳踏車引擎載入失敗，暫時不能用：{e}")
                return
            with st.spinner("計算中…"):
                st.session_state["bike_R"] = B.plan_bike(start, end, depart=depart, rain_prob=rain)
        rb = st.session_state.get("bike_R")
        if rb:
            if not rb["ok"]:
                st.error(rb["error"])
            else:
                B = get_bike()
                for wm in rb["warnings"]:
                    st.warning(wm)
                st.write(f"🚲 借車：**{rb['borrow']['name']}** → 還車：**{rb['giveback']['name']}**")
                st.dataframe(rb["table"], use_container_width=True)
                s_from, s_to, origin, dest = rb["_objs"]
                show_map(B.draw_bike_map(rb["routes"], rb["table"], s_from, s_to, origin, dest, rb["weather"], datetime.now()), "bike_map")
                for name in rb["routes"]:
                    with st.expander(name):
                        st.text(rb["guidance"][name])
                        st.link_button("在 Google 地圖開啟（近似路線）", rb["google_url"][name]["mobile"], use_container_width=True)
                for n in rb["notes"]:
                    st.caption("ℹ️ " + n)
