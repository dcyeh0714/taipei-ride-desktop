"""
台北機車行程安全評估（Streamlit 網站）
執行：streamlit run app_user.py
最終版：整合團隊引擎 moto_engine / bike_engine / planner
"""
import os
import time as _time

# 雲端主機（Streamlit Cloud）預設是 UTC，要先設成台灣時間，不然「現在幾點」會差 8 小時
os.environ["TZ"] = "CST-8"          # 固定 UTC+8（台灣沒有日光節約時間）；Windows 本機沒有 tzset，本來就是台灣時間
if hasattr(_time, "tzset"):
    _time.tzset()

import html
import re
from datetime import time
from pathlib import Path
from urllib.parse import quote

import altair as alt
import folium
import numpy as np
import pandas as pd
import requests
import streamlit as st
from streamlit_folium import st_folium

import dining
import hotspot
import parking
import ui_engines
from route_engine import (DETOUR, Data, advice, all_plans, best_plans, departure_scan, evaluate_fixed, haversine_km, headline,
                          hhmm, slot_of, tradeoff_lines, SLOT_BOUNDS)

HERE = Path(__file__).parent


def show_chart(c):
    """新版 Streamlit 用 width='stretch'，舊版只認 use_container_width"""
    try:
        st.altair_chart(c, width='stretch')
    except TypeError:
        st.altair_chart(c, use_container_width=True)




st.set_page_config(page_title="台北機車行程安全評估", page_icon="🛵", layout="wide",
                   initial_sidebar_state="auto")

NAVY, TEAL = '#1f3a5f', '#2a9d8f'
LEVEL_COLOR = {'低': '#3a9d5d', '中': '#e8a33d', '高': '#d64545'}
ROLE_ICON = {'最安全': '🛡️', '平衡': '⚖️', '最快': '⚡', '最推薦': '⭐'}
SLOT_NAMES = [n for _, _, n in SLOT_BOUNDS]

st.markdown(f"""<style>
#MainMenu, footer {{visibility: hidden;}}
.block-container {{padding-top: 3.4rem; max-width: 1200px;}}
.hero {{background: linear-gradient(120deg, {NAVY} 0%, {TEAL} 100%); color: #fff; padding: 26px 32px;
        border-radius: 18px; margin-bottom: 14px;}}
.hero h1 {{margin: 0; font-size: 2rem; color: #fff; padding: 0;}}
.hero p {{margin: 8px 0 0; font-size: 1.02rem; opacity: .95;}}
.hero .chips span {{display: inline-block; background: rgba(255,255,255,.18); border-radius: 999px;
        padding: 4px 13px; margin: 12px 8px 0 0; font-size: .85rem;}}
.card {{border: 1px solid #e3e8ef; border-top: 6px solid {NAVY}; border-radius: 14px; padding: 16px 18px;
        background: #fff; color: #1f2937; min-height: 300px; box-shadow: 0 1px 4px rgba(31,58,95,.08);}}
.card.sel {{border-top-color: {TEAL}; box-shadow: 0 6px 18px rgba(42,157,143,.32);}}
.card .tag {{font-size: 1.15rem; font-weight: 800; color: {NAVY};}}
.card .stops {{margin: 8px 0 10px; line-height: 1.75; font-size: .95rem;}}
.card .nums {{display: flex; gap: 28px; margin: 6px 0 10px;}}
.card .big {{font-size: 1.9rem; font-weight: 800; color: {NAVY}; line-height: 1.1;}}
.card small {{color: #6b7280;}}
.pill {{display: inline-block; color: #fff; border-radius: 999px; padding: 3px 12px; font-weight: 700; font-size: .85rem;}}
.card .trade {{margin-top: 10px; color: #6b7280; font-size: .82rem; line-height: 1.5;}}
.tl-node {{display: flex; gap: 12px; align-items: flex-start;}}
.tl-dot {{width: 38px; height: 38px; border-radius: 50%; background: #eef3f8; display: flex; flex: none;
        align-items: center; justify-content: center; font-size: 19px;}}
.tl-title {{font-weight: 700; line-height: 1.25;}}
.tl-sub {{font-size: .82rem; color: #6b7280;}}
.tl-leg {{margin: 5px 0 5px 18px; padding: 5px 0 5px 22px; border-left: 5px solid; font-size: .88rem; color: #4b5563;}}
@media (max-width: 640px) {{
  .hero {{padding: 14px 18px; border-radius: 14px;}}
  .hero h1 {{font-size: 1.3rem;}}
  .hero p {{font-size: .86rem; margin-top: 4px;}}
  .hero .chips {{display: none;}}
  .rec .route {{font-size: 1.05rem;}}
  .rec .facts {{display: grid; grid-template-columns: repeat(3, auto); gap: 10px; justify-content: start;}}
  .rec .facts b {{font-size: 1.2rem;}}
}}
.rec {{border: 1px solid #e3e8ef; border-left: 8px solid {TEAL}; border-radius: 14px; padding: 16px 22px; background: #fff; color: #1f2937; margin: 6px 0 10px;}}
.rec .from {{font-size: .85rem; color: #6b7280;}}
.rec .route {{font-size: 1.2rem; font-weight: 700; line-height: 1.8; color: {NAVY};}}
.rec .facts {{display: flex; gap: 34px; flex-wrap: wrap; margin-top: 10px;}}
.rec .facts b {{font-size: 1.7rem; color: {NAVY};}}
.rec .facts small {{color: #6b7280;}}
.stat {{background: #f4f7fb; border-radius: 12px; padding: 10px 14px; text-align: center;}}
.stat b {{font-size: 1.35rem; color: {NAVY};}}
.stat div {{font-size: .78rem; color: #6b7280;}}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load():
    return Data.load(str(HERE))


SLOT_HOURS = {n: hi - lo for lo, hi, n in SLOT_BOUNDS}


@st.cache_data
def load_acc():
    a = pd.read_csv(HERE / 'accidents_114.csv.gz', encoding='utf-8-sig')
    a['路名'] = a['路名'].fillna('')
    a['夜間'] = (a['時'] >= 18) | (a['時'] < 6)          # 以發生時間概估（18~06 時）
    a['雨天'] = a['天候'].isin(['雨', '暴雨'])
    ex = a.assign(road=a['路名'].str.split('、')).explode('road')
    return a, ex[ex['road'] != '']


def history_panel(sub, base, name, key):
    n = len(sub)
    if n == 0:
        st.info(f"在資料中查不到「{name}」的事故（可能只是這裡沒有被記錄到）。")
        return
    dead, hurt = int(sub['死亡人數'].sum()), int(sub['受傷人數'].sum())
    types_all = sub['事故樣態'].value_counts()
    vague = types_all.index.str.startswith('其他') | (types_all.index == '不明') | types_all.index.str.contains('對照表未列')
    types = types_all[~vague]                      # 「其他」類是官方分類裡無法歸入具體型態的，不拿來當重點
    vague_pct = types_all[vague].sum() / n * 100
    per_hour = (sub.groupby('時段').size() / pd.Series(SLOT_HOURS)).dropna()
    top_slot = per_hour.idxmax()
    junc = (sub['路口'] == '路口').mean() * 100
    txt = f"**{name}**：114 年共 **{n} 起**事故（死亡 {dead} 人、受傷 {hurt} 人）。{junc:.0f}% 發生在路口"
    if len(types) > 0:
        txt += f"；有具體型態的事故中，最常見的是「{types.index[0]}」（{types.iloc[0] / n * 100:.0f}%）"
        if len(types) > 1:
            txt += f"、「{types.index[1]}」（{types.iloc[1] / n * 100:.0f}%）"
    txt += f"；以每小時計算，事故最集中在{top_slot}。"
    st.markdown(txt)
    if n < 10:
        st.caption("⚠️ 件數很少（不到 10 起），看個大概就好，不宜過度解讀。")

    cmp_cols = st.columns(3)
    for col, (label, series_sub, series_base) in zip(cmp_cols, [
            ("發生在夜間（18～06 時）", sub['夜間'], base['夜間']),
            ("下雨天", sub['雨天'], base['雨天']),
            ("發生在路口", sub['路口'] == '路口', base['路口'] == '路口')]):
        col.markdown(f'<div class="stat"><b>{series_sub.mean() * 100:.0f}%</b><div>{label}<br>全市平均 {series_base.mean() * 100:.0f}%</div></div>',
                     unsafe_allow_html=True)
    st.write("")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### 什麼時段最多（平均每小時）")
        tdf = pd.DataFrame({'slot': list(SLOT_HOURS), 'n': [int((sub['時段'] == k).sum()) for k in SLOT_HOURS]})
        tdf['rate'] = tdf['n'] / tdf['slot'].map(SLOT_HOURS)
        tdf['short'] = tdf['slot'].str.split('（').str[0]
        show_chart(alt.Chart(tdf).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color=NAVY).encode(
            x=alt.X('short:N', sort=None, title=None, axis=alt.Axis(labelAngle=0, labelOverlap=False)),
            y=alt.Y('rate:Q', title='平均每小時事故數'),
            tooltip=[alt.Tooltip('slot:N', title='時段'), alt.Tooltip('n:Q', title='事故數'),
                     alt.Tooltip('rate:Q', title='每小時', format='.2f')]).properties(height=240))
    with c2:
        st.markdown("##### 發生過哪些類型的事故")
        top = types.head(6).reset_index()
        top.columns = ['type', 'n']
        top['pct'] = top['n'] / n * 100
        if len(top) == 0:
            st.write("這個範圍內的事故都屬於「其他」類，沒有具體型態可看。")
        else:
          show_chart(alt.Chart(top).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color=TEAL).encode(
            y=alt.Y('type:N', sort=None, title=None), x=alt.X('n:Q', title='事故數'),
            tooltip=[alt.Tooltip('type:N', title='型態'), alt.Tooltip('n:Q', title='事故數'),
                     alt.Tooltip('pct:Q', title='占比 %', format='.0f')]).properties(height=240))
        st.caption(f"另有 {vague_pct:.0f}% 屬於官方分類中的「其他」類（無法歸入具體型態），未列在圖中。")

    mapped = sub[~sub['肇事原因'].str.contains('對照表未提供|不明')]
    unm = (1 - len(mapped) / n) * 100
    with st.expander(f"肇事原因（只列有對照表的；另有 {unm:.0f}% 的肇因碼對照表未提供，未列入）"):
        if len(mapped) == 0:
            st.write("這個範圍內的肇因碼都沒有對照表可以翻譯。")
        else:
            cc = mapped['肇事原因'].value_counts().head(6).reset_index()
            cc.columns = ['肇事原因', '件數']
            cc['占已對照 %'] = (cc['件數'] / len(mapped) * 100).round(0).astype(int)
            st.dataframe(cc, hide_index=True)

    st.markdown("##### 事故發生的位置")
    pts = sub.head(800)
    m5 = folium.Map(location=[pts['lat'].mean(), pts['lng'].mean()], zoom_start=15 if n < 300 else 14, tiles="OpenStreetMap")
    for _, r in pts.iterrows():
        fatal = r['死亡人數'] > 0
        folium.CircleMarker([r['lat'], r['lng']], radius=7 if fatal else 4, color='#fff', weight=1, fill=True,
                            fill_color='#d64545' if fatal else NAVY, fill_opacity=0.85,
                            tooltip=f"{int(r['月'])}/{int(r['日'])} {int(r['時']):02d}時｜{r['事故樣態']}｜死亡{r['死亡人數']}、受傷{r['受傷人數']}").add_to(m5)
    st_folium(m5, height=380, use_container_width=True, returned_objects=[], key=f"hist_map_{key}")
    st.caption("紅點＝有人死亡的事故，深藍點＝其他事故。" + (" 地圖只顯示前 800 筆。" if n > 800 else ""))

    with st.expander(f"事故明細（{n} 起，由近到遠）"):
        lst = sub.sort_values(['月', '日', '時'], ascending=False)
        st.dataframe(pd.DataFrame({
            "日期": lst['月'].astype(int).astype(str) + "/" + lst['日'].astype(int).astype(str),
            "時間": lst['時'].astype(int).map(lambda h: f"{h:02d}時"), "地點": lst['肇事地點'],
            "事故型態": lst['事故樣態'], "肇事原因": lst['肇事原因'], "天候": lst['天候'], "路面": lst['路面'],
            "死亡": lst['死亡人數'], "受傷": lst['受傷人數'], "第1當事人": lst['車種類別']}), hide_index=True)


@st.cache_data
def load_hot():
    return hotspot.load(str(HERE))


data = load()
acc, acc_ex = load_acc()
hot = load_hot()
_customs = st.session_state.get('custom_spots', [])          # 這次瀏覽自己搜尋加進來的景點（不寫回 csv）
if _customs:
    data = data.with_custom(_customs, pd.concat([hotspot.risk_rows(hot, c['id'], c['name'], c['lat'], c['lng'], data.meta, data.q1, data.q2)
                                                for c in _customs], ignore_index=True))
places = data.places
starts = places[places['kind'] == '出發點']
spots = places[places['kind'] == '景點']
nm = lambda i: places.loc[i, 'name']
em = lambda i: (places.loc[i].get('emoji') if isinstance(places.loc[i].get('emoji'), str) else '📍')
esc = html.escape
H = lambda *parts: ''.join(parts)          # 組 HTML 時不能有縮排或空行，否則 Markdown 會當成程式碼區塊





# ───────── 版頭 ─────────
st.markdown(H(
    '<div class="hero"><h1>🛵 台北機車行程安全評估</h1>',
    '<p>外縣市朋友來台北玩、租機車跑景點？出發前花 30 秒，看看哪個順序比較順、比較安全。</p>',
    '<div class="chips"><span>👥 給外縣市旅客</span><span>🛡️ 事故資料驅動</span>',
    f'<span>📊 112–114 年 {len(hot):,} 起機車事故（第 1 當事人）</span><span>📍 {len(spots)} 個景點</span></div></div>'),
    unsafe_allow_html=True)

# ═════════════════════════ 首頁「行程建議」：一個問題、一個答案 ═════════════════════════
LIGHT = {'低': '🟢', '中': '🟡', '高': '🔴'}
REC_LABEL = {'最推薦': '⭐ 這樣走就好', '平衡': '⚖️ 建議', '最安全': '🛡️ 更安全', '最快': '⚡ 更快'}








def pid_of(name):
    m = places.index[places['name'] == name]
    return m[0] if len(m) else None


venues = places[places['kind'] == '場館']







# ═════════════════════════ 分頁一：行程評估 ═════════════════════════

# ═════════════════════════ 活動日行程 ═════════════════════════

# ═════════════════════════ 事故查詢 ═════════════════════════
def page_hist():
    st.markdown("#### 🔎 這條路、這個地方，之前發生過什麼事故？")
    st.caption("輸入路名，或選一個地點看周邊 500 公尺。資料是台北市 114 年的死傷交通事故。")
    h1, h2 = st.columns(2)
    scope = h1.radio("事故範圍", ["機車為第 1 當事人", "所有車種"], horizontal=True, key='h_scope')
    mode = h2.radio("怎麼查", ["依路名／路段", "依地點周邊 500 公尺"], horizontal=True, key='h_mode')
    base = acc if scope == "所有車種" else acc[acc['車種類別'] == '機車']
    ex_base = acc_ex[acc_ex.index.isin(base.index)]

    if mode == "依路名／路段":
        counts = ex_base['road'].value_counts()
        sel = st.selectbox("輸入或選擇路名（可直接打字搜尋）", list(counts.index), key='h_road',
                           format_func=lambda r: f"{r}（{counts[r]} 起）")
        sub = base.loc[ex_base.index[ex_base['road'] == sel].unique()]
        dists = sorted(d for d in sub['行政區'].unique() if d)
        if len(dists) > 1:
            pick = st.multiselect("這條路跨越多個行政區，可只看其中幾區", dists, default=dists, key='h_dist')
            sub = sub[sub['行政區'].isin(pick)] if pick else sub
        rank = list(counts.index).index(sel) + 1
        st.caption(f"在 {len(counts)} 條有事故的路段中，件數排第 {rank}。路口事故會同時算進相交的兩條路。")
        history_panel(sub, base, sel, "road")
    else:
        pid = st.selectbox("選擇地點", list(places.index), key='h_place', format_func=lambda i: f"{em(i)} {nm(i)}")
        c0 = places.loc[pid]
        info = [x for x in (c0.get('category'), c0.get('tags')) if isinstance(x, str) and x]
        with st.container(border=True):
            st.markdown(f"{em(pid)} **{nm(pid)}**" + ("｜" + "｜".join(info) if info else ""))
            pk = c0.get('parking')
            if isinstance(pk, str) and pk:
                st.markdown(f"🅿️ **鄰近停車場**：{pk}")
            else:
                st.caption("🅿️ 觀光署資料中沒有這個地點的鄰近停車場資訊（目前只有少數景點有）。")
            if isinstance(c0.get('link'), str) and c0.get('link'):
                st.markdown(f"[觀光署介紹頁]({c0['link']})")
        dx = (base['lng'] - c0.lng) * 111 * np.cos(np.radians(c0.lat))
        dy = (base['lat'] - c0.lat) * 111
        sub = base[np.hypot(dx, dy) <= 0.5]
        history_panel(sub, base, f"{nm(pid)} 周邊 500 公尺", "place")

    st.caption("**看這些資料時請注意**：① 114 年資料每起事故只記錄第 1 當事人。選「機車」代表機車是第 1 當事人，"
               "機車被撞、但不是第 1 當事人的事故不在內；選「所有車種」可看全部，但不一定涉及機車。"
               "② 只有造成人員死傷的事故，沒有純財損。③ 事故件數不等於危險程度，我們沒有車流量。"
               "④ 路名是從地址文字辨識出來的，少數可能有誤。")

# ═════════════════════════ 分頁二：景點風險地圖 ═════════════════════════
SPOT_R_M = 300          # 景點周邊範圍（和手機版 /spots/risk 相同）


def spot_level(n, ratio):
    """和手機版相同：少於 10 起標「資料少」；對全市平均 ≥1.6 倍為高、≥1.0 為中。"""
    return "資料少" if n < hotspot.MIN_N else ("高" if ratio >= 1.6 else ("中" if ratio >= 1.0 else "低"))


@st.cache_data
def spot_risk_table(slot, pts):
    """每個景點周邊 300 公尺的事故數與「對全市平均的倍數」。資料：112–114 年、機車為第 1 當事人（moto_3yr）。"""
    d = hot if slot == "全天" else hot[hot['時段'] == slot]
    rows = []
    for pid, name, lat, lng in pts:
        b = hotspot.blurb(d, lat, lng, SPOT_R_M)
        ratio = float(b['ratio']) if b['ratio'] == b['ratio'] else 0.0
        rows.append(dict(id=pid, name=name, lat=lat, lng=lng, n=b['n'], ratio=round(ratio, 2),
                         level=spot_level(b['n'], ratio), types='、'.join(b.get('types') or []) or '—'))
    return pd.DataFrame(rows).set_index('id')


def spot_points():
    s = places[places['kind'] == '景點']
    return tuple((pid, r['name'], float(r['lat']), float(r['lng'])) for pid, r in s.iterrows())


def page_map():
    dep = st.session_state.get('depart', time(10, 0))
    opts = ["全天"] + SLOT_NAMES
    slot = st.selectbox("選擇時段", opts, index=0, key='slot_sel',
                        help=f"預設看全天。出發時間 {dep.strftime('%H:%M')} 屬於「{slot_of(dep.hour * 60 + dep.minute)}」。")
    rk = spot_risk_table(slot, spot_points())
    mc, rc = st.columns([3, 2])
    with mc:
        m2 = folium.Map(location=[25.055, 121.54], zoom_start=11, tiles="OpenStreetMap")
        for pid, r in rk.iterrows():
            folium.CircleMarker([r.lat, r.lng], radius=6 + min(r['ratio'], 4) * 4, color='#fff', weight=1.5,
                                fill=True, fill_color=LEVEL_COLOR.get(r.level, '#9aa5b1'), fill_opacity=0.8,
                                tooltip=f"{em(pid)} {r['name']}｜周邊 {r.n} 起｜全市平均的 {r.ratio:.1f} 倍｜{r.level}｜{r.types}").add_to(m2)
        st_folium(m2, height=480, use_container_width=True, returned_objects=[])
        st.caption(f"圓越大、越紅＝景點周邊 {SPOT_R_M} 公尺的機車事故比全市平均越多（灰色＝不到 10 起，資料少）。"
                   "資料：112–114 年台北市機車事故（第 1 當事人為機車），和手機版、熱力圖同一份。")
    with rc:
        rk2 = rk[rk['level'] != '資料少'].reset_index().sort_values('ratio', ascending=False).head(20)
        bar = alt.Chart(rk2).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
            y=alt.Y('name:N', sort=None, title=None),
            x=alt.X('ratio:Q', title='對全市平均的倍數'),
            color=alt.Color('level:N', legend=None, scale=alt.Scale(domain=['低', '中', '高'],
                            range=[LEVEL_COLOR['低'], LEVEL_COLOR['中'], LEVEL_COLOR['高']])),
            tooltip=[alt.Tooltip('name:N', title='地點'), alt.Tooltip('n:Q', title='周邊事故數'),
                     alt.Tooltip('ratio:Q', title='倍數', format='.1f')],
        ).properties(height=480)
        show_chart(bar)
        st.caption(f"右圖只列倍數最高的 20 個景點（共 {len(rk)} 個）。事故多不一定代表地點危險，也可能是車流量大。"
                   "這張圖是直接數事故，路線和行程的風險則來自風險模型。")

# ═════════════════════════ 分頁三：資料與方法 ═════════════════════════


# ═════════════════════════ 其他頁面：停車、商家、事故資訊、API 等 ═════════════════════════
def gmaps(q):
    return "https://www.google.com/maps/search/?api=1&query=" + quote(q)


def gnews(q):
    return "https://news.google.com/search?q=" + quote(q) + "&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"


@st.cache_data
def load_poi():
    p = pd.read_csv(HERE / 'taipei_poi.csv', encoding='utf-8')
    return p[p['name'].notna() & (p['name'].astype(str).str.strip() != '')].reset_index(drop=True)


PLACE_IDS = list(spots.sort_values('views', ascending=False).index) + list(venues.index) + list(starts.index)
pfmt = lambda i: f"{em(i)} {nm(i)}"


def stat_cards(items):
    for col, (num, lab) in zip(st.columns(len(items)), items):
        col.markdown(f'<div class="stat"><b>{num}</b><div>{lab}</div></div>', unsafe_allow_html=True)


def hbar(df, y, x, color, title_x, height=300):
    show_chart(alt.Chart(df).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color=color).encode(
        y=alt.Y(f'{y}:N', sort=None, title=None), x=alt.X(f'{x}:Q', title=title_x),
        tooltip=[alt.Tooltip(f'{y}:N'), alt.Tooltip(f'{x}:Q')]).properties(height=height))


def meters_from(df, lat_col, lng_col, c):
    dx = (df[lng_col] - c.lng) * 111000 * np.cos(np.radians(c.lat))
    dy = (df[lat_col] - c.lat) * 111000
    return np.hypot(dx, dy)


def page_overview():
    st.markdown("#### 📊 總覽")
    st.caption("114 年臺北市死傷交通事故中，第 1 當事人為機車的事故。")
    mt = acc[acc['車種類別'] == '機車']
    stat_cards([(f"{len(mt):,}", "起機車事故"), (f"{int(mt['死亡人數'].sum())}", "人死亡"),
                (f"{int(mt['受傷人數'].sum()):,}", "人受傷"), (f"{(mt['路口'] == '路口').mean() * 100:.0f}%", "發生在路口")])
    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### 事故最多的路段（前 10）")
        top = acc_ex[acc_ex.index.isin(mt.index)]['road'].value_counts().head(10).reset_index()
        top.columns = ['路段', '事故數']
        hbar(top, '路段', '事故數', NAVY, '事故數')
    with c2:
        st.markdown("##### 周邊事故最多的景點（前 10）")
        t = spot_risk_table("全天", spot_points()).sort_values('n', ascending=False).head(10)[['name', 'n']]
        t.columns = ['景點', '周邊事故數']
        hbar(t, '景點', '周邊事故數', TEAL, f'周邊 {SPOT_R_M} 公尺事故數（112–114 年）')
    with st.container(border=True):
        st.markdown("##### 我們從資料裡檢驗出的三件事")
        st.markdown(
            "- **事故多的地方，隔年還是多。** 用 112–113 年預測 114 年：路名層級的相關約 0.93，景點層級約 0.98。\n"
            "- **各地點「特有」的時段差異，隔年幾乎沒有延續**（相關約 0.07）。所以我們以地點整體風險為主，時段只當粗略參考。\n"
            "- **下雨天，每天的機車事故件數反而比晴天少**（112–114 年合計約 0.9 倍，各年 0.85～0.96）。推測是騎的人變少，不代表下雨比較安全。")
        st.caption("檢驗方法與程式見 backtest_hotspot_persistence.py。相關是等級相關（Spearman），不代表因果。")


def parse_parking(txt):
    return [(m.group(1).strip(), int(m.group(2))) for m in re.finditer(r'([^；(]+?)\(直線距離(\d+)公尺\)', str(txt))]


@st.cache_data(ttl=30, show_spinner=False)
def parking_lookup(lat, lng, radius_m, moto_only):
    return parking.nearby(lat, lng, radius_m, 8, moto_only)


def _parking_tourism(pid):
    """連不到北市停車資料時的備援：觀光署景點資料裡的鄰近停車場（只有少數景點有）"""
    rows = parse_parking(places.loc[pid].get('parking'))
    if rows:
        st.dataframe(pd.DataFrame([{"停車場": n, "直線距離(公尺)": d, "步行約(分)": round(d / 80), "地圖": gmaps(n)} for n, d in rows]),
                     hide_index=True, column_config={"地圖": st.column_config.LinkColumn("查看", display_text="Google 地圖")})
    else:
        st.info("觀光署資料裡也沒有這個地點的鄰近停車場。")
    st.link_button(f"🔎 在 Google 地圖找「{nm(pid)}」附近的機車停車", gmaps(f"{nm(pid)} 附近 機車停車"))


def page_parking():
    st.markdown("#### 🅿️ 停車推薦")
    st.caption("選目的地，列出周邊可以停機車的停車場，有空位的排前面。資料是臺北市停車場開放資料（北市好停車用的那份）。")
    pid = st.selectbox("目的地", PLACE_IDS, format_func=pfmt, key='p_place')
    c1, c2 = st.columns([2, 1])
    radius = c1.select_slider("找多遠的停車場", options=[300, 500, 800, 1200], value=500, key='p_radius',
                              format_func=lambda m: f"{m} 公尺（約 {m / 80:.0f} 分鐘）")
    moto_only = c2.checkbox("只列有機車格位的", value=True, key='p_moto')
    c = places.loc[pid]
    try:
        res = parking_lookup(float(c.lat), float(c.lng), radius, moto_only)
    except parking.ParkingUnavailable as e:
        st.warning("目前連不到臺北市的停車資料，先改用觀光署的景點資料（只有少數景點有）。要看有沒有空位，請在有網路的電腦上開啟。")
        with st.expander("詳細原因與解法"):
            st.write(f"{e}")
            st.markdown("- 現場可能沒有網路時，可以先在有網路的電腦執行 `fetch_parking_snapshot.py`，存一份離線快照（空位不是即時的）。\n"
                        "- 欄位對不對，可以執行 `python check_parking_feed.py` 檢查。")
        _parking_tourism(pid)
        return
    src = {'live': '即時資料', 'stale': '暫時連不上，用先前抓到的資料（可能不是最新）', 'snapshot': '離線快照（不是即時，空位僅供參考）',
           'live-static-only': '只有停車場基本資料，沒有即時空位',
           'feed-stale': '⚠️ 市府的空位資料很久沒更新，空位數不是即時的，僅供參考'}.get(res['source'], str(res['source']))
    st.caption(f"資料狀態：{src}　更新時間：{res.get('updated') or '不明'}")
    if not res['items']:
        st.info("這個範圍內沒有符合的停車場，可以放大範圍，或取消「只列有機車格位的」。")
        _parking_tourism(pid)
        return
    st.dataframe(pd.DataFrame([{"停車場": i['name'], "距離(公尺)": i['distance_m'], "步行約(分)": i['walk_min'],
                                "機車空位／總格位": (f"{i['available_motor']} / {i['total_motor']}" if i['available_motor'] is not None else f"— / {i['total_motor']}"),
                                "狀態": i['availability'], "費率": i['fee_note'] or "—",
                                "地圖": gmaps(f"{i['name']} {i['lat']},{i['lng']}")} for i in res['items']]),
                 hide_index=True, column_config={"地圖": st.column_config.LinkColumn("查看", display_text="Google 地圖")})
    st.caption(f"共找到 {res['total_found']} 個，列出前 {len(res['items'])} 個。排序：有空位的優先，其次是沒有即時資料的，已滿的排最後；同一類再依距離由近到遠。")
    st.caption("只收錄登記在停管處的停車場，**不含路邊停車格**；是否真的能停機車、實際費率請以現場公告為準。步行時間用直線距離、每分鐘 80 公尺估算。")


def _food_nearby():
    poi = load_poi()
    pid = st.selectbox("選擇地點", PLACE_IDS, format_func=pfmt, key='f_place')
    c = places.loc[pid]
    r1, r2 = st.columns([1, 2])
    radius = r1.select_slider("步行範圍", options=[200, 300, 400, 600], value=400, key='f_radius',
                              format_func=lambda m: f"{m} 公尺（約 {m / 80:.0f} 分鐘）")
    cats = r2.multiselect("顯示哪些類別", ['餐飲', '便利商店／超市', '購物商場'], default=['餐飲'], key='f_cats', placeholder="選擇類別")
    poi = poi.assign(dist=meters_from(poi, 'latitude', 'longitude', c))
    near = poi[poi['dist'] <= radius]
    stat_cards([(f"{(near['category'] == k).sum()}", f"家{k}") for k in ['餐飲', '便利商店／超市', '購物商場']])
    st.write("")
    show = near[near['category'].isin(cats)].sort_values('dist')
    if show.empty:
        st.info("這個範圍內，資料裡沒有符合的商家（可能只是 OpenStreetMap 沒有收錄）。可以放大範圍，或到 Google 地圖查詢。")
    else:
        tbl = pd.DataFrame({"名稱": show['name'], "類別": show['category'], "距離(公尺)": show['dist'].round().astype(int),
                            "步行約(分)": (show['dist'] / 80).round().astype(int),
                            "地圖": [gmaps(f"{n} {la},{lo}") for n, la, lo in zip(show['name'], show['latitude'], show['longitude'])]})
        st.dataframe(tbl.head(30), hide_index=True, column_config={"地圖": st.column_config.LinkColumn("評價／營業時間", display_text="Google 地圖")})
        st.caption(f"共 {len(show)} 家，列出最近的 30 家。")
        m6 = folium.Map(location=[c.lat, c.lng], zoom_start=16, tiles="OpenStreetMap")
        folium.Marker([c.lat, c.lng], tooltip=nm(pid), icon=folium.Icon(color='darkblue')).add_to(m6)
        for _, r in show.head(40).iterrows():
            folium.CircleMarker([r['latitude'], r['longitude']], radius=5, color='#fff', weight=1, fill=True,
                                fill_color=TEAL, fill_opacity=0.9, tooltip=f"{r['name']}（{int(r['dist'])} 公尺）").add_to(m6)
        st_folium(m6, height=340, use_container_width=True, returned_objects=[], key="food_map")
    st.caption("商家資料來自 OpenStreetMap：**沒有評價、營業時間、價格**，部分「餐飲」其實不是餐廳，某些地區收錄也不完整。"
               "評價與營業時間請點「Google 地圖」查看。步行時間用直線距離、每分鐘 80 公尺估算。")


def _food_along():
    st.caption("選起點和想去的地方，列出每一段路「順路」的店（離沿著道路的路線不遠）。地圖上的路線是機車路網上的最短路線，實際怎麼騎請看「路線推薦」。")
    st.session_state.setdefault('d_start', pid_of('台北車站') or PLACE_IDS[0])
    st.session_state.setdefault('d_stops', [x for x in (pid_of('微風信義'), pid_of('台北小巨蛋')) if x])
    c1, c2 = st.columns([1, 2])
    start = c1.selectbox("起點", PLACE_IDS, format_func=pfmt, key='d_start')
    stops = c2.multiselect("想去的地方（1～3 個，依序）", PLACE_IDS, format_func=pfmt, max_selections=3, key='d_stops', placeholder="選擇地點")
    c3, c4 = st.columns(2)
    kind_label = c3.radio("想找", ["吃飯", "下午茶"], horizontal=True, key='d_kind')
    corridor = c4.select_slider("離路線多遠算順路", options=[100, 150, 200, 300], value=150, key='d_corridor', format_func=lambda m: f"{m} 公尺")
    if not stops:
        st.info("請至少選一個想去的地方。")
        return
    kind = 'tea' if kind_label == "下午茶" else 'meal'
    ids = [start] + stops
    pts, shops, lines = [data.place(i) for i in ids], [], []
    for a_id, b_id in zip(ids[:-1], ids[1:]):
        if a_id == b_id:
            st.info(f"「{nm(a_id)}」連著出現兩次，這一段略過。")
            continue
        A, B = data.place(a_id), data.place(b_id)
        try:
            coords, km = ui_engines.road_path(A, B)
            items, n_match = dining.along_path(coords, kind, corridor, 6)
            dist_txt = f"沿道路約 {km:.1f} 公里"
        except Exception:                                   # 路網找不到路時，退回直線估算
            coords = [(A['lat'], A['lng']), (B['lat'], B['lng'])]
            items, n_match = dining.along_leg(A, B, kind, corridor, 6)
            dist_txt = f"約 {float(haversine_km(A, B)) * DETOUR:.1f} 公里（直線估算）"
        lines.append(coords)
        st.markdown(f"**{nm(a_id)} → {nm(b_id)}**　{dist_txt}")
        if not items:
            st.info("這一段在範圍內沒有符合的店（可能只是 OpenStreetMap 沒有收錄）。可以放大「離路線多遠」。")
            continue
        shops += items
        st.dataframe(pd.DataFrame([{"店名": x['name'], "離路線(公尺)": x['off_route_m'], "在這段路的位置": f"{x['along_pct']}%",
                                    "地圖": gmaps(f"{x['name']} {x['lat']},{x['lng']}")} for x in items]),
                     hide_index=True, column_config={"地圖": st.column_config.LinkColumn("評價／營業時間", display_text="Google 地圖")})
    mp = folium.Map(location=[sum(p['lat'] for p in pts) / len(pts), sum(p['lng'] for p in pts) / len(pts)], zoom_start=13, tiles="OpenStreetMap")
    for coords in lines:
        folium.PolyLine(coords, color=NAVY, weight=4, opacity=0.75).add_to(mp)
    for i, (pid_, p) in enumerate(zip(ids, pts)):
        folium.Marker([p['lat'], p['lng']], tooltip=nm(pid_), icon=folium.DivIcon(html=(
            f'<div style="background:{NAVY};color:#fff;border-radius:50%;width:24px;height:24px;line-height:24px;text-align:center;'
            f'font-weight:700;border:2px solid #fff">{"起" if i == 0 else i}</div>'), icon_size=(24, 24), icon_anchor=(12, 12))).add_to(mp)
    for x in shops:
        folium.CircleMarker([x['lat'], x['lng']], radius=6, color='#fff', weight=1, fill=True, fill_color=TEAL, fill_opacity=0.9,
                            tooltip=f"{x['name']}（離路線 {x['off_route_m']} 公尺）").add_to(mp)
    mp.fit_bounds([[min(p['lat'] for p in pts) - 0.003, min(p['lng'] for p in pts) - 0.003], [max(p['lat'] for p in pts) + 0.003, max(p['lng'] for p in pts) + 0.003]])
    st_folium(mp, height=380, use_container_width=True, returned_objects=[], key="dining_map")
    st.caption("店家資料來自 OpenStreetMap：**沒有評價、營業時間、價格**；排序只依離路線的距離，不代表好吃或推薦。"
               "「下午茶」是用店名關鍵字（咖啡、茶、甜點等）推測的，可能不準。評價與營業時間請點「Google 地圖」查看。")


def page_food():
    st.markdown("#### 🍜 餐廳與下午茶推薦")
    t1, t2 = st.tabs(["順路推薦", "地點周邊商家"])
    with t1:
        _food_along()
    with t2:
        _food_nearby()


def page_news():
    st.markdown("#### 📰 事故資訊")
    st.info("目前**還沒有串接新聞資料**。這一頁提供兩件事：官方事故紀錄中最近發生的事件，以及一鍵到 Google 新聞搜尋該地點的相關報導。")
    pid = st.selectbox("選擇地點", PLACE_IDS, format_func=pfmt, key='n_place')
    c = places.loc[pid]
    l, r = st.columns([3, 2])
    with l:
        st.markdown("##### 最近的官方事故紀錄（周邊 500 公尺）")
        scope = st.radio("範圍", ["機車為第 1 當事人", "所有車種"], horizontal=True, key='n_scope')
        base = acc if scope == "所有車種" else acc[acc['車種類別'] == '機車']
        near = base[meters_from(base, 'lat', 'lng', c) <= 500].sort_values(['月', '日', '時'], ascending=False).head(8)
        if near.empty:
            st.write("這個範圍在 114 年的資料中沒有事故紀錄。")
        for _, x in near.iterrows():
            st.markdown(f"- **{int(x['月'])}/{int(x['日'])} {int(x['時']):02d} 時**｜{x['事故樣態']}｜死亡 {x['死亡人數']}、受傷 {x['受傷人數']}｜{x['肇事地點']}")
    with r:
        st.markdown("##### 新聞搜尋（外部連結）")
        for q in [f"{nm(pid)} 車禍", f"{nm(pid)} 機車 事故"]:
            st.link_button(f"🔎 {q}", gnews(q))
    with st.expander("之後要怎麼做成真正的新聞頁？"):
        st.markdown("- 用新聞網站的 RSS 或新聞 API 定期抓取標題、連結、時間。\n- 從標題或內文辨識地名，對應到我們的地點與路名。\n"
                    "- **著作權**：只存標題與連結並導回原站，不轉載內文。\n- 新聞多半只報重大事故，不能拿來當風險指標，只能當背景資訊。")



ROUTE_COLOR = {'最快': '#d64545', '平衡': '#e8a33d', '最安全': '#3a9d5d'}




def page_heat():
    st.markdown("#### 🔥 事故熱力圖")
    st.caption("112–114 年台北市機車事故（第 1 當事人為機車）共 3.5 萬起。顏色越紅，事故越密集。")
    yrs = sorted(hot['年度'].unique())
    c1, c2, c3, c4 = st.columns(4)
    sel_y = c1.multiselect("年度", yrs, default=yrs, key='h_years')
    sel_s = c2.multiselect("時段", hotspot.SLOT_ORDER, default=[], key='h_slots', placeholder="全部時段",
                           format_func=lambda x: x.split('（')[0] + '（' + x.split('（')[1])
    wk = c3.radio("平日／假日", ["全部", "平日", "假日"], horizontal=True, key='h_wk')
    rn = c4.radio("天氣", ["全部", "晴／陰", "雨天"], horizontal=True, key='h_rain')
    types = list(hot['樣態'].value_counts().head(8).index)
    sel_t = st.multiselect("事故樣態（不選＝全部）", types, key='h_types')
    sub = hotspot.filtered(hot, years=sel_y, slots=sel_s, weekend={'全部': None, '平日': 0, '假日': 1}[wk],
                           rain={'全部': None, '晴／陰': 0, '雨天': 1}[rn], types=sel_t)
    st.markdown(f"符合條件：**{len(sub):,}** 起")
    if sub.empty:
        st.info("這個組合沒有事故資料，請放寬條件。")
        return
    from folium.plugins import HeatMap
    m = folium.Map(location=[25.05, 121.54], zoom_start=12, tiles="CartoDB positron")
    pts = hotspot.heat_points(sub)
    mx = max(p[2] for p in pts)
    HeatMap(pts, radius=14, blur=18, min_opacity=0.25, max_val=mx, gradient={0.3: '#2a9d8f', 0.6: '#e8a33d', 0.85: '#d64545', 1.0: '#7a1010'}).add_to(m)
    ts = hotspot.top_spots(sub, 10)
    for r in ts.itertuples():
        folium.CircleMarker([r.lat, r.lng], radius=6, color='#1f3a5f', weight=2, fill=True, fill_color='#fff', fill_opacity=.9,
                            tooltip=f"第 {r.排名} 名：{r.最常見路段}（{r.事故數} 起）").add_to(m)
    st_folium(m, height=520, use_container_width=True, returned_objects=[], key="heat_map")
    st.caption("白底藍框圓點＝事故最多的前 10 處（約 200 公尺範圍）。")
    st.markdown("##### 事故最多的 10 處")
    st.dataframe(ts[['排名', '最常見路段', '事故數', '最常見樣態', '死亡', '受傷']], hide_index=True, use_container_width=True)
    st.markdown("##### 查某個地點周邊")
    pid = st.selectbox("選一個景點或車站", PLACE_IDS, format_func=lambda i: f"{em(i)} {nm(i)}", key='h_place')
    b = hotspot.blurb(hot, places.loc[pid, 'lat'], places.loc[pid, 'lng'])
    st.markdown(b['text'] + (f" _{b['note']}_" if b['note'] else ""))
    if b['per_year']:
        st.caption("各年事故數：" + "、".join(f"{y} 年 {c} 起" for y, c in b['per_year'].items()))
    st.caption("這裡只是數事故，不是預測；事故多不一定代表這個地點本身危險，也可能是車流量大。")



def page_trip():
    ui_engines.render_trip()


def page_route():
    ui_engines.render_route()


def page_api():
    st.markdown("#### 🔌 API")
    st.caption("同一套引擎也能用 API 提供給手機版或其他程式（FastAPI，檔案 api.py）。啟動：`uvicorn api:app --port 8000`，文件在 /docs。")
    st.table(pd.DataFrame([
        ["GET", "/health", "狀態、哪些引擎已載入、有沒有 Google 金鑰"],
        ["GET", "/spots", "景點清單（含停留時間、室內外）"],
        ["GET", "/places/search?q=", "起訖點名稱解析"],
        ["GET", "/weather", "天氣與降雨機率"],
        ["POST", "/route/moto", "機車路線：最快／最安全、風險指數、需注意路口、Google 連結"],
        ["POST", "/route/bike", "腳踏車：借還車站與路線"],
        ["GET", "/youbike", "YouBike 站點"],
        ["POST", "/trip", "排行程（最多 6 個景點），回傳各方案時間軸與路線"],
        ["GET/POST", "/spot/search、/spot/custom", "Google 搜尋景點並加入（需金鑰）"],
        ["POST", "/food/nearby", "附近餐廳（需金鑰、有每月上限）"],
        ["GET", "/risk/around、/heatmap", "周邊事故狀況、熱力圖點位"],
    ], columns=["方法", "路徑", "功能"]), )
    st.caption("需要 Google 的端點沒有設定 GOOGLE_API_KEY 時回傳 503；有流量限制（預設每分鐘 20 次）。")


def page_info():
    st.markdown("#### 📖 資料與方法")
    st.markdown("""
**風險怎麼算**：把路段與路口分成 28 種情境（時段、天氣等），用 112–114 年台北市事故資料算出每段路的風險，再轉成百分位。**風險指數**＝以最快路線為 100 的相對值，越低越安全，不是事故機率。

**路線**：機車用路段＋路口風險加上尖峰係數、禁行道路；危險路口會標示等級和轉彎提示。腳踏車用同一套風險，並配合自行車道和 YouBike 站點。

**Google 地圖連結**是用 2～3 個經過點拉出的近似路線，不一定和系統算出的完全相同。

**行程**：比較所有景點順序，考慮營業時間、午餐、天氣，最多 6 個景點。

**限制**：事故多不一定代表地點危險（也可能是車流大）；天氣預報查不到時當作不下雨；景點營業時間依 hours.csv，未提供時為預設值。

**資料來源**：警政署／台北市交通事故資料（112–114 年）、Open-Meteo 天氣、YouBike 站點、台北市自行車道、Google Places（自訂景點與餐廳，需金鑰）。
""")


PAGES = {"🧭 行程規劃": page_trip, "🛣️ 路線推薦": page_route, "🔎 事故查詢": page_hist,
         "🗺️ 風險地圖": page_map, "🔥 事故熱力圖": page_heat, "🅿️ 停車推薦": page_parking, "🍜 餐廳與下午茶": page_food, "📰 事故資訊": page_news,
         "📊 資料總覽": page_overview, "🔌 API 與整合": page_api, "📖 資料與方法": page_info}
with st.sidebar:
    st.markdown("### 🛵 台北機車風險平台")
    st.caption("112–114 年資料｜最終整合版")
    page = st.radio("功能選單", list(PAGES), key='page', label_visibility="collapsed")
    st.divider()
    st.caption("停車、新聞等資料尚未完整，各頁會標示資料來源與限制。")
PAGES[page]()
