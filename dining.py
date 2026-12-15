"""
順路可停靠的餐廳／下午茶
資料：OpenStreetMap 商家（taipei_poi.csv）。沒有評價、營業時間、價格。
「順路」＝離「沿道路的路線」不遠（along_path，電腦版使用）；along_leg 是舊的直線估算，保留備用。
「下午茶」是用店名關鍵字推測（咖啡、茶、甜點…），可能不準。
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

TEA_RE = re.compile(r'咖啡|coffee|cafe|café|茶|甜|蛋糕|烘焙|bakery|冰|dessert|鬆餅|布丁|可麗餅|拿鐵|latte|starbucks|星巴克|路易莎|louisa|85度|麵包', re.I)
_poi = None


def poi():
    global _poi
    if _poi is None:
        p = pd.read_csv(Path(__file__).parent / 'taipei_poi.csv', encoding='utf-8')
        p = p[(p['category'] == '餐飲') & p['name'].notna() & (p['name'].astype(str).str.strip() != '')].copy()
        p['is_tea'] = p['name'].astype(str).map(lambda n: bool(TEA_RE.search(n)))
        _poi = p.drop_duplicates(['name', 'latitude', 'longitude']).reset_index(drop=True)
    return _poi


def along_path(coords, kind='meal', corridor_m=150, limit=6):
    """coords 為沿著道路的路線點 [(lat, lng), ...]。回傳離這條路線不超過 corridor_m 的店，
    依離路線距離取前 limit 家，再依沿路位置排序（along_pct = 在這段路的第幾 %）。"""
    p = poi()
    p = p[p['is_tea']] if kind == 'tea' else p[~p['is_tea']]
    c = np.asarray(coords, dtype=float)
    if len(c) < 2:
        return [], 0
    pad = corridor_m / 100000 * 1.5                       # 先用外框篩掉太遠的店，加快計算
    p = p[(p['latitude'] >= c[:, 0].min() - pad) & (p['latitude'] <= c[:, 0].max() + pad) &
          (p['longitude'] >= c[:, 1].min() - pad) & (p['longitude'] <= c[:, 1].max() + pad)]
    if p.empty:
        return [], 0
    lat0 = c[:, 0].mean()
    kx, ky = 111320 * np.cos(np.radians(lat0)), 110540
    X, Y = c[:, 1] * kx, c[:, 0] * ky
    px, py = p['longitude'].values * kx, p['latitude'].values * ky
    seg_len = np.hypot(np.diff(X), np.diff(Y))
    cum = np.concatenate([[0], np.cumsum(seg_len)])
    total = cum[-1] or 1.0
    best_d = np.full(len(p), np.inf)
    best_s = np.zeros(len(p))
    for i in range(len(c) - 1):                            # 每一小段路：算店到這段的最近距離
        vx, vy = X[i + 1] - X[i], Y[i + 1] - Y[i]
        L2 = vx * vx + vy * vy
        t = np.clip(((px - X[i]) * vx + (py - Y[i]) * vy) / L2, 0, 1) if L2 > 0 else np.zeros(len(p))
        d = np.hypot(px - (X[i] + t * vx), py - (Y[i] + t * vy))
        upd = d < best_d
        best_d[upd], best_s[upd] = d[upd], cum[i] + t[upd] * seg_len[i]
    frac = best_s / total
    near = best_d <= corridor_m
    m = near & (frac >= 0.1) & (frac <= 0.9)               # 優先路線中段；起訖點附近的店，在各站自己的頁面會看到
    if m.sum() < 3:
        m = near
    r = p[m].assign(off=best_d[m], t=frac[m]).sort_values('off').head(limit).sort_values('t')
    return [dict(name=x['name'], off_route_m=int(round(x['off'])), along_pct=int(round(x['t'] * 100)),
                 lat=float(x['latitude']), lng=float(x['longitude'])) for _, x in r.iterrows()], int(m.sum())


def along_leg(a, b, kind='meal', corridor_m=150, limit=6):
    """a, b 為 dict(lat, lng)。回傳離 a→b 連線不超過 corridor_m 的店，依距離取前 limit 家，再依沿路位置排序"""
    p = poi()
    p = p[p['is_tea']] if kind == 'tea' else p[~p['is_tea']]
    lat0 = (a['lat'] + b['lat']) / 2
    kx, ky = 111320 * np.cos(np.radians(lat0)), 110540
    ax, ay, bx, by = a['lng'] * kx, a['lat'] * ky, b['lng'] * kx, b['lat'] * ky
    px, py = p['longitude'].values * kx, p['latitude'].values * ky
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy or 1.0
    t = np.clip(((px - ax) * vx + (py - ay) * vy) / L2, 0, 1)
    d = np.hypot(px - (ax + t * vx), py - (ay + t * vy))
    near = d <= corridor_m
    m = near & (t >= 0.1) & (t <= 0.9)                    # 優先路線中段；起訖點附近的店，在各站自己的頁面會看到
    if m.sum() < 3:
        m = near
    r = p[m].assign(off=d[m], t=t[m]).sort_values('off').head(limit).sort_values('t')
    return [dict(name=x['name'], off_route_m=int(round(x['off'])), along_pct=int(round(x['t'] * 100)),
                 lat=float(x['latitude']), lng=float(x['longitude'])) for _, x in r.iterrows()], int(m.sum())
