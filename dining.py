"""
順路可停靠的餐廳／下午茶
資料：OpenStreetMap 商家（taipei_poi.csv）。沒有評價、營業時間、價格。
「順路」＝離「兩點連線」不遠（路線目前是直線估算，不是真實導航路線）。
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
