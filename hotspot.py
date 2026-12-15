"""事故熱力圖與「風險具體化」：用 112–114 年機車事故（moto_3yr.csv.gz，3.5 萬起）算，不用模型。
所有數字都直接數事故表，樣本太少時會註明。"""
from pathlib import Path
import numpy as np
import pandas as pd

CITY_KM2 = 271.8
MIN_N = 10                                  # 少於這個數量就標「資料少」
SLOT_ORDER = ['深夜（0-6點）', '早峰（6-9點）', '上午（9-12點）', '午間（12-14點）', '下午（14-18點）', '晚峰（18-21點）', '夜間（21-24點）']


def load(folder='.'):
    d = pd.read_csv(Path(folder) / 'moto_3yr.csv.gz', encoding='utf-8-sig')
    d['雨'] = d['天候'].isin(['雨', '暴雨'])
    return d


def _meaningful(series, n=2):
    bad = lambda s: str(s).startswith(('其他', '代碼', '尚未')) or '對照表' in str(s)
    vc = series[~series.map(bad)].value_counts()
    return list(vc.index[:n])


def near(d, lat, lng, r_m=300):
    dx = (d['lng'].values - lng) * 111320 * np.cos(np.radians(lat))
    dy = (d['lat'].values - lat) * 110540
    return d[np.hypot(dx, dy) <= r_m]


def blurb(d, lat, lng, r_m=300):
    """回傳 dict：n（3 年事故數）、per_year、ratio（對全市平均倍數）、text（一句白話）、note（樣本提醒）。"""
    s = near(d, lat, lng, r_m)
    n = len(s)
    expect = len(d) * np.pi * (r_m / 1000) ** 2 / CITY_KM2          # 全市平均每個同大小圓內的事故數
    ratio = n / expect if expect else np.nan
    out = dict(n=n, r_m=r_m, ratio=ratio, deaths=int(s['死'].fillna(0).sum()), injured=int(s['傷'].sum()))
    out['per_year'] = {int(y): int(c) for y, c in s['年度'].value_counts().sort_index().items()}
    if n == 0:
        out.update(text=f'這附近 {r_m} 公尺內，112–114 年沒有機車事故紀錄。', note='', types=[], causes=[], peak=None)
        return out
    types, causes = _meaningful(s['樣態']), _meaningful(s['原因'], 1)
    peak = s['時段'].value_counts().idxmax()
    out.update(types=types, causes=causes, peak=peak)
    t = f'這附近 {r_m} 公尺內，近 3 年有 {n} 起機車事故（約 {n / 3:.0f} 起／年），'
    t += f'約為全市平均的 {ratio:.1f} 倍。' if ratio >= 1.15 else ('和全市平均差不多。' if ratio >= 0.85 else f'低於全市平均（約 {ratio:.1f} 倍）。')
    if types:
        t += f' 常見{"、".join(types)}'
        t += f'，原因多為「{causes[0]}」。' if causes else '。'
    t += f' 最多發生在{peak.split("（")[0]}。'
    rain_share, city_rain = s['雨'].mean(), d['雨'].mean()
    if n >= 20 and rain_share >= 1.3 * city_rain:
        t += f' 雨天事故占 {rain_share:.0%}（全市 {city_rain:.0%}），下雨要更小心。'
    if out['deaths']:
        t += f' 其中有 {out["deaths"]} 起造成死亡。'
    out['text'] = t
    out['note'] = '資料少（不到 10 起），僅供參考。' if n < MIN_N else ''
    return out


def filtered(d, years=None, slots=None, weekend=None, rain=None, types=None):
    m = pd.Series(True, index=d.index)
    if years:
        m &= d['年度'].isin(years)
    if slots:
        m &= d['時段'].isin(slots)
    if weekend in (0, 1):
        m &= d['週末'].eq(weekend)
    if rain in (0, 1):
        m &= d['雨'].eq(bool(rain))
    if types:
        m &= d['樣態'].isin(types)
    return d[m]


def heat_points(s, cell=0.0008):
    """把事故併到約 90 公尺的格子，回傳 [[lat, lng, 事故數], ...]；數量少、手機也不會卡。"""
    g = s.assign(a=(s['lat'] / cell).round().astype(int), b=(s['lng'] / cell).round().astype(int)).groupby(['a', 'b']).size().reset_index(name='n')
    return [[a * cell, b * cell, int(n)] for a, b, n in g.itertuples(index=False)]


def top_spots(s, k=10, cell=0.002):
    """事故最多的地方（約 200 公尺格）：事故數、最常見的路名與樣態。"""
    if s.empty:
        return pd.DataFrame(columns=['排名', '位置（約）', '事故數', '最常見路段', '最常見樣態', '死亡', '受傷'])
    g = s.assign(a=(s['lat'] / cell).round().astype(int), b=(s['lng'] / cell).round().astype(int))
    rows = []
    for (a, b), x in g.groupby(['a', 'b']):
        t = _meaningful(x['樣態'], 1)
        rows.append(dict(lat=x['lat'].mean(), lng=x['lng'].mean(), 事故數=len(x), 最常見路段=x['路段'].mode().iat[0],
                         最常見樣態=t[0] if t else '—', 死亡=int(x['死'].fillna(0).sum()), 受傷=int(x['傷'].sum())))
    r = pd.DataFrame(rows).sort_values('事故數', ascending=False).head(k).reset_index(drop=True)
    r.insert(0, '排名', range(1, len(r) + 1))
    return r


# ───────── 自訂景點的風險列（算法與 build_risk_table.py 完全相同：114 年、半徑 500 公尺）─────────
SLOT_HOURS = {'深夜（0-6點）': 6, '早峰（6-9點）': 3, '上午（9-12點）': 3, '午間（12-14點）': 2, '下午（14-18點）': 4, '晚峰（18-21點）': 3, '夜間（21-24點）': 3}


def risk_rows(d, pid, name, lat, lng, meta, q1, q2, radius_km=0.5):
    d114 = d[d['年度'] == 114]
    dx = (d114['lng'].values - lng) * 111 * np.cos(np.radians(lat))
    dy = (d114['lat'].values - lat) * 111
    s = d114[np.hypot(dx, dy) <= radius_km]
    ty = '、'.join(s['樣態'].value_counts().head(3).index)
    ro = '、'.join(s['路段'].value_counts().head(3).index)
    base = float(meta['city_hourly_per_circle'])
    rows = []
    for slot, hrs in SLOT_HOURS.items():
        n = int((s['時段'] == slot).sum())
        rate = n / (365 * hrs)
        idx = round(rate / base, 2)
        rows.append(dict(id=pid, name=name, slot=slot, hours=hrs, count=n, per_hour=round(rate, 4), index=idx, total_count=len(s),
                         top_types=ty, top_roads=ro, level='低' if idx <= q1 else ('中' if idx <= q2 else '高')))
    return pd.DataFrame(rows)
