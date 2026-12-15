"""
臺北市停車場資料（「北市好停車」背後的官方開放資料）
資料集：臺北市停車場資訊 V2（臺北市資料大平臺／政府資料開放平臺，臺北市停車管理工程處提供）
  靜態（停車場基本資料，約每月更新）： .../blobtcmsv/TCMSV_alldesc.json
  動態（剩餘車位，約 30 秒更新）：      .../blobtcmsv/TCMSV_allavailable.json
欄位（依官方說明文件）：id、name、area、address、payex、summary、tw97x、tw97y（TWD97 座標）、totalmotor（機車總格位）、
  availablemotor（機車剩餘格位，-9 代表沒有即時資料）。

注意：這個模組是依官方文件撰寫，開發環境連不到資料源，尚未用真實資料測試。
      第一次使用請先執行 /parking/status 或 python check_parking_feed.py 確認欄位。
"""
import json
import math
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE = 'https://tcgbusfs.blob.core.windows.net/blobtcmsv/'
STATIC_URL = BASE + 'TCMSV_alldesc.json'
DYNAMIC_URL = BASE + 'TCMSV_allavailable.json'
SNAPSHOT = Path(__file__).parent / 'parking_snapshot.json'
STATIC_TTL, DYNAMIC_TTL = 6 * 3600, 30
WALK_M_PER_MIN = 80
_cache = {}


class ParkingUnavailable(Exception):
    pass


def fetch_json(url, timeout=8):
    req = urllib.request.Request(url, headers={'User-Agent': 'tpe-moto-risk-demo/0.3'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8-sig'))


def _get(key, url, ttl):
    """回傳 (payload, 來源)：live／stale（網路失敗但有舊快取）。網路失敗又沒有快取就丟出例外"""
    now = time.time()
    hit = _cache.get(key)
    if hit and now - hit[0] < ttl:
        return hit[1], 'live'
    try:
        payload = fetch_json(url)
        _cache[key] = (now, payload)
        return payload, 'live'
    except Exception:
        if hit:
            return hit[1], 'stale'
        raise


def _park_list(payload):
    if isinstance(payload, list):
        return payload
    for path in (('data', 'park'), ('park',), ('data',)):
        cur = payload
        for k in path:
            cur = cur.get(k) if isinstance(cur, dict) else None
        if isinstance(cur, list):
            return cur
    raise ValueError('找不到停車場清單（預期是 data.park 陣列）')


def _updated(payload):
    d = payload.get('data') if isinstance(payload, dict) else None
    for src in (d, payload):
        if isinstance(src, dict):
            for k in ('UPDATETIME', 'updatetime', 'UpdateTime'):
                if src.get(k):
                    return str(src[k])
    return None


def twd97_to_wgs84(x, y):
    """TWD97 / TM2（中央經線 121°E）轉經緯度。若數值看起來已是經緯度就直接回傳"""
    x, y = float(x), float(y)
    if 100 < x < 130 and 15 < y < 35:                      # 數值看起來已經是 (經度, 緯度)
        return y, x
    a, f = 6378137.0, 1 / 298.257222101
    e2 = 2 * f - f * f
    ep2 = e2 / (1 - e2)
    k0, lon0, fe = 0.9999, math.radians(121.0), 250000.0
    m = y / k0
    mu = m / (a * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    phi1 = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * math.sin(2 * mu) + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * math.sin(4 * mu)
            + (151 * e1 ** 3 / 96) * math.sin(6 * mu) + (1097 * e1 ** 4 / 512) * math.sin(8 * mu))
    s, c, t = math.sin(phi1), math.cos(phi1), math.tan(phi1)
    c1, t1 = ep2 * c * c, t * t
    n1 = a / math.sqrt(1 - e2 * s * s)
    r1 = a * (1 - e2) / (1 - e2 * s * s) ** 1.5
    d = (x - fe) / (n1 * k0)
    lat = phi1 - (n1 * t / r1) * (d ** 2 / 2 - (5 + 3 * t1 + 10 * c1 - 4 * c1 ** 2 - 9 * ep2) * d ** 4 / 24
                                  + (61 + 90 * t1 + 298 * c1 + 45 * t1 ** 2 - 252 * ep2 - 3 * c1 ** 2) * d ** 6 / 720)
    lon = lon0 + (d - (1 + 2 * t1 + c1) * d ** 3 / 6 + (5 - 2 * c1 + 28 * t1 - 3 * c1 ** 2 + 8 * ep2 + 24 * t1 ** 2) * d ** 5 / 120) / c
    return math.degrees(lat), math.degrees(lon)


def _norm(rows):
    return [{str(k).lower(): v for k, v in r.items()} for r in rows]


def _num(v, default=None):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _load(live_ok=True):
    """回傳 (static_rows, dynamic_rows, source, updated)；source：live / stale / snapshot"""
    try:
        if not live_ok:
            raise RuntimeError('skip live')
        sp, s1 = _get('static', STATIC_URL, STATIC_TTL)
        try:
            dp, s2 = _get('dynamic', DYNAMIC_URL, DYNAMIC_TTL)
        except Exception:
            dp, s2 = None, 'none'
        src = 'live' if (s1 == 'live' and s2 == 'live') else ('live-static-only' if s2 == 'none' else 'stale')
        return _norm(_park_list(sp)), (_norm(_park_list(dp)) if dp else []), src, (_updated(dp) if dp else None) or _updated(sp)
    except Exception as e:
        if SNAPSHOT.exists():
            snap = json.loads(SNAPSHOT.read_text(encoding='utf-8'))
            return (_norm(_park_list(snap['static'])), _norm(_park_list(snap['dynamic'])) if snap.get('dynamic') else [],
                    'snapshot', snap.get('saved_at'))
        raise ParkingUnavailable(f'連不上臺北市停車資料來源（{type(e).__name__}），也沒有本機快取（可執行 fetch_parking_snapshot.py 先存一份）') from e


def _fee_note(payex):
    txt = str(payex or '')
    parts = [p.strip() for p in txt.replace('。', ';').replace('\n', ';').split(';') if p.strip()]
    moto = [p for p in parts if '機車' in p]
    return '；'.join(moto[:2]) if moto else (txt[:60] + ('…' if len(txt) > 60 else ''))


FEED_STALE_H = 3        # 動態資料的更新時間超過 3 小時就當作「不是即時」（市府資料源曾停在 2026/10/19 沒更新）


def _feed_age_h(updated):
    """'Mon Oct 19 10:26:00 CST 2026' 這種格式 → 距今幾小時；看不懂就回 None。"""
    from datetime import datetime
    try:
        t = datetime.strptime(str(updated).replace(" CST", ""), "%a %b %d %H:%M:%S %Y")
    except (TypeError, ValueError):
        return None
    return (datetime.now() - t).total_seconds() / 3600


def nearby(lat, lng, radius_m=500, limit=5, motorcycle_only=True):
    static, dynamic, source, updated = _load()
    age = _feed_age_h(updated) if source == 'live' else None
    old = age is not None and age > FEED_STALE_H
    if old:
        source = 'feed-stale'             # 連得上，但市府那邊的空位資料很久沒更新
    avail = {str(r.get('id')): _num(r.get('availablemotor')) for r in dynamic}
    out = []
    for r in static:
        x, y = _num(r.get('tw97x')), _num(r.get('tw97y'))
        if x is None or y is None:
            continue
        total_m = _num(r.get('totalmotor'), 0) or 0
        if motorcycle_only and total_m <= 0:
            continue
        la, lo = twd97_to_wgs84(x, y)
        d = math.hypot((lo - lng) * 111320 * math.cos(math.radians(lat)), (la - lat) * 110540)
        if d > radius_m:
            continue
        a = avail.get(str(r.get('id')))
        a = None if a is None or a < 0 else int(a)                     # -9 等負數＝沒有即時資料
        status = '未提供即時資料' if a is None else ('已滿' if a == 0 else '有空位')
        if old and a is not None:
            status = '可能已滿' if a == 0 else '可能有空位'              # 舊資料，只能當參考
        out.append(dict(id=str(r.get('id')), name=r.get('name'), area=r.get('area'), address=r.get('address'),
                        lat=round(la, 6), lng=round(lo, 6), distance_m=int(round(d)), walk_min=max(1, round(d / WALK_M_PER_MIN)),
                        total_motor=int(total_m), available_motor=a, availability=status, fee_note=_fee_note(r.get('payex'))))
    rank = {'有空位': 0, '可能有空位': 0, '未提供即時資料': 1, '可能已滿': 2, '已滿': 2}
    out.sort(key=lambda o: (rank[o['availability']], o['distance_m']))
    return dict(items=out[:limit], total_found=len(out), source=source, updated=updated,
                realtime=source == 'live' and bool(dynamic))


def status():
    """檢查資料源：能不能連、欄位對不對。回傳可直接給人看的診斷"""
    rep = dict(ok=False, source=None, errors=[])
    try:
        static, dynamic, source, updated = _load()
        rep.update(source=source, updated=updated, n_static=len(static), n_dynamic=len(dynamic))
        need = ['id', 'name', 'tw97x', 'tw97y', 'totalmotor']
        rep['missing_static_fields'] = [k for k in need if static and k not in static[0]]
        rep['missing_dynamic_fields'] = [k for k in ['id', 'availablemotor'] if dynamic and k not in dynamic[0]]
        rep['n_with_motor_spaces'] = sum(1 for r in static if (_num(r.get('totalmotor'), 0) or 0) > 0)
        rep['sample_static'] = {k: static[0].get(k) for k in ['id', 'name', 'area', 'tw97x', 'tw97y', 'totalmotor']} if static else None
        if static:
            la, lo = twd97_to_wgs84(static[0].get('tw97x'), static[0].get('tw97y'))
            rep['sample_converted_latlng'] = [round(la, 5), round(lo, 5)]
        rep['ok'] = not rep['missing_static_fields'] and len(static) > 0
        if not dynamic:
            rep['errors'].append('沒有取得動態（剩餘車位）資料，只能顯示靜態資訊')
        if rep['missing_dynamic_fields']:
            rep['errors'].append('動態資料缺少欄位：' + '、'.join(rep['missing_dynamic_fields']))
    except ParkingUnavailable as e:
        rep['errors'].append(str(e))
    except Exception as e:
        rep['errors'].append(f'{type(e).__name__}: {e}')
    return rep
