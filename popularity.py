"""站內熱度：記錄使用者「排成功」的景點組合，給「熱門行程」和景點選單排序用。

資料存在 data/popular.json（只存景點名稱與次數，不存任何個人資料）。
注意：免費主機（例如 Streamlit Cloud）重新部署或重開時檔案會被清掉；要長期保存請改存資料庫。
"""
import json
import os
import threading
from collections import Counter

from config import data_path

FILE = data_path("popular.json")
MIN_COMBO_COUNT = 2            # 組合至少被排過幾次才算「熱門行程」（避免一個人試一次就上榜）
_LOCK = threading.Lock()


def _load():
    try:
        with open(FILE, encoding="utf-8") as f:
            d = json.load(f)
        return Counter(d.get("spots", {})), Counter(d.get("combos", {}))
    except (OSError, ValueError):
        return Counter(), Counter()


def record(names):
    """記一次：每個景點 +1；2 個以上的景點另外記組合（不分順序）。"""
    names = sorted({str(n) for n in names if n})
    if not names:
        return
    with _LOCK:
        spots, combos = _load()
        spots.update(names)
        if len(names) >= 2:
            combos["|".join(names)] += 1
        tmp = FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"spots": spots, "combos": combos}, f, ensure_ascii=False, indent=1)
        os.replace(tmp, FILE)


def spot_counts():
    """{景點名稱: 被排進行程的次數}"""
    return dict(_load()[0])


def top_combos(n=3, min_count=MIN_COMBO_COUNT):
    """最常一起排的景點組合：[{"spots": [...], "count": 次數}]"""
    return [{"spots": k.split("|"), "count": c} for k, c in _load()[1].most_common() if c >= min_count][:n]
