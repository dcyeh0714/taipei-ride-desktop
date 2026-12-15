"""
旅客行程風險評估引擎（原型）
輸入：出發點、2~4 個景點、出發時間、停留時間
輸出：所有走訪順序中的「最安全 / 最快 / 平衡」方案

簡化假設（報告中需如實說明）：
- 兩點間騎乘距離 = 直線距離 × 1.3；平均時速 25 km/h（之後可改接 ORS 真實路線）
- 每一段風險 = 兩端地點（周邊 500m）在該時段的事故指數平均（之後可改為沿途路段）
- 風險指數 = 事故密度 ÷ 全市平均（>1 表示高於全市平均）；它是事故「數量」指標，
  沒有車流量可除，所以不等於騎乘者遇到事故的機率
"""
from dataclasses import dataclass, field
from itertools import permutations
import json
import numpy as np
import pandas as pd

DETOUR = 1.3
SPEED_KMH = 25.0
MIN_TIME_DIFF_MIN = 3     # 時間差至少幾分鐘，才算「真的比較快」
MIN_REL_DIFF = 0.10       # 時間或風險至少差 10%，才算有差別（事故數量有雜訊，差太小不具意義）
RAIN_FACTOR = 1.0   # 114 年資料中雨天事故件數並未增加（0.85 倍），沒有依據放大風險，故設 1.0

SLOT_BOUNDS = [(0, 6, '深夜（0-6點）'), (6, 9, '早峰（6-9點）'), (9, 12, '上午（9-12點）'),
               (12, 14, '午間（12-14點）'), (14, 18, '下午（14-18點）'),
               (18, 21, '晚峰（18-21點）'), (21, 24, '夜間（21-24點）')]


def slot_of(clock_min: float) -> str:
    h = (clock_min / 60) % 24
    for lo, hi, name in SLOT_BOUNDS:
        if lo <= h < hi:
            return name
    return SLOT_BOUNDS[-1][2]


def hhmm(clock_min: float) -> str:
    m = int(round(clock_min)) % (24 * 60)
    return f'{m // 60:02d}:{m % 60:02d}'


def haversine_km(a, b):
    la1, lo1, la2, lo2 = map(np.radians, [a['lat'], a['lng'], b['lat'], b['lng']])
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(h))


@dataclass
class Data:
    places: pd.DataFrame
    risk: pd.DataFrame
    q1: float
    q2: float
    meta: dict = field(default_factory=dict)

    @classmethod
    def load(cls, folder='.'):
        p = pd.read_csv(f'{folder}/attractions.csv', encoding='utf-8-sig').set_index('id')
        r = pd.read_csv(f'{folder}/risk_table.csv', encoding='utf-8-sig')
        meta = json.load(open(f'{folder}/risk_meta.json', encoding='utf-8'))
        return cls(p, r.set_index(['id', 'slot']), meta['q1'], meta['q2'], meta)

    def with_custom(self, customs, risk_rows=None):
        """加入這次瀏覽的自訂景點（list of dict）與它們的風險列（DataFrame，欄位同 risk_table.csv）。回傳新的 Data，不改原物件。"""
        if not customs:
            return self
        extra = pd.DataFrame(customs).set_index('id')
        places = pd.concat([self.places, extra[[c for c in extra.columns if c in self.places.columns]]])
        risk = pd.concat([self.risk, risk_rows.set_index(['id', 'slot'])]) if risk_rows is not None and len(risk_rows) else self.risk
        return Data(places, risk, self.q1, self.q2, self.meta)

    def level(self, idx: float) -> str:
        return '低' if idx <= self.q1 else ('中' if idx <= self.q2 else '高')

    def index(self, pid: str, slot: str) -> float:
        return float(self.risk.loc[(pid, slot), 'index']) * RAIN_FACTOR

    def place(self, pid):
        row = self.places.loc[pid]
        return dict(id=pid, name=row['name'], lat=row['lat'], lng=row['lng'])


@dataclass
class Leg:
    a: str; b: str; km: float; minutes: float
    depart: float; arrive: float; slot: str; index: float; level: str


@dataclass
class Plan:
    order: list
    legs: list = field(default_factory=list)
    ride_min: float = 0.0
    exposure: float = 0.0
    avg_index: float = 0.0
    end_clock: float = 0.0
    tag: str = ''


def evaluate(data: Data, start: str, order: list, depart_min: float, dwell_min: float,
             return_home: bool) -> Plan:
    stops = [start] + list(order) + ([start] if return_home else [])
    t, legs, ride, expo = depart_min, [], 0.0, 0.0
    for i in range(len(stops) - 1):
        a, b = data.place(stops[i]), data.place(stops[i + 1])
        km = haversine_km(a, b) * DETOUR
        mins = km / SPEED_KMH * 60
        slot = slot_of(t + mins / 2)                      # 以該段中點所在時段計
        idx = (data.index(stops[i], slot) + data.index(stops[i + 1], slot)) / 2
        legs.append(Leg(a['name'], b['name'], km, mins, t, t + mins, slot, idx, data.level(idx)))
        ride += mins
        expo += idx * mins
        t += mins
        if i + 1 < len(stops) - 1:                         # 中途景點才停留
            t += dwell_min
    return Plan(list(order), legs, ride, expo, expo / ride if ride else 0.0, t)


def all_plans(data: Data, start: str, spots: list, depart_min: float, dwell_min: float,
              return_home: bool = False):
    """所有走訪順序的評估結果（給「怎麼算的」比較表用）"""
    return [evaluate(data, start, list(o), depart_min, dwell_min, return_home)
            for o in permutations(spots)]


def _time_differs(a: Plan, b: Plan) -> bool:
    return abs(a.ride_min - b.ride_min) >= max(MIN_TIME_DIFF_MIN, MIN_REL_DIFF * min(a.ride_min, b.ride_min))


def _risk_differs(a: Plan, b: Plan) -> bool:
    return abs(a.avg_index - b.avg_index) >= MIN_REL_DIFF * max(a.avg_index, b.avg_index, 1e-9)


def _pareto(plans: list) -> list:
    """沒有「又快又安全」的對手可以取代的方案（時間、平均風險都越小越好）"""
    return [p for p in plans if not any(
        q is not p and q.ride_min <= p.ride_min and q.avg_index <= p.avg_index
        and (q.ride_min < p.ride_min or q.avg_index < p.avg_index) for q in plans)]


def best_plans(data: Data, start: str, spots: list, depart_min: float, dwell_min: float,
               return_home: bool = False):
    """
    先決定要顯示哪幾張卡（只留時間與風險「真的有取捨」的方案），再依卡片實際位置貼標籤：
      1 張 → 最推薦；2 張 → 最安全／最快；3 張 → 最安全／平衡／最快
    """
    plans = all_plans(data, start, spots, depart_min, dwell_min, return_home)
    front = _pareto(plans)
    F = min(front, key=lambda p: (p.ride_min, p.avg_index))      # 前緣上最快
    S = min(front, key=lambda p: (p.avg_index, p.ride_min))      # 前緣上最安全
    tn = lambda p: (p.ride_min - min(q.ride_min for q in plans)) / ((max(q.ride_min for q in plans) - min(q.ride_min for q in plans)) or 1)
    rn = lambda p: (p.avg_index - min(q.avg_index for q in plans)) / ((max(q.avg_index for q in plans) - min(q.avg_index for q in plans)) or 1)
    B = min(front, key=lambda p: 0.5 * tn(p) + 0.5 * rn(p))      # 前緣上時間與風險折衷

    cards = [S]
    if F is not S:
        t_ok, r_ok = _time_differs(F, S), _risk_differs(F, S)
        if t_ok and r_ok:
            cards.append(F)                    # 真的要取捨
        elif t_ok:                             # 風險差不多、F 明顯較快 → 只留 F
            cards = [F]
        # 其餘情況（時間差不多）只留較安全的 S
    if all(B is not c and (_time_differs(B, c) or _risk_differs(B, c)) for c in cards):
        cards.append(B)                        # 平衡方案與現有卡片有明顯差別才另外顯示

    cards.sort(key=lambda p: (p.avg_index, -p.ride_min))      # 風險由低到高 = 時間由長到短
    labels = {1: ['最推薦'], 2: ['最安全', '最快'], 3: ['最安全', '平衡', '最快']}[len(cards)]
    for c, lab in zip(cards, labels):
        c.tag = lab
    return cards, len(plans)


def advice(data: Data, plan: Plan, weather: str) -> str:
    """範本版文字（之後可改成呼叫 LLM，把 plan 的數字當輸入）"""
    names = [data.places.loc[i, 'name'] for i in plan.order]
    worst = max(plan.legs, key=lambda l: l.index)
    lines = [f'建議走訪順序：{" → ".join(names)}，預計騎乘約 {plan.ride_min:.0f} 分鐘（不含停留），'
             f'整體風險 {data.level(plan.avg_index)}。']
    if worst.level != '低':
        b_id = data.places.index[data.places['name'] == worst.b][0]
        types = data.risk.loc[(b_id, worst.slot), 'top_types']
        lines.append(f'風險最高的一段是「{worst.a} → {worst.b}」（{hhmm(worst.depart)} 出發，'
                     f'{worst.slot}，風險{worst.level}）。{worst.b} 周邊常見的事故型態：{types}，'
                     f'這一段請保持車距、避免在路口搶快。')
    rush = [l for l in plan.legs if l.slot in ('早峰（6-9點）', '晚峰（18-21點）')]
    if rush:
        lines.append('部分路程落在上下班尖峰，若行程有彈性，可考慮錯開尖峰時段。')
    if weather in ('小雨', '大雨'):
        lines.append(f'目前選擇「{weather}」：路面濕滑，請降低車速、拉長煞車距離，白線與孔蓋上更要小心。')
    lines.append('騎乘前請確認安全帽、煞車與還車地點；本評估僅供參考，不取代交通規則與現場判斷。')
    return '\n\n'.join(lines)


def _diff(plan: Plan, ref: Plan, ref_name: str) -> str:
    dt = plan.ride_min - ref.ride_min
    dr = (plan.avg_index - ref.avg_index) / ref.avg_index * 100 if ref.avg_index else 0.0
    t = f'多花 {dt:.0f} 分鐘' if dt >= 0.5 else (f'少花 {-dt:.0f} 分鐘' if dt <= -0.5 else '時間差不多')
    r = f'風險指數低 {-dr:.0f}%' if dr <= -1 else (f'風險指數高 {dr:.0f}%' if dr >= 1 else '風險相近')
    return f'與{ref_name}相比：{t}，{r}'


def tradeoff_lines(plan: Plan, plans: list) -> list:
    """卡片上的取捨說明：和顯示中的「最快」「最安全」兩張卡比較"""
    if len(plans) < 2:
        return []
    fast = min(plans, key=lambda p: p.ride_min)
    safe = min(plans, key=lambda p: p.avg_index)
    lines = []
    if plan is not fast:
        lines.append(_diff(plan, fast, '最快方案'))
    if plan is not safe:
        lines.append(_diff(plan, safe, '最安全方案'))
    return lines


def headline(plans: list):
    """一句話結論；有兩張以上的卡才有取捨可說"""
    if len(plans) < 2:
        return None
    fast = min(plans, key=lambda p: p.ride_min)
    safe = min(plans, key=lambda p: p.avg_index)
    return _diff(safe, fast, '最快方案').replace('與最快方案相比：', '最安全方案比最快方案')


def departure_scan(data: Data, start: str, spots: list, dwell_min: float, return_home: bool,
                   times=range(7 * 60, 17 * 60 + 1, 30)):
    """每 30 分鐘掃一次白天出發時間（7:00~17:00）。只比白天：夜間事故少多半是騎的人少，不代表較安全"""
    out = []
    for t in times:
        ps = all_plans(data, start, spots, t, dwell_min, return_home)
        best = min(ps, key=lambda p: p.avg_index)
        out.append(dict(t=t, idx=best.avg_index, level=data.level(best.avg_index),
                        ride=min(p.ride_min for p in ps)))
    return out


def evaluate_fixed(data: Data, stops: list, depart_min: float, dwell_by_pos: dict, leave_by_pos: dict):
    """
    固定順序行程（活動日模式）。stops 為地點 id 清單（可重複，例如車站出發、回到車站）。
    dwell_by_pos：中途站「停留幾分鐘」；leave_by_pos：中途站「幾點才離開」（優先於停留分鐘，例如散場時間）。
    回傳 (legs, timeline)；timeline 每站含 arrive / leave（分鐘數，距 00:00）。
    """
    t, legs = depart_min, []
    timeline = [dict(pos=0, id=stops[0], arrive=None, leave=depart_min)]
    for i in range(len(stops) - 1):
        a, b = data.place(stops[i]), data.place(stops[i + 1])
        km = haversine_km(a, b) * DETOUR
        mins = km / SPEED_KMH * 60
        slot = slot_of(t + mins / 2)
        idx = (data.index(stops[i], slot) + data.index(stops[i + 1], slot)) / 2
        legs.append(Leg(a['name'], b['name'], km, mins, t, t + mins, slot, idx, data.level(idx)))
        t += mins
        arrive, last = t, (i + 1 == len(stops) - 1)
        leave = None
        if not last:
            leave = max(leave_by_pos[i + 1], arrive) if (i + 1) in leave_by_pos else arrive + dwell_by_pos.get(i + 1, 0)
            t = leave
        timeline.append(dict(pos=i + 1, id=stops[i + 1], arrive=arrive, leave=leave))
    return legs, timeline
