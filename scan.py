# -*- coding: utf-8 -*-
"""
Crypto Signals -> Telegram   (runs free on GitHub Actions)

Every timeframe (15m / 1h / 4h) is scanned and signalled separately, CLOSED candles only.
Every message says WHICH strategy produced it, with entry, stop and targets.

Strategies
  ma79      MA 7/9 + MA99           1st/2nd cross since the trend started; 15m = no-wick candle, 1h/4h = strong candle
  ma2550    MA 25/50 + MA100        1st/2nd cross since the trend started
  ich_now   Ichimoku immediate      all conditions, no moving averages, stop on the cloud, reward:risk 1:3
  ich_retest Ichimoku retest        pullback to Kijun/cloud + confirmation candle
  pattern   Candle structure        pin bar / engulfing / morning-evening star / inside-bar breakout / tweezer
                                    at a zone (Kijun, cloud edge, MA50, swing support/resistance)
  maru      No-wick candle (15m,1h) big momentum candle with (almost) no wicks and high volume
  bo_retest Breakout + retest       a swing level is broken with volume, price returns to it and holds
  sweep     Liquidity sweep         price takes the stops under a swing low (above a swing high) and closes back inside

Filters on every signal
  - trend strength (ADX, DI direction, ADX not exhausted)
  - higher-timeframe direction (15m MUST agree with 1h; others get a quality point)
  - "already pumped / dumped" check (warn + suggested pullback zone, or skip when extreme)
  - quality score 0-7  ->  score >= SPECIAL_SCORE is marked as a SPECIAL signal
  - signals older than MAX_AGE_MIN are dropped, the delay is printed

Outcome tracking: every sent signal is followed; when it hits a target or the stop the result is stored.
A daily summary shows how each strategy really performed (this is the honest way to learn what works).

LOOP_MINUTES > 0 -> the job stays alive and scans the moment each candle closes.
"""
import os
import json
import time
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor

# ===================== SETTINGS =====================
TOKEN = os.environ.get("TELEGRAM_TOKEN", "").strip()
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").strip()

TIMEFRAMES = ["15m", "1h", "4h"]
LOOKBACK = {"15m": 3, "1h": 2, "4h": 2}   # how many last closed candles to check on each scan
TOP_N = 150
TARGETS = [0.05, 0.10, 0.15]               # MA strategies
ATR_STOP_MULT = 2.0                        # MA strategies
VOLUME_MULT = 1.0
MA_TYPE = "SMA"            # "SMA" or "EMA"
STATE_FILE = "state.json"

# ---- trend strength (all strategies) ----
ADX_MIN = 22               # MA / pattern / breakout / sweep strategies
ADX_MIN_ICH = 25           # Ichimoku strategies
ADX_STRONG = 30            # +1 quality point
ADX_RISING = True          # ADX must be higher than 3 candles ago (not used for pullback-type signals)
ADX_MAX = 55               # above this the trend is usually exhausted -> skip (None = off)

# ---- higher-timeframe direction ----
HTF_MAP = {"15m": ["1h", "4h"], "1h": ["4h", "1d"], "4h": ["1d"]}
HTF_REQUIRED = {"15m": True, "1h": False, "4h": False}   # 15m signals must agree with the 1h trend

# ---- MA strategies ----
MAX_CROSS = 2              # only the 1st or 2nd cross since the trend started
WICK_MAX_15M = 0.12        # 15m: each wick at most 12% of the candle range ("no wick" in practice)
BODY_MIN_HTF = 0.5
CLOSE_POS_HTF = 0.7
OPP_WICK_MAX_HTF = 0.25

# ---- Ichimoku ----
ICH_EVENT_WINDOW = 15
ICH_FLIP_WINDOW = 26
RR = 3.0                   # reward : risk = 1 : 3
SL_BUFFER = 0.001
MAX_RISK_PCT = {"15m": 6.0, "1h": 10.0, "4h": 15.0}   # skip R-based signals whose stop is too far. None/0 = off

RETEST_ENABLED = True
RETEST_WINDOW = 20
RETEST_TOUCH_ATR = 0.5
RETEST_SL_ATR = 0.3
CLOSE_POS = 0.7
MIN_ROOM_R = 2.0           # skip if the nearest swing level leaves less than 2R of room
SWING_LOOKBACK = 60

# ---- candle structure at a zone ----
PATTERN_ENABLED = True
ZONE_TOUCH_ATR = 0.5       # candle must come within 0.5 ATR of the zone ...
ZONE_PIERCE_ATR = 1.0      # ... and not pierce it by more than 1 ATR
PATTERN_SL_ATR = 0.3

# ---- no-wick (marubozu) special signal ----
MARU_ENABLED = True
MARU_TFS = ("15m", "1h")
MARU_BODY_ATR = 1.2        # body at least 1.2 ATR
MARU_VOL_MULT = 1.5        # volume at least 1.5x average
MARU_SL_ATR = 0.3          # stop = middle of the candle body -/+ 0.3 ATR

# ---- breakout + retest ----
BO_ENABLED = True
BO_WINDOW = 25             # the breakout candle must be within the last 25 candles
BO_VOL_MULT = 1.2
BO_BREAK_ATR = 0.2         # close must be 0.2 ATR beyond the level

# ---- liquidity sweep ----
SWEEP_ENABLED = True
SWEEP_LOOKBACK = 60
SWEEP_MIN_AGE = 5          # the swing point must be at least 5 candles old
SWEEP_MIN_ATR, SWEEP_MAX_ATR = 0.1, 2.5   # how far beyond the level the wick went
SWEEP_VOL_MULT = 1.3
SWEEP_SL_ATR = 0.3

PIV_L, PIV_R = 3, 3        # swing point = highest/lowest of 3 candles on each side

# ---- quality score ----
SPECIAL_SCORE = 5          # score (0-7) at or above this = SPECIAL signal
MIN_SCORE = {"pattern": 3, "bo_retest": 3, "sweep": 3}   # weaker strategy types need more confirmation

# ---- "already pumped / dumped" filter ----
PUMP_MODE = "warn_skip"    # "off" | "warn" | "warn_skip"
EXT_CANDLES = 30
EXT_WARN_ATR, EXT_SKIP_ATR = 8.0, 14.0
DIST_WARN_ATR, DIST_SKIP_ATR = 4.0, 7.0
CANDLE_WARN_ATR, CANDLE_SKIP_ATR = 3.0, 5.0

# ---- leverage hint ----
LEV_LOSS_PCT = 50
MAX_LEV = 25

# ---- outcome tracking ----
TRACK_OUTCOMES = True
OUTCOME_EXPIRE_H = {"15m": 24, "1h": 72, "4h": 168}   # stop following a signal after this many hours
SUMMARY_DAYS = 7

# ---- timing ----
CLOSE_DELAY = 8
MAX_AGE_MIN = {"15m": 30, "1h": 75, "4h": 240}
# ====================================================

BINANCE = "https://data-api.binance.vision"
BYBIT = "https://api.bybit.com"
KABUL = timezone(timedelta(hours=4, minutes=30))
STABLES = {"USDC", "FDUSD", "TUSD", "USDP", "BUSD", "DAI", "EUR", "EURI", "AEUR", "USD1", "XUSD", "UST", "USDE"}
session = requests.Session()

TG_FATAL = False
CANDLE_CACHE = {}


def tg_send(text):
    global TG_FATAL
    if TG_FATAL:
        return False
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    for _ in range(3):
        try:
            r = session.post(url, data={"chat_id": CHAT_ID, "text": text}, timeout=20)
            if r.status_code == 200:
                return True
            print("Telegram error:", r.text)
            if r.status_code in (400, 401, 403, 404):
                TG_FATAL = True
                print(f"CHECK SECRETS -> token length={len(TOKEN)}, chat_id length={len(CHAT_ID)}, "
                      f"chat_id looks numeric={CHAT_ID.lstrip('-').isdigit()}")
                return False
        except Exception as e:
            print("Telegram exception:", e)
        time.sleep(2)
    return False


def get_json(url, params=None, tries=4):
    for k in range(tries):
        try:
            r = session.get(url, params=params, timeout=25)
            if r.status_code in (418, 429):
                time.sleep(5 * (k + 1))
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if k == tries - 1:
                print("Request failed:", url, e)
                return None
            time.sleep(1.5)
    return None


def load_symbols():
    info = get_json(BINANCE + "/api/v3/exchangeInfo")
    if not info:
        raise SystemExit("Cannot reach Binance data API")
    bn = {
        s["symbol"] for s in info["symbols"]
        if s["quoteAsset"] == "USDT" and s["status"] == "TRADING"
        and s.get("isSpotTradingAllowed") and s["baseAsset"] not in STABLES
    }
    both = bn
    by = get_json(BYBIT + "/v5/market/instruments-info", {"category": "spot", "limit": 1000}, tries=2)
    try:
        bybit = {s["symbol"] for s in by["result"]["list"] if s["quoteCoin"] == "USDT"}
        if len(bybit) > 50:
            both = bn & bybit
            print(f"Bybit filter OK: {len(both)} coins on both exchanges")
        else:
            print("Bybit list too small, using Binance only")
    except Exception:
        print("Bybit not reachable from this server -> using Binance only")
    tick = get_json(BINANCE + "/api/v3/ticker/24hr")
    vol = {t["symbol"]: float(t["quoteVolume"]) for t in tick if t["symbol"] in both}
    ranked = sorted(vol, key=vol.get, reverse=True)[:TOP_N]
    print(f"Scanning {len(ranked)} coins")
    return ranked


def get_candles(symbol, tf):
    data = get_json(BINANCE + "/api/v3/klines", {"symbol": symbol, "interval": tf, "limit": 500})
    if not data or len(data) < 200:
        return None
    df = pd.DataFrame(data, columns=[
        "open_time", "open", "high", "low", "close", "volume", "close_time",
        "qv", "trades", "tb", "tq", "ig"])
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    now_ms = int(time.time() * 1000)
    return df[df["close_time"] < now_ms].reset_index(drop=True)   # closed candles only


def fetch(symbol, tf):
    """(df, indicators) for a symbol/timeframe, cached during one scan cycle. None if unavailable."""
    key = (symbol, tf)
    if key not in CANDLE_CACHE:
        df = get_candles(symbol, tf)
        CANDLE_CACHE[key] = (df, prepare(df)) if df is not None and len(df) >= 150 else None
    return CANDLE_CACHE[key]


def last_n(s, i, n):
    """The n candles ending at index i (inclusive); i is negative (-1 = last closed candle)."""
    end = None if i == -1 else i + 1
    return s.iloc[i - n + 1:end]


def ma(s, n):
    return s.ewm(span=n, adjust=False).mean() if MA_TYPE == "EMA" else s.rolling(n).mean()


def adx_calc(df, n=14):
    h, l, c = df["high"], df["low"], df["close"]
    up, dn = h.diff(), -l.diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    a = 1.0 / n
    atr = tr.ewm(alpha=a, adjust=False).mean()
    pdi = 100 * plus.ewm(alpha=a, adjust=False).mean() / atr
    mdi = 100 * minus.ewm(alpha=a, adjust=False).mean() / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi)
    adx = dx.ewm(alpha=a, adjust=False).mean()
    return adx, pdi, mdi, atr


def prepare(df):
    c, h, l = df["close"], df["high"], df["low"]
    ind = {"ma": {n: ma(c, n) for n in (7, 9, 25, 50, 99, 100)}}
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2
    span_a_f = (tenkan + kijun) / 2
    span_b_f = (h.rolling(52).max() + l.rolling(52).min()) / 2
    span_a = span_a_f.shift(26)
    span_b = span_b_f.shift(26)
    ind["tenkan"], ind["kijun"] = tenkan, kijun
    ind["sa_f"], ind["sb_f"] = span_a_f, span_b_f
    ind["top"] = pd.concat([span_a, span_b], axis=1).max(axis=1)
    ind["bot"] = pd.concat([span_a, span_b], axis=1).min(axis=1)
    ind["adx"], ind["pdi"], ind["mdi"], ind["atr"] = adx_calc(df)
    # numpy copies (fast) + swing points
    npd = {k: df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close", "volume")}
    npd["atr"] = ind["atr"].to_numpy(dtype=float)
    ind["np"] = npd
    w = PIV_L + PIV_R + 1
    ind["piv_hi"] = np.where((h == h.rolling(w, center=True).max()).to_numpy())[0]
    ind["piv_lo"] = np.where((l == l.rolling(w, center=True).min()).to_numpy())[0]
    return ind


def recent_pivots(ind, kind, pos, lookback, min_age=PIV_R):
    """Swing points known at candle `pos`, newest first: [(index, price), ...]."""
    arr = ind["piv_hi"] if kind == "hi" else ind["piv_lo"]
    vals = ind["np"]["high"] if kind == "hi" else ind["np"]["low"]
    sel = arr[(arr <= pos - min_age) & (arr >= pos - lookback)]
    return [(int(j), float(vals[j])) for j in sel[::-1]]


def trend_dir(df, ind, i):
    """+1 uptrend (price above MA50 and MA25 above MA50), -1 downtrend, 0 unclear."""
    c = df["close"].iloc[i]
    m25, m50 = ind["ma"][25].iloc[i], ind["ma"][50].iloc[i]
    if np.isnan(m25) or np.isnan(m50):
        return 0
    if c > m50 and m25 > m50:
        return 1
    if c < m50 and m25 < m50:
        return -1
    return 0


# ---------------------- trend strength ----------------------
def adx_ok(ind, i, side, min_adx, rising=None):
    """ADX strong enough, (rising), not exhausted, and DI points in the signal direction."""
    rising = ADX_RISING if rising is None else rising
    adx = ind["adx"].iloc[i]
    if np.isnan(adx) or adx < min_adx:
        return False
    if ADX_MAX and adx > ADX_MAX:
        return False
    if rising and not adx > ind["adx"].iloc[i - 3]:
        return False
    if side == "SHORT":
        return bool(ind["mdi"].iloc[i] > ind["pdi"].iloc[i])
    return bool(ind["pdi"].iloc[i] > ind["mdi"].iloc[i])


def strength_ok(df, ind, i, side):
    if not adx_ok(ind, i, side, ADX_MIN):
        return False, 0
    if df["volume"].iloc[i] < VOLUME_MULT * df["volume"].iloc[i - 20:i].mean():
        return False, 0
    return True, ind["adx"].iloc[i]


# ---------------------- "already pumped / dumped" ----------------------
def pump_status(df, ind, i, side):
    """('ok'|'warn'|'skip', text). Measures how far the price already ran before the signal."""
    if PUMP_MODE == "off":
        return "ok", ""
    atr = ind["atr"].iloc[i]
    if np.isnan(atr) or atr <= 0:
        return "ok", ""
    c = df["close"].iloc[i]
    if side == "LONG":
        ext = (c - last_n(df["low"], i, EXT_CANDLES + 1).min()) / atr
    else:
        ext = (last_n(df["high"], i, EXT_CANDLES + 1).max() - c) / atr
    m50 = ind["ma"][50].iloc[i]
    dist = 0.0 if np.isnan(m50) else abs(c - m50) / atr
    size = (df["high"].iloc[i] - df["low"].iloc[i]) / atr
    ext_pct = ext * atr / c * 100
    if PUMP_MODE == "warn_skip" and (ext >= EXT_SKIP_ATR or dist >= DIST_SKIP_ATR or size >= CANDLE_SKIP_ATR):
        return "skip", ""
    notes = []
    word = "پامپ" if side == "LONG" else "دامپ"
    if ext >= EXT_WARN_ATR:
        notes.append(f"قیمت در {EXT_CANDLES} کندل اخیر حدود {ext_pct:.0f}% {word} شده")
    if dist >= DIST_WARN_ATR:
        notes.append(f"فاصلهٔ زیاد از MA50 ({dist:.1f} ATR)")
    if size >= CANDLE_WARN_ATR:
        notes.append(f"کندل سیگنال خیلی بزرگ است ({size:.1f} ATR)")
    if notes:
        return "warn", "⚠️ هشدار ورود دیر/کشیده: " + " | ".join(notes) + ". ریسک برگشت بیشتر است."
    return "ok", ""


def pullback_zone(ind, i, side, n):
    """Where a pullback would likely stop: 38-50% of the last EXT_CANDLES move."""
    a = ind["np"]
    pos = n + i
    c = a["close"][pos]
    if side == "LONG":
        move = c - a["low"][pos - EXT_CANDLES:pos + 1].min()
        return c - 0.5 * move, c - 0.382 * move
    move = a["high"][pos - EXT_CANDLES:pos + 1].max() - c
    return c + 0.382 * move, c + 0.5 * move


# ---------------------- helpers shared by the new strategies ----------------------
def r_targets(entry, sl, side):
    sign = 1 if side == "LONG" else -1
    risk = abs(entry - sl)
    return [entry + sign * risk * k for k in (1, 2, RR)]


def room_ok(ind, pos, side, entry, risk):
    """Is there room (>= MIN_ROOM_R x risk) before the nearest recent swing level?"""
    a = ind["np"]
    if side == "LONG":
        res = a["high"][max(pos - SWING_LOOKBACK, 0):pos].max()
        return not (res > entry and res - entry < MIN_ROOM_R * risk)
    sup = a["low"][max(pos - SWING_LOOKBACK, 0):pos].min()
    return not (sup < entry and entry - sup < MIN_ROOM_R * risk)


def patterns_at(ind, i, side, n):
    """Names of candle structures that complete on candle i (no zone required)."""
    a = ind["np"]
    pos = n + i
    if pos < 5:
        return []
    atr = a["atr"][pos]
    o, h, l, c = a["open"][pos], a["high"][pos], a["low"][pos], a["close"][pos]
    rng = h - l
    if np.isnan(atr) or atr <= 0 or rng <= 0:
        return []
    body = abs(c - o)
    o1, c1 = a["open"][pos - 1], a["close"][pos - 1]
    o2, c2 = a["open"][pos - 2], a["close"][pos - 2]
    b1, b2 = abs(c1 - o1), abs(c2 - o2)
    long = side == "LONG"
    res = []
    if long:
        lower = min(o, c) - l
        if lower >= 2 * body and lower >= 0.55 * rng and (c - l) / rng >= 0.6:
            res.append("پین‌بار")
        if c1 < o1 and c > o and c >= o1 and o <= c1 and body >= 0.3 * atr:
            res.append("انگالفینگ صعودی")
        if c2 < o2 and b2 >= 0.5 * atr and b1 <= 0.3 * b2 and c > o and c > (o2 + c2) / 2:
            res.append("ستارهٔ صبحگاهی")
        if abs(l - a["low"][pos - 1]) <= 0.1 * atr and c1 < o1 and c > o:
            res.append("تویزر کف")
    else:
        upper = h - max(o, c)
        if upper >= 2 * body and upper >= 0.55 * rng and (h - c) / rng >= 0.6:
            res.append("پین‌بار")
        if c1 > o1 and c < o and c <= o1 and o >= c1 and body >= 0.3 * atr:
            res.append("انگالفینگ نزولی")
        if c2 > o2 and b2 >= 0.5 * atr and b1 <= 0.3 * b2 and c < o and c < (o2 + c2) / 2:
            res.append("ستارهٔ عصرگاهی")
        if abs(h - a["high"][pos - 1]) <= 0.1 * atr and c1 > o1 and c < o:
            res.append("تویزر سقف")
    for k in (2, 3):                                   # inside-bar breakout
        mh, ml = a["high"][pos - k], a["low"][pos - k]
        if mh - ml < atr:
            continue
        if all(a["high"][j] <= mh and a["low"][j] >= ml for j in range(pos - k + 1, pos)):
            if long and c > mh and c > o:
                res.append("شکست اینساید بار")
                break
            if not long and c < ml and c < o:
                res.append("شکست اینساید بار")
                break
    return res


def find_zone(df, ind, i, side):
    """(name, level) of a support (LONG) / resistance (SHORT) zone touched in the last 3 candles, or None."""
    a = ind["np"]
    n = len(df)
    pos = n + i
    c = a["close"][pos]
    long = side == "LONG"
    cands = [("کیجون", ind["kijun"].iloc[i]), ("MA50", ind["ma"][50].iloc[i])]
    cands.append(("لبهٔ بالای ابر", ind["top"].iloc[i]) if long else ("لبهٔ پایین ابر", ind["bot"].iloc[i]))
    for _, v in recent_pivots(ind, "lo" if long else "hi", pos, SWING_LOOKBACK):
        cands.append(("حمایت سوینگ" if long else "مقاومت سوینگ", v))
    for name, lvl in cands:
        if lvl is None or np.isnan(lvl):
            continue
        touched = False
        for j in (pos - 2, pos - 1, pos):
            aj = a["atr"][j]
            if long and lvl - ZONE_PIERCE_ATR * aj <= a["low"][j] <= lvl + ZONE_TOUCH_ATR * aj:
                touched = True
            if not long and lvl - ZONE_TOUCH_ATR * aj <= a["high"][j] <= lvl + ZONE_PIERCE_ATR * aj:
                touched = True
        if touched and ((long and c > lvl) or (not long and c < lvl)):
            return name, float(lvl)
    return None


# ---------------------- MA strategies ----------------------
def cross_count(ind, fast, mid, slow, i, long):
    """Number of fast-over-mid crosses (in the signal direction) since the trend started.
    The trend starts when BOTH fast and mid moved above (LONG) / below (SHORT) the filter MA."""
    f, m, s = ind["ma"][fast], ind["ma"][mid], ind["ma"][slow]
    count = 0
    for k in range(300):
        idx = i - k
        try:
            fv, mv, sv = f.iloc[idx], m.iloc[idx], s.iloc[idx]
            fp, mp = f.iloc[idx - 1], m.iloc[idx - 1]
        except IndexError:
            break
        if np.isnan(sv) or np.isnan(fp) or np.isnan(mp):
            break
        in_trend = (fv > sv and mv > sv) if long else (fv < sv and mv < sv)
        if not in_trend:
            break
        crossed_now = (fp <= mp and fv > mv) if long else (fp >= mp and fv < mv)
        if crossed_now:
            count += 1
    return count


def strat_ma_cross(ind, fast, mid, slow, i):
    f, m, s = ind["ma"][fast], ind["ma"][mid], ind["ma"][slow]
    if any(np.isnan(x) for x in (s.iloc[i], f.iloc[i - 1], m.iloc[i - 1])):
        return None
    if f.iloc[i - 1] <= m.iloc[i - 1] and f.iloc[i] > m.iloc[i] and f.iloc[i] > s.iloc[i] and m.iloc[i] > s.iloc[i]:
        if cross_count(ind, fast, mid, slow, i, True) <= MAX_CROSS:
            return "LONG"
    if f.iloc[i - 1] >= m.iloc[i - 1] and f.iloc[i] < m.iloc[i] and f.iloc[i] < s.iloc[i] and m.iloc[i] < s.iloc[i]:
        if cross_count(ind, fast, mid, slow, i, False) <= MAX_CROSS:
            return "SHORT"
    return None


def candle_structure(df, ind, i, side, tf):
    """15m: (almost) no wicks.  1h/4h: strong body, close near the extreme, small opposing wick, volume."""
    o, h, l, c = (df[k].iloc[i] for k in ("open", "high", "low", "close"))
    rng = h - l
    if rng <= 0:
        return False
    upper = (h - max(o, c)) / rng
    lower = (min(o, c) - l) / rng
    body = abs(c - o) / rng
    long = side == "LONG"
    if (c > o) != long:
        return False
    if tf == "15m":
        return upper <= WICK_MAX_15M and lower <= WICK_MAX_15M
    close_pos = (c - l) / rng if long else (h - c) / rng
    opp_wick = upper if long else lower
    if body < BODY_MIN_HTF or close_pos < CLOSE_POS_HTF or opp_wick > OPP_WICK_MAX_HTF:
        return False
    return df["volume"].iloc[i] >= VOLUME_MULT * df["volume"].iloc[i - 20:i].mean()


# kind, display name, side function, candle rule
STRATEGIES = [
    ("ma79", "میانگین متحرک MA7/MA9 روی MA99", lambda df, ind, i: strat_ma_cross(ind, 7, 9, 99, i), candle_structure),
    ("ma2550", "میانگین متحرک MA25/MA50 روی MA100", lambda df, ind, i: strat_ma_cross(ind, 25, 50, 100, i), None),
]


# ---------------------- Ichimoku (no moving averages) ----------------------
def crossed(a, b, i, window, down):
    for j in range(i - window + 1, i + 1):
        if down:
            if a.iloc[j - 1] >= b.iloc[j - 1] and a.iloc[j] < b.iloc[j]:
                return True
        else:
            if a.iloc[j - 1] <= b.iloc[j - 1] and a.iloc[j] > b.iloc[j]:
                return True
    return False


def ich_state(df, ind, i, side):
    """True when ALL Ichimoku conditions hold at candle i (negative index)."""
    short = side == "SHORT"
    c = df["close"]
    top, bot = ind["top"], ind["bot"]
    price = c.iloc[i]
    if np.isnan(top.iloc[i]) or np.isnan(top.iloc[i - 26]):
        return False
    if short and not price < bot.iloc[i]:
        return False
    if not short and not price > top.iloc[i]:
        return False
    if not adx_ok(ind, i, side, ADX_MIN_ICH):
        return False
    if short and not price < bot.iloc[i - 26]:
        return False
    if not short and not price > top.iloc[i - 26]:
        return False
    sa, sb = ind["sa_f"], ind["sb_f"]
    if np.isnan(sa.iloc[i]) or np.isnan(sb.iloc[i]):
        return False
    if short:
        if not sa.iloc[i] < sb.iloc[i]:
            return False
        if not any(sa.iloc[j] > sb.iloc[j] for j in range(i - ICH_FLIP_WINDOW, i)):
            return False
    else:
        if not sa.iloc[i] > sb.iloc[i]:
            return False
        if not any(sa.iloc[j] < sb.iloc[j] for j in range(i - ICH_FLIP_WINDOW, i)):
            return False
    tk, kj = ind["tenkan"], ind["kijun"]
    if short and not (tk.iloc[i] < kj.iloc[i] and crossed(tk, kj, i, ICH_EVENT_WINDOW, True)):
        return False
    if not short and not (tk.iloc[i] > kj.iloc[i] and crossed(tk, kj, i, ICH_EVENT_WINDOW, False)):
        return False
    return True


def ich_signal(df, ind, i):
    for side in ("SHORT", "LONG"):
        if ich_state(df, ind, i, side) and not ich_state(df, ind, i - 1, side):
            return side
    return None


def retest_pattern(df, ind, i, side):
    short = side == "SHORT"
    o, h, l, c = (df[k].iloc[i] for k in ("open", "high", "low", "close"))
    atr = ind["atr"].iloc[i]
    kj, top, bot = ind["kijun"].iloc[i], ind["top"].iloc[i], ind["bot"].iloc[i]
    if any(np.isnan(x) for x in (atr, kj, top, bot)):
        return None
    rng = h - l
    if rng <= 0:
        return None
    if not adx_ok(ind, i, side, ADX_MIN_ICH):
        return None
    sa, sb = ind["sa_f"].iloc[i], ind["sb_f"].iloc[i]
    if short:
        if not sa < sb or not c < min(kj, bot) or not (h - c) / rng >= CLOSE_POS:
            return None
    else:
        if not sa > sb or not c > max(kj, top) or not (c - l) / rng >= CLOSE_POS:
            return None
    if df["volume"].iloc[i] < VOLUME_MULT * df["volume"].iloc[i - 20:i].mean():
        return None
    touched = False
    for j in range(i - 2, i + 1):
        a = ind["atr"].iloc[j]
        if short:
            if df["high"].iloc[j] >= min(ind["kijun"].iloc[j], ind["bot"].iloc[j]) - RETEST_TOUCH_ATR * a:
                touched = True
        else:
            if df["low"].iloc[j] <= max(ind["kijun"].iloc[j], ind["top"].iloc[j]) + RETEST_TOUCH_ATR * a:
                touched = True
    if not touched:
        return None
    body = abs(c - o)
    o1, c1 = df["open"].iloc[i - 1], df["close"].iloc[i - 1]
    pattern = None
    if short:
        upper = h - max(o, c)
        if c < o and upper >= 2 * body and upper >= 0.5 * rng:
            pattern = "پین‌بار (رد شدن از سطح)"
        elif c1 > o1 and c < o and c <= o1 and o >= c1 and body >= 0.3 * atr:
            pattern = "انگالفینگ نزولی"
        elif c < o and c < df["low"].iloc[i - 4:i].min():
            pattern = "شکست ساختار (کف قبلی شکست)"
    else:
        lower = min(o, c) - l
        if c > o and lower >= 2 * body and lower >= 0.5 * rng:
            pattern = "پین‌بار (رد شدن از سطح)"
        elif c1 < o1 and c > o and c >= o1 and o <= c1 and body >= 0.3 * atr:
            pattern = "انگالفینگ صعودی"
        elif c > o and c > df["high"].iloc[i - 4:i].max():
            pattern = "شکست ساختار (سقف قبلی شکست)"
    if not pattern:
        return None
    if not any(ich_state(df, ind, j, side) for j in range(i - RETEST_WINDOW, i - 1)):
        return None
    return pattern


def retest_signal(df, ind, i):
    """(side, stop_loss, pattern) on the first candle where a valid retest + confirmation appears."""
    n = len(df)
    for side in ("SHORT", "LONG"):
        pat = retest_pattern(df, ind, i, side)
        if not pat or retest_pattern(df, ind, i - 1, side):
            continue
        entry = df["close"].iloc[i]
        atr = ind["atr"].iloc[i]
        if side == "SHORT":
            lvl = min(ind["kijun"].iloc[i], ind["bot"].iloc[i])
            sl = max(last_n(df["high"], i, 3).max(), lvl) + RETEST_SL_ATR * atr
            risk = sl - entry
        else:
            lvl = max(ind["kijun"].iloc[i], ind["top"].iloc[i])
            sl = min(last_n(df["low"], i, 3).min(), lvl) - RETEST_SL_ATR * atr
            risk = entry - sl
        if not risk > 0 or not room_ok(ind, n + i, side, entry, risk):
            continue
        return side, sl, pat
    return None


# ---------------------- NEW: candle structure at a zone ----------------------
def pattern_state(df, ind, i, side):
    long = side == "LONG"
    if trend_dir(df, ind, i) != (1 if long else -1):
        return None
    if not adx_ok(ind, i, side, ADX_MIN, rising=False):
        return None
    a = ind["np"]
    pos = len(df) + i
    if pos < 120 or a["volume"][pos] < VOLUME_MULT * a["volume"][pos - 20:pos].mean():
        return None
    pats = patterns_at(ind, i, side, len(df))
    if not pats:
        return None
    zone = find_zone(df, ind, i, side)
    if not zone:
        return None
    return pats, zone


def pattern_signal(df, ind, i):
    """(side, sl, patterns, zone) on the first candle where a valid structure appears at a zone."""
    n = len(df)
    a = ind["np"]
    for side in ("SHORT", "LONG"):
        st = pattern_state(df, ind, i, side)
        if not st or pattern_state(df, ind, i - 1, side):
            continue
        pats, (zname, zlvl) = st
        pos = n + i
        entry, atr = a["close"][pos], a["atr"][pos]
        if side == "LONG":
            sl = min(a["low"][pos - 2:pos + 1].min(), zlvl) - PATTERN_SL_ATR * atr
            risk = entry - sl
        else:
            sl = max(a["high"][pos - 2:pos + 1].max(), zlvl) + PATTERN_SL_ATR * atr
            risk = sl - entry
        if not risk > 0 or not room_ok(ind, pos, side, entry, risk):
            continue
        return side, sl, pats, (zname, zlvl)
    return None


# ---------------------- NEW: no-wick (marubozu) special candle ----------------------
def maru_state(df, ind, i):
    a = ind["np"]
    pos = len(df) + i
    if pos < 120:
        return None
    o, h, l, c = a["open"][pos], a["high"][pos], a["low"][pos], a["close"][pos]
    atr = a["atr"][pos]
    rng = h - l
    if np.isnan(atr) or atr <= 0 or rng <= 0:
        return None
    upper, lower, body = (h - max(o, c)) / rng, (min(o, c) - l) / rng, abs(c - o)
    if upper > WICK_MAX_15M or lower > WICK_MAX_15M or body < MARU_BODY_ATR * atr:
        return None
    if a["volume"][pos] < MARU_VOL_MULT * a["volume"][pos - 20:pos].mean():
        return None
    side = "LONG" if c > o else "SHORT"
    if not adx_ok(ind, i, side, ADX_MIN, rising=False):
        return None
    return side


def maru_signal(df, ind, i):
    side = maru_state(df, ind, i)
    if not side or maru_state(df, ind, i - 1) == side:      # skip the 2nd of two in a row (more extended)
        return None
    a = ind["np"]
    pos = len(df) + i
    o, c, atr = a["open"][pos], a["close"][pos], a["atr"][pos]
    mid = (o + c) / 2
    sl = mid - MARU_SL_ATR * atr if side == "LONG" else mid + MARU_SL_ATR * atr
    risk = abs(c - sl)
    if not risk > 0:
        return None
    return side, sl


# ---------------------- NEW: breakout + retest ----------------------
def bo_state(df, ind, i, side):
    """(level, breakout_index) if a broken swing level is being successfully retested at candle i."""
    long = side == "LONG"
    a = ind["np"]
    n = len(df)
    pos = n + i
    if pos < 120:
        return None
    o, h, l, c = a["open"][pos], a["high"][pos], a["low"][pos], a["close"][pos]
    atr = a["atr"][pos]
    rng = h - l
    if np.isnan(atr) or atr <= 0 or rng <= 0:
        return None
    if long and not (c > o and (c - l) / rng >= 0.6):
        return None
    if not long and not (c < o and (h - c) / rng >= 0.6):
        return None
    if not adx_ok(ind, i, side, ADX_MIN, rising=False):
        return None
    cl, vol = a["close"], a["volume"]
    for pidx, lvl in recent_pivots(ind, "hi" if long else "lo", pos, SWING_LOOKBACK + BO_WINDOW)[:8]:
        for b in range(max(pidx + PIV_R + 1, pos - BO_WINDOW), pos - 1):
            ab = a["atr"][b]
            if long:
                broke = cl[b] > lvl + BO_BREAK_ATR * ab and cl[b - 1] <= lvl + 0.1 * ab
            else:
                broke = cl[b] < lvl - BO_BREAK_ATR * ab and cl[b - 1] >= lvl - 0.1 * ab
            if not broke or vol[b] < BO_VOL_MULT * vol[b - 20:b].mean():
                continue
            if long:
                held = cl[b:pos + 1].min() > lvl - 0.3 * atr
                touched = any(a["low"][j] <= lvl + 0.5 * a["atr"][j] and a["low"][j] >= lvl - 0.8 * a["atr"][j]
                              for j in (pos - 2, pos - 1, pos))
                confirmed = c > lvl + 0.1 * atr
            else:
                held = cl[b:pos + 1].max() < lvl + 0.3 * atr
                touched = any(a["high"][j] >= lvl - 0.5 * a["atr"][j] and a["high"][j] <= lvl + 0.8 * a["atr"][j]
                              for j in (pos - 2, pos - 1, pos))
                confirmed = c < lvl - 0.1 * atr
            if held and touched and confirmed:
                return float(lvl), b
    return None


def bo_signal(df, ind, i):
    n = len(df)
    a = ind["np"]
    for side in ("SHORT", "LONG"):
        st = bo_state(df, ind, i, side)
        if not st or bo_state(df, ind, i - 1, side):
            continue
        lvl, b = st
        pos = n + i
        entry, atr = a["close"][pos], a["atr"][pos]
        if side == "LONG":
            sl = min(a["low"][pos - 2:pos + 1].min(), lvl) - 0.3 * atr
            risk = entry - sl
        else:
            sl = max(a["high"][pos - 2:pos + 1].max(), lvl) + 0.3 * atr
            risk = sl - entry
        if not risk > 0 or not room_ok(ind, pos, side, entry, risk):
            continue
        return side, sl, lvl, pos - b
    return None


# ---------------------- NEW: liquidity sweep ----------------------
def sweep_state(df, ind, i, side):
    """(level, equal_count) when price just took the liquidity beyond a swing point and closed back inside."""
    long = side == "LONG"
    a = ind["np"]
    pos = len(df) + i
    if pos < 120:
        return None
    o, h, l, c = a["open"][pos], a["high"][pos], a["low"][pos], a["close"][pos]
    atr = a["atr"][pos]
    rng = h - l
    if np.isnan(atr) or atr <= 0 or rng <= 0:
        return None
    if a["volume"][pos] < SWEEP_VOL_MULT * a["volume"][pos - 20:pos].mean():
        return None
    if not adx_ok(ind, i, side, ADX_MIN, rising=False):
        return None
    if long:
        if (c - l) / rng < 0.6 or (min(o, c) - l) < 0.5 * rng:
            return None
    else:
        if (h - c) / rng < 0.6 or (h - max(o, c)) < 0.5 * rng:
            return None
    pivots = recent_pivots(ind, "lo" if long else "hi", pos, SWEEP_LOOKBACK, min_age=SWEEP_MIN_AGE)
    for j, lvl in pivots:
        if long:
            pen = lvl - l
            intact = a["low"][j + 1:pos].min() >= lvl - 0.1 * atr if pos > j + 1 else True
            ok = SWEEP_MIN_ATR * atr <= pen <= SWEEP_MAX_ATR * atr and c > lvl
        else:
            pen = h - lvl
            intact = a["high"][j + 1:pos].max() <= lvl + 0.1 * atr if pos > j + 1 else True
            ok = SWEEP_MIN_ATR * atr <= pen <= SWEEP_MAX_ATR * atr and c < lvl
        if ok and intact:
            eq = sum(1 for _, v in pivots if abs(v - lvl) <= 0.25 * atr)
            return float(lvl), eq
    return None


def sweep_signal(df, ind, i):
    n = len(df)
    a = ind["np"]
    for side in ("SHORT", "LONG"):
        st = sweep_state(df, ind, i, side)
        if not st or sweep_state(df, ind, i - 1, side):
            continue
        lvl, eq = st
        pos = n + i
        entry, atr = a["close"][pos], a["atr"][pos]
        if side == "LONG":
            sl = a["low"][pos] - SWEEP_SL_ATR * atr
            risk = entry - sl
        else:
            sl = a["high"][pos] + SWEEP_SL_ATR * atr
            risk = sl - entry
        if not risk > 0 or not room_ok(ind, pos, side, entry, risk):
            continue
        return side, sl, lvl, eq
    return None


# ---------------------- higher timeframe ----------------------
def htf_trends(symbol, tf, ct):
    """Trend direction (+1/-1/0, None if unknown) of each higher timeframe at the moment candle ct closed."""
    out = []
    for t2 in HTF_MAP.get(tf, []):
        got = fetch(symbol, t2)
        if got is None:
            out.append(None)
            continue
        d2, i2 = got
        p = int(np.searchsorted(d2["close_time"].to_numpy(), ct, side="right")) - 1   # last candle closed by ct
        if p < 100:
            out.append(None)
            continue
        out.append(trend_dir(d2, i2, p - len(d2)))
    return out


# ---------------------- messages ----------------------
def fmt(x):
    return f"{x:.8g}"


def kabul_time(close_time):
    return datetime.fromtimestamp(close_time / 1000, tz=KABUL).strftime("%Y-%m-%d %H:%M")


def lev_text(stop_pct):
    lev = int(max(1, min(MAX_LEV, LEV_LOSS_PCT / max(stop_pct, 0.01))))
    return (f"⚙️ حداکثر لوریج منطقی: {lev}x (ضرر در استاپ ≈ {stop_pct * lev:.0f}% مارجین). "
            f"لوریج بالاتر = لیکوئید شدن قبل از استاپ!")


def build_message(c, symbol, tf, score, htf_line, special, conf_names, pump_note, zone_text):
    side = c["side"]
    emoji = "🟢" if side == "LONG" else "🔴"
    entry, sl, tps = c["entry"], c["sl"], c["tps"]
    risk_pct = abs(entry - sl) / entry * 100
    lines = []
    if c.get("badge"):
        lines.append(c["badge"])
    elif special:
        lines.append("🌟🌟 سیگنال ویژه (چند تأیید هم‌زمان) 🌟🌟")
    lines.append(f"{emoji} سیگنال {'لانگ (خرید)' if side == 'LONG' else 'شارت (فروش)'}")
    lines.append(f"ارز: {symbol}")
    lines.append(f"تایم‌فریم: {tf}")
    lines.append(f"📌 استراتژی: {c['name']}")
    lines.append(f"🔎 جزئیات: {c['detail']}")
    lines.append(f"بسته شدن کندل (وقت کابل): {kabul_time(c['ct'])}")
    lines.append(f"💰 قیمت ورود: {fmt(entry)}")
    lines.append(f"🛑 استاپ‌لاس ({c['sl_text']}): {fmt(sl)}  (ریسک {risk_pct:.2f}%)")
    lines.append(lev_text(risk_pct))
    for k, (t, lab) in enumerate(zip(tps, c["tp_labels"]), 1):
        lines.append(f"🎯 تارگت {k} ({lab}): {fmt(t)}")
    lines.append(f"📊 قدرت روند ADX: {c['adx']:.1f}")
    lines.append(f"🧭 جهت تایم‌فریم بالاتر: {htf_line}")
    lines.append(f"⭐ امتیاز کیفیت: {score}/7")
    if conf_names:
        lines.append("🤝 تلاقی با: " + " + ".join(conf_names))
    if pump_note:
        lines.append(pump_note)
    if zone_text:
        lines.append(zone_text)
    if c.get("tip"):
        lines.append(c["tip"])
    lines.append("⚠️ مدیریت سرمایه را فراموش نکن.")
    return "\n".join(lines)


def htf_line_text(tf, trends, side):
    want = 1 if side == "LONG" else -1
    parts = []
    for t2, tr in zip(HTF_MAP.get(tf, []), trends):
        parts.append(f"{t2} ❓" if tr is None else f"{t2} {'✅' if tr == want else '❌'}")
    return " | ".join(parts) if parts else "—"


# ---------------------- assembling signals ----------------------
def make_cand(kind, name, side, i, price, ct, adx, detail, sl, tps, tp_labels, sl_text, **extra):
    d = dict(kind=kind, name=name, side=side, i=i, entry=float(price), ct=int(ct), adx=float(adx),
             detail=detail, sl=float(sl), tps=[float(t) for t in tps], tp_labels=tp_labels, sl_text=sl_text)
    d.update(extra)
    return d


def r_cand(kind, name, side, i, price, ct, adx, detail, sl, sl_text, **extra):
    return make_cand(kind, name, side, i, price, ct, adx, detail, sl, r_targets(price, sl, side),
                     ["ریوارد 1 به 1", "ریوارد 1 به 2", "ریوارد 1 به 3"], sl_text, r_based=True, **extra)


def collect_candidates(df, ind, tf):
    n = len(df)
    cands = []
    for k in range(1, LOOKBACK[tf] + 1):
        i = -k
        ct = int(df["close_time"].iloc[i])
        price = df["close"].iloc[i]
        adx = ind["adx"].iloc[i]

        for kind, name, fn, rule in STRATEGIES:
            side = fn(df, ind, i)
            if not side:
                continue
            ok, adx_val = strength_ok(df, ind, i, side)
            if not ok or (rule and not rule(df, ind, i, side, tf)):
                continue
            sign = 1 if side == "LONG" else -1
            atr = ind["atr"].iloc[i]
            det = "کراس رو به بالا" if side == "LONG" else "کراس رو به پایین"
            cands.append(make_cand(kind, name, side, i, price, ct, adx_val, f"{det} (کراس اول یا دوم از شروع روند)",
                                   price - sign * ATR_STOP_MULT * atr, [price * (1 + sign * p) for p in TARGETS],
                                   ["5%", "10%", "15%"], "ATR"))

        if RETEST_ENABLED:
            rs = retest_signal(df, ind, i)
            if rs:
                side, sl, pat = rs
                cands.append(r_cand("ich_retest", "ایچیموکو - ریتست + کندل تأیید", side, i, price, ct, adx,
                                    f"کندل تأیید: {pat}", sl, "زیر/بالای ساختار"))

        side = ich_signal(df, ind, i)
        if side:
            sl = ind["top"].iloc[i] * (1 + SL_BUFFER) if side == "SHORT" else ind["bot"].iloc[i] * (1 - SL_BUFFER)
            cands.append(r_cand("ich_now", "ایچیموکو - ورود فوری (همهٔ شرط‌ها کامل)", side, i, price, ct, adx,
                                "بسته شدن بیرون ابر + تغییر رنگ ابر + کراس تنکان/کیجون + لگینگ اسپن بیرون ابر + ADX",
                                sl, "بالای ابر" if side == "SHORT" else "زیر ابر"))

        if PATTERN_ENABLED:
            ps = pattern_signal(df, ind, i)
            if ps:
                side, sl, pats, (zname, zlvl) = ps
                cands.append(r_cand("pattern", "ساختار کندل در ناحیهٔ ورود", side, i, price, ct, adx,
                                    f"{' + '.join(pats)} در ناحیهٔ {zname} ({fmt(zlvl)})", sl, "پشت ساختار"))

        if MARU_ENABLED and tf in MARU_TFS:
            ms = maru_signal(df, ind, i)
            if ms:
                side, sl = ms
                cands.append(r_cand("maru", "کندل بدون سایه (مومنتوم)", side, i, price, ct, adx,
                                    "کندل بزرگ بدون سایه با حجم بالا", sl, "وسط بدنهٔ کندل",
                                    badge="🔥🔥 سیگنال ویژه: کندل بدون سایه 🔥🔥", force_special=True,
                                    tip="💡 کندل بزرگ یعنی بخشی از حرکت انجام شده؛ با حجم کمتر وارد شو یا منتظر پولبک کوچک بمان."))

        if BO_ENABLED:
            bs = bo_signal(df, ind, i)
            if bs:
                side, sl, lvl, age = bs
                cands.append(r_cand("bo_retest", "بریک‌اوت + ریتست", side, i, price, ct, adx,
                                    f"شکست سطح {fmt(lvl)} با حجم ({age} کندل قبل)، بازگشت به سطح و تثبیت", sl, "پشت سطح شکسته"))

        if SWEEP_ENABLED:
            ss = sweep_signal(df, ind, i)
            if ss:
                side, sl, lvl, eq = ss
                eqt = f"، {eq} نقطهٔ هم‌سطح (لیکوئیدیتی بیشتر)" if eq >= 2 else ""
                what = "استاپ‌های زیر کف" if side == "LONG" else "استاپ‌های بالای سقف"
                cands.append(r_cand("sweep", "جمع‌آوری لیکوئیدیتی (Liquidity Sweep)", side, i, price, ct, adx,
                                    f"قیمت {what} {fmt(lvl)} را جمع کرد و برگشت{eqt}", sl,
                                    "پشت سایهٔ جمع‌آوری", need_htf=True))
    return cands


def finalize(symbol, tf, df, ind, cands):
    n = len(df)
    out = []
    by_group = {}
    for c in cands:
        by_group.setdefault((c["side"], c["i"]), []).append(c)
    for c in cands:
        side, i = c["side"], c["i"]
        status, pump_note = pump_status(df, ind, i, side)
        if status == "skip":
            continue
        if c.get("r_based"):
            mx = MAX_RISK_PCT.get(tf)
            if mx and abs(c["entry"] - c["sl"]) / c["entry"] * 100 > mx:
                continue
        trends = htf_trends(symbol, tf, c["ct"])
        want = 1 if side == "LONG" else -1
        aligned = [t == want for t in trends]
        if (HTF_REQUIRED.get(tf) or c.get("need_htf")) and not (aligned and aligned[0]):
            continue
        conf = [x["name"] for x in by_group[(side, i)] if x is not c]
        pos = n + i
        a = ind["np"]
        s_vol = a["volume"][pos] >= 1.5 * a["volume"][pos - 20:pos].mean()
        s_pat = c["kind"] in ("pattern", "ich_retest") or bool(patterns_at(ind, i, side, n))
        parts = [c["adx"] >= ADX_STRONG,
                 bool(aligned and aligned[0]),
                 bool(len(aligned) > 1 and aligned[1]),
                 bool(s_vol), bool(s_pat), status == "ok", bool(conf)]
        score = int(sum(parts))
        if score < MIN_SCORE.get(c["kind"], 0):
            continue
        special = bool(c.get("force_special")) or score >= SPECIAL_SCORE
        zone_text = ""
        if status == "warn":
            lo, hi = pullback_zone(ind, i, side, n)
            zone_text = (f"📍 پیشنهاد: قیمت قبلاً حرکت کرده؛ بهتر است منتظر پولبک به ناحیهٔ {fmt(lo)} تا {fmt(hi)} "
                         f"(۳۸ تا ۵۰٪ حرکت قبلی) بمانی. نصف حجم سر سیگنال و نصف در پولبک.")
        msg = build_message(c, symbol, tf, score, htf_line_text(tf, trends, side), special, conf, pump_note, zone_text)
        key = f"{symbol}|{tf}|{c['kind']}|{side}|{c['ct']}"
        meta = dict(symbol=symbol, tf=tf, kind=c["kind"], name=c["name"], side=side, entry=c["entry"], sl=c["sl"],
                    tps=c["tps"], ct=c["ct"], special=special, score=score)
        out.append({"key": key, "msg": msg, "meta": meta})
    return out


def scan_symbol(symbol, tf):
    got = fetch(symbol, tf)
    if got is None:
        return []
    df, ind = got
    return finalize(symbol, tf, df, ind, collect_candidates(df, ind, tf))


# ---------------------- state, outcomes, summary ----------------------
def load_state():
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            st = json.load(f)
    except Exception:
        st = {}
    st.setdefault("sent", {})
    st.setdefault("open", {})
    st.setdefault("done", [])
    st.setdefault("last_summary", "")
    return st


def save_state(state):
    cutoff = time.time() - 3 * 86400
    state["sent"] = {k: v for k, v in state["sent"].items() if v > cutoff}
    keep = time.time() - 14 * 86400
    state["done"] = [d for d in state["done"] if d["t"] > keep][-3000:]
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f)


def evaluate_open(sig, df, now_ms):
    """(resolved, result, best_target_reached) for one followed signal. Stop is assumed first when both hit in one candle."""
    side, sl, tps, ct = sig["side"], sig["sl"], sig["tps"], sig["ct"]
    sub = df[df["close_time"] > ct]
    best = 0
    for hi, lo in zip(sub["high"].to_numpy(), sub["low"].to_numpy()):
        if side == "LONG":
            if lo <= sl:
                return True, "SL", best
            hit = sum(hi >= t for t in tps)
        else:
            if hi >= sl:
                return True, "SL", best
            hit = sum(lo <= t for t in tps)
        best = max(best, int(hit))
        if best >= 3:
            return True, "TP3", best
    if (now_ms - ct) / 3.6e6 > OUTCOME_EXPIRE_H.get(sig["tf"], 72):
        return True, "EXP", best
    return False, "", best


def outcome_text(sig, res, best):
    head = f"{'🟢' if sig['side'] == 'LONG' else '🔴'} {sig['symbol']} ({sig['tf']}) - {sig['name']}"
    if res == "TP3":
        r = "✅ به تارگت ۳ رسید"
    elif res == "SL":
        r = "❌ استاپ خورد" if best == 0 else f"⚠️ تارگت {best} رسید و بعد استاپ خورد"
    else:
        r = f"⏳ منقضی شد (بالاترین تارگت: {best if best else 'هیچ'})"
    return f"📊 نتیجهٔ سیگنال ویژه\n{head}\n{r}"


def update_outcomes(state, tfs):
    if not TRACK_OUTCOMES:
        return 0
    now_ms = int(time.time() * 1000)
    resolved = 0
    for key, sig in list(state["open"].items()):
        if sig["tf"] not in tfs:
            continue
        got = fetch(sig["symbol"], sig["tf"])
        if got is None:
            continue
        done, res, best = evaluate_open(sig, got[0], now_ms)
        if not done:
            continue
        state["done"].append({"t": time.time(), "kind": sig["kind"], "tf": sig["tf"], "name": sig["name"],
                              "best": best, "res": res})
        del state["open"][key]
        resolved += 1
        if sig.get("special"):
            tg_send(outcome_text(sig, res, best))
    return resolved


def summary_text(state):
    cut = time.time() - SUMMARY_DAYS * 86400
    rows = {}
    for d in state["done"]:
        if d["t"] < cut:
            continue
        r = rows.setdefault((d["name"], d["tf"]), [0, 0, 0, 0])
        r[0] += 1
        r[1] += d["best"] >= 1
        r[2] += d["res"] == "TP3"
        r[3] += d["res"] == "SL" and d["best"] == 0
    if not rows:
        return None
    lines = [f"📈 خلاصهٔ عملکرد واقعی سیگنال‌ها ({SUMMARY_DAYS} روز اخیر)",
             "(تعداد | رسیدن به تارگت ۱ | رسیدن به تارگت ۳ | استاپ بدون هیچ تارگت)"]
    for (name, tf), (n, t1, t3, sl) in sorted(rows.items()):
        lines.append(f"• {name} [{tf}]: {n} سیگنال | {t1 / n * 100:.0f}% | {t3 / n * 100:.0f}% | {sl / n * 100:.0f}%")
    lines.append("این آمار از خود سیگنال‌های ربات است؛ هر چه تعداد بیشتر شود قابل‌اعتمادتر می‌شود.")
    return "\n".join(lines)


def maybe_daily_summary(state):
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if state.get("last_summary") == today:
        return
    state["last_summary"] = today
    txt = summary_text(state)
    if txt:
        tg_send(txt)


def safe_scan(symbol, tf):
    try:
        return scan_symbol(symbol, tf)
    except Exception as e:
        print("Scan error:", symbol, tf, e)
        return []


def scan_and_send(symbols, tfs, state):
    """Scan the given timeframes, send new signals, follow open ones. Returns how many signals were sent."""
    CANDLE_CACHE.clear()
    sent = state["sent"]
    jobs = [(s, tf) for tf in tfs for s in symbols]
    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(lambda a: safe_scan(*a), jobs))
    new = 0
    now_ms = int(time.time() * 1000)
    for sigs in results:
        for sg in sigs:
            key, msg, meta = sg["key"], sg["msg"], sg["meta"]
            if key in sent:
                continue
            age_min = (now_ms - meta["ct"]) / 60000
            if age_min > MAX_AGE_MIN.get(meta["tf"], 10 ** 9):
                continue
            if age_min >= 3:
                msg += f"\n⏱ تأخیر نسبت به بسته شدن کندل: {age_min:.0f} دقیقه"
            if tg_send(msg):
                sent[key] = time.time()
                state["open"][key] = meta
                new += 1
                time.sleep(0.4)
    try:
        done = update_outcomes(state, tfs)
        maybe_daily_summary(state)
    except Exception as e:
        print("Outcome tracking error:", e)
        done = 0
    print(time.strftime("%H:%M:%S"), f"scanned {','.join(tfs)} -> new signals sent: {new} | resolved: {done} "
          f"| open: {len(state['open'])}")
    return new


def due_timeframes(boundary_ts):
    due = ["15m"]
    if boundary_ts % 3600 == 0:
        due.append("1h")
    if boundary_ts % 14400 == 0:
        due.append("4h")
    return due


def main():
    if not TOKEN or not CHAT_ID:
        raise SystemExit("TELEGRAM_TOKEN or TELEGRAM_CHAT_ID secret is empty")
    if os.environ.get("TEST", "").lower() == "true":
        if not tg_send("✅ ربات سیگنال وصل شد و کار می‌کند."):
            raise SystemExit("Test message failed - fix the secrets and run again")
        print("Test message sent. (Test mode does not scan, to avoid duplicate signals.)")
        return

    loop_min = float(os.environ.get("LOOP_MINUTES", "0") or 0)
    state = load_state()
    symbols = load_symbols()
    scan_and_send(symbols, TIMEFRAMES, state)
    save_state(state)

    if loop_min > 0:
        deadline = time.time() + loop_min * 60
        last_b = int(time.time() // 900)
        print(f"Loop mode: watching candle closes for {loop_min:.0f} minutes")
        while time.time() < deadline and not TG_FATAL:
            now = time.time()
            b = int(now // 900)
            if b > last_b and now - b * 900 >= CLOSE_DELAY:
                last_b = b
                try:
                    scan_and_send(symbols, due_timeframes(b * 900), state)
                    save_state(state)
                except Exception as e:
                    print("Loop scan error:", e)
            time.sleep(3)
    if TG_FATAL:
        raise SystemExit("Telegram rejected the messages - check TELEGRAM_TOKEN / TELEGRAM_CHAT_ID")


if __name__ == "__main__":
    main()
