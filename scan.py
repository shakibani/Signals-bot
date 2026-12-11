# -*- coding: utf-8 -*-
"""
Crypto Signals -> Telegram   (runs free on GitHub Actions)

Each timeframe 15m / 1h / 4h is scanned and signalled separately, CLOSED candles only.

Strategies
  1) MA 7/9 + MA99    : MA7 crosses MA9 while both are above (LONG) / below (SHORT) MA99,
                        only the 1st or 2nd cross since the trend started.
                        15m  -> candle must have (almost) no wicks.
                        1h/4h-> candle structure must show strength (body, close position, opposing wick, volume).
  2) MA 25/50 + MA100 : same idea (1st or 2nd cross) on all timeframes.
  3) Ichimoku IMMEDIATE (all conditions, NO moving averages) - stop on the cloud, reward:risk 1:3.
  4) Ichimoku RETEST    (pullback to Kijun/cloud + confirmation candle) - stop on structure, 1:3.

Filters on every signal
  - trend strength: ADX >= min, ADX rising, ADX not exhausted (> ADX_MAX), DI in the signal direction
  - "already pumped/dumped" check: warns (or skips) when price already moved far / is far from MA50
  - signals older than MAX_AGE_MIN are dropped; the delay is printed in the message

Timing
  LOOP_MINUTES > 0 -> the job stays alive and scans the moment each candle closes (much less delay).
  LOOP_MINUTES = 0 -> one single scan (old behaviour).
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
ADX_MIN = 22               # MA strategies
ADX_MIN_ICH = 25           # Ichimoku strategies
ADX_STRONG = 35            # label "strong"
ADX_RISING = True          # ADX must be higher than 3 candles ago
ADX_MAX = 55               # above this the trend is usually exhausted -> skip (None = off)

# ---- MA strategies ----
MAX_CROSS = 2              # only the 1st or 2nd cross since the trend (MA above/below the filter MA) started
WICK_MAX_15M = 0.12        # 15m: each wick at most 12% of the candle range ("no wick" in practice)
BODY_MIN_HTF = 0.5         # 1h/4h: body at least 50% of the range
CLOSE_POS_HTF = 0.7        # 1h/4h: close in the top/bottom 30% of the range
OPP_WICK_MAX_HTF = 0.25    # 1h/4h: wick against the signal at most 25% of the range

# ---- Ichimoku ----
ICH_EVENT_WINDOW = 15      # Tenkan/Kijun cross must be within the last N candles
ICH_FLIP_WINDOW = 26       # cloud colour change must be within the last N candles
RR = 3.0                   # reward : risk = 1 : 3
SL_BUFFER = 0.001          # stop a tiny bit beyond the cloud edge (0.1 %)
MAX_RISK_PCT = {"15m": 6.0, "1h": 10.0, "4h": 15.0}   # skip if the stop is too far. None/0 = off

RETEST_ENABLED = True
RETEST_WINDOW = 20         # the full Ichimoku conditions must have been met within the last N candles
RETEST_TOUCH_ATR = 0.5     # candle must come within 0.5 ATR of Kijun/cloud edge
RETEST_SL_ATR = 0.3        # stop = beyond structure + 0.3 ATR
CLOSE_POS = 0.7            # confirmation candle closes in the top/bottom 30% of its range
MIN_ROOM_R = 2.0           # skip if the nearest swing level leaves less than 2R of room
SWING_LOOKBACK = 60

# ---- "already pumped / dumped" filter ----
PUMP_MODE = "warn_skip"    # "off" | "warn" (only a warning) | "warn_skip" (warn when mild, skip when extreme)
EXT_CANDLES = 30           # look at the last 30 candles
EXT_WARN_ATR, EXT_SKIP_ATR = 8.0, 14.0     # move of the last 30 candles measured in ATR
DIST_WARN_ATR, DIST_SKIP_ATR = 4.0, 7.0    # distance from MA50 in ATR
CANDLE_WARN_ATR, CANDLE_SKIP_ATR = 3.0, 5.0  # size of the signal candle in ATR

# ---- leverage hint shown in every message ----
LEV_LOSS_PCT = 50          # loss at the stop is about 50% of the margin (liquidation ~2x further away)
MAX_LEV = 25

# ---- timing ----
CLOSE_DELAY = 8            # seconds to wait after a candle closes before scanning
MAX_AGE_MIN = {"15m": 30, "1h": 75, "4h": 240}   # drop signals older than this (minutes)
# ====================================================

BINANCE = "https://data-api.binance.vision"
BYBIT = "https://api.bybit.com"
KABUL = timezone(timedelta(hours=4, minutes=30))
STABLES = {"USDC", "FDUSD", "TUSD", "USDP", "BUSD", "DAI", "EUR", "EURI", "AEUR", "USD1", "XUSD", "UST", "USDE"}
session = requests.Session()

TG_FATAL = False   # set to True when Telegram permanently rejects us (bad token / chat id)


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
            if r.status_code in (400, 401, 403, 404):   # permanent problem, do not retry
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
    span_a_f = (tenkan + kijun) / 2                                   # not shifted = colour of the cloud ahead
    span_b_f = (h.rolling(52).max() + l.rolling(52).min()) / 2
    span_a = span_a_f.shift(26)                                       # cloud as drawn under the candles
    span_b = span_b_f.shift(26)
    ind["tenkan"], ind["kijun"] = tenkan, kijun
    ind["sa_f"], ind["sb_f"] = span_a_f, span_b_f
    ind["top"] = pd.concat([span_a, span_b], axis=1).max(axis=1)
    ind["bot"] = pd.concat([span_a, span_b], axis=1).min(axis=1)
    ind["adx"], ind["pdi"], ind["mdi"], ind["atr"] = adx_calc(df)
    return ind


# ---------------------- trend strength ----------------------
def adx_ok(ind, i, side, min_adx):
    """ADX strong enough, rising, not exhausted, and DI points in the signal direction."""
    adx = ind["adx"].iloc[i]
    if np.isnan(adx) or adx < min_adx:
        return False
    if ADX_MAX and adx > ADX_MAX:
        return False
    if ADX_RISING and not adx > ind["adx"].iloc[i - 3]:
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
    if (c > o) != long:                                   # candle colour must agree with the signal
        return False
    if tf == "15m":
        return upper <= WICK_MAX_15M and lower <= WICK_MAX_15M
    close_pos = (c - l) / rng if long else (h - c) / rng
    opp_wick = upper if long else lower
    if body < BODY_MIN_HTF or close_pos < CLOSE_POS_HTF or opp_wick > OPP_WICK_MAX_HTF:
        return False
    return df["volume"].iloc[i] >= VOLUME_MULT * df["volume"].iloc[i - 20:i].mean()


# name, side function, candle rule (or None)
STRATEGIES = [
    ("MA 7/9 + MA99", lambda df, ind, i: strat_ma_cross(ind, 7, 9, 99, i), candle_structure),
    ("MA 25/50 + MA100", lambda df, ind, i: strat_ma_cross(ind, 25, 50, 100, i), None),
]


# ---------------------- Ichimoku IMMEDIATE (no moving averages) ----------------------
def crossed(a, b, i, window, down):
    """Did series a cross series b (down or up) at any of the last `window` candles ending at i?"""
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

    # a) candle closed outside the cloud
    if short and not price < bot.iloc[i]:
        return False
    if not short and not price > top.iloc[i]:
        return False

    # e) trend strength
    if not adx_ok(ind, i, side, ADX_MIN_ICH):
        return False

    # d) Chikou (today's close drawn 26 candles back) is outside the cloud
    if short and not price < bot.iloc[i - 26]:
        return False
    if not short and not price > top.iloc[i - 26]:
        return False

    # b) cloud colour flip (green->red for SHORT, red->green for LONG) inside the window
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

    # c) Tenkan x Kijun cross in the right direction
    tk, kj = ind["tenkan"], ind["kijun"]
    if short and not (tk.iloc[i] < kj.iloc[i] and crossed(tk, kj, i, ICH_EVENT_WINDOW, True)):
        return False
    if not short and not (tk.iloc[i] > kj.iloc[i] and crossed(tk, kj, i, ICH_EVENT_WINDOW, False)):
        return False
    return True


def ich_signal(df, ind, i):
    """Fires only on the candle where the LAST missing condition got completed."""
    for side in ("SHORT", "LONG"):
        if ich_state(df, ind, i, side) and not ich_state(df, ind, i - 1, side):
            return side
    return None


# ---------------------- Ichimoku RETEST ----------------------
def retest_pattern(df, ind, i, side):
    """Name of the confirmation pattern at candle i if a valid retest is happening, else None."""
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

    # cloud colour still agrees; candle closed beyond the Kijun AND the cloud (re-acceptance)
    sa, sb = ind["sa_f"].iloc[i], ind["sb_f"].iloc[i]
    if short:
        if not sa < sb:
            return None
        if not c < min(kj, bot):
            return None
        if not (h - c) / rng >= CLOSE_POS:
            return None
    else:
        if not sa > sb:
            return None
        if not c > max(kj, top):
            return None
        if not (c - l) / rng >= CLOSE_POS:
            return None

    if df["volume"].iloc[i] < VOLUME_MULT * df["volume"].iloc[i - 20:i].mean():
        return None

    # price touched the Kijun / cloud edge in the last 3 candles
    touched = False
    for j in range(i - 2, i + 1):
        a = ind["atr"].iloc[j]
        if short:
            lvl = min(ind["kijun"].iloc[j], ind["bot"].iloc[j])
            if df["high"].iloc[j] >= lvl - RETEST_TOUCH_ATR * a:
                touched = True
        else:
            lvl = max(ind["kijun"].iloc[j], ind["top"].iloc[j])
            if df["low"].iloc[j] <= lvl + RETEST_TOUCH_ATR * a:
                touched = True
    if not touched:
        return None

    # confirmation candle structure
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

    # context: the full Ichimoku conditions were met recently (the breakout this retest belongs to)
    if not any(ich_state(df, ind, j, side) for j in range(i - RETEST_WINDOW, i - 1)):
        return None
    return pattern


def retest_signal(df, ind, i):
    """Returns (side, stop_loss, pattern) on the first candle where a valid retest + confirmation appears."""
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
            sup = df["low"].iloc[i - SWING_LOOKBACK:i].min()
            if not risk > 0 or (sup < entry and entry - sup < MIN_ROOM_R * risk):
                continue
        else:
            lvl = max(ind["kijun"].iloc[i], ind["top"].iloc[i])
            sl = min(last_n(df["low"], i, 3).min(), lvl) - RETEST_SL_ATR * atr
            risk = entry - sl
            res = df["high"].iloc[i - SWING_LOOKBACK:i].max()
            if not risk > 0 or (res > entry and res - entry < MIN_ROOM_R * risk):
                continue
        return side, sl, pat
    return None


# ---------------------- messages ----------------------
def fmt(x):
    return f"{x:.8g}"


def kabul_time(close_time):
    return datetime.fromtimestamp(close_time / 1000, tz=KABUL).strftime("%Y-%m-%d %H:%M")


def lev_text(stop_pct):
    """Leverage hint: loss at the stop ~ LEV_LOSS_PCT % of the margin, so liquidation comes well after the stop."""
    lev = int(max(1, min(MAX_LEV, LEV_LOSS_PCT / max(stop_pct, 0.01))))
    return (f"⚙️ حداکثر لوریج منطقی: {lev}x (ضرر در استاپ ≈ {stop_pct * lev:.0f}% مارجین). "
            f"لوریج بالاتر = لیکوئید شدن قبل از استاپ!")


def build_message(symbol, tf, name, side, entry, atr, adx_val, close_time):
    sign = 1 if side == "LONG" else -1
    emoji = "🟢" if side == "LONG" else "🔴"
    sl = entry - sign * ATR_STOP_MULT * atr
    t = [entry * (1 + sign * p) for p in TARGETS]
    power = "قوی 💪" if adx_val >= ADX_STRONG else "متوسط"
    return (
        f"{emoji} سیگنال {'لانگ (خرید)' if side == 'LONG' else 'شارت (فروش)'}\n"
        f"ارز: {symbol}\n"
        f"تایم‌فریم: {tf}\n"
        f"استراتژی: {name}\n"
        f"بسته شدن کندل (وقت کابل): {kabul_time(close_time)}\n"
        f"قیمت ورود: {fmt(entry)}\n"
        f"🎯 تارگت 1 (5%): {fmt(t[0])}\n"
        f"🎯 تارگت 2 (10%): {fmt(t[1])}\n"
        f"🎯 تارگت 3 (15%): {fmt(t[2])}\n"
        f"🛑 استاپ‌لاس (ATR): {fmt(sl)}\n"
        f"{lev_text(abs(entry - sl) / entry * 100)}\n"
        f"قدرت روند ADX: {adx_val:.1f} ({power})\n"
        f"⚠️ مدیریت سرمایه را فراموش نکن."
    )


def build_message_retest(symbol, tf, side, entry, sl, adx_val, close_time, pattern):
    sign = 1 if side == "LONG" else -1
    emoji = "🟢" if side == "LONG" else "🔴"
    risk = abs(entry - sl)
    tps = [entry + sign * risk * k for k in (1, 2, RR)]
    risk_pct = risk / entry * 100
    return (
        f"{emoji} سیگنال {'لانگ (خرید)' if side == 'LONG' else 'شارت (فروش)'} - ✅ ریتست + کندل تأیید\n"
        f"ارز: {symbol}\n"
        f"تایم‌فریم: {tf}\n"
        f"کندل تأیید: {pattern}\n"
        f"بسته شدن کندل (وقت کابل): {kabul_time(close_time)}\n"
        f"قیمت ورود: {fmt(entry)}\n"
        f"🛑 استاپ‌لاس (زیر/بالای ساختار): {fmt(sl)}  (ریسک {risk_pct:.2f}%)\n"
        f"{lev_text(risk_pct)}\n"
        f"🎯 تارگت 1 (ریوارد 1 به 1): {fmt(tps[0])}\n"
        f"🎯 تارگت 2 (ریوارد 1 به 2): {fmt(tps[1])}\n"
        f"🎯 تارگت اصلی (ریوارد 1 به 3): {fmt(tps[2])}  ({risk_pct * RR:.2f}%)\n"
        f"قدرت روند ADX: {adx_val:.1f}\n"
        f"💡 پیشنهاد: در تارگت 1 نصف را ببند و استاپ را به قیمت ورود بیاور.\n"
        f"⚠️ مدیریت سرمایه را فراموش نکن."
    )


def build_message_ich(symbol, tf, side, entry, sl, adx_val, close_time):
    sign = 1 if side == "LONG" else -1
    emoji = "🟢" if side == "LONG" else "🔴"
    risk = abs(entry - sl)
    tps = [entry + sign * risk * k for k in (1, 2, RR)]
    risk_pct = risk / entry * 100
    return (
        f"{emoji} سیگنال {'لانگ (خرید)' if side == 'LONG' else 'شارت (فروش)'} - ⚡ ورود فوری (ایچیموکو کامل)\n"
        f"ارز: {symbol}\n"
        f"تایم‌فریم: {tf}\n"
        f"بسته شدن کندل (وقت کابل): {kabul_time(close_time)}\n"
        f"قیمت ورود: {fmt(entry)}\n"
        f"🛑 استاپ‌لاس ({'بالای' if side == 'SHORT' else 'زیر'} ابر): {fmt(sl)}  (ریسک {risk_pct:.2f}%)\n"
        f"{lev_text(risk_pct)}\n"
        f"🎯 تارگت 1 (ریوارد 1 به 1): {fmt(tps[0])}\n"
        f"🎯 تارگت 2 (ریوارد 1 به 2): {fmt(tps[1])}\n"
        f"🎯 تارگت اصلی (ریوارد 1 به 3): {fmt(tps[2])}  ({risk_pct * RR:.2f}%)\n"
        f"قدرت روند ADX: {adx_val:.1f}\n"
        f"✅ شرایط: بسته شدن بیرون ابر، تغییر رنگ ابر، کراس تنکان/کیجون، لگینگ اسپن بیرون ابر، ADX\n"
        f"⚠️ مدیریت سرمایه را فراموش نکن."
    )


# ---------------------- scanning ----------------------
def scan_symbol(symbol, tf):
    df = get_candles(symbol, tf)
    if df is None:
        return []
    ind = prepare(df)
    out = []

    def add(key, msg, side, i):
        status, note = pump_status(df, ind, i, side)
        if status == "skip":
            return
        if note:
            msg += "\n" + note
        out.append((key, msg))

    for k in range(1, LOOKBACK[tf] + 1):
        i = -k
        ct = int(df["close_time"].iloc[i])
        price = df["close"].iloc[i]

        for name, fn, candle_rule in STRATEGIES:
            side = fn(df, ind, i)
            if not side:
                continue
            ok, adx_val = strength_ok(df, ind, i, side)
            if not ok:
                continue
            if candle_rule and not candle_rule(df, ind, i, side, tf):
                continue
            key = f"{symbol}|{tf}|{name}|{side}|{ct}"
            add(key, build_message(symbol, tf, name, side, price, ind["atr"].iloc[i], adx_val, ct), side, i)

        if RETEST_ENABLED:
            rs = retest_signal(df, ind, i)
            if rs:
                r_side, r_sl, r_pat = rs
                r_risk = abs(r_sl - price) / price * 100
                r_max = MAX_RISK_PCT.get(tf)
                if not (r_max and r_risk > r_max):
                    key = f"{symbol}|{tf}|Ichimoku Retest|{r_side}|{ct}"
                    add(key, build_message_retest(symbol, tf, r_side, price, r_sl,
                                                  ind["adx"].iloc[i], ct, r_pat), r_side, i)

        side = ich_signal(df, ind, i)
        if side:
            if side == "SHORT":
                sl = ind["top"].iloc[i] * (1 + SL_BUFFER)
            else:
                sl = ind["bot"].iloc[i] * (1 - SL_BUFFER)
            risk_pct = abs(sl - price) / price * 100
            max_risk = MAX_RISK_PCT.get(tf)
            if max_risk and risk_pct > max_risk:
                continue
            key = f"{symbol}|{tf}|Ichimoku Strict|{side}|{ct}"
            add(key, build_message_ich(symbol, tf, side, price, sl, ind["adx"].iloc[i], ct), side, i)
    return out


def load_state():
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"sent": {}}


def save_state(state):
    cutoff = time.time() - 3 * 86400
    state["sent"] = {k: v for k, v in state["sent"].items() if v > cutoff}
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f)


def safe_scan(symbol, tf):
    try:
        return scan_symbol(symbol, tf)
    except Exception as e:
        print("Scan error:", symbol, tf, e)
        return []


def scan_and_send(symbols, tfs, state):
    """Scan the given timeframes, send new signals, return how many were sent."""
    sent = state["sent"]
    jobs = [(s, tf) for tf in tfs for s in symbols]
    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(lambda a: safe_scan(*a), jobs))
    new = 0
    now_ms = int(time.time() * 1000)
    for sigs in results:
        for key, msg in sigs:
            if key in sent:
                continue
            parts = key.split("|")
            tf, ct = parts[1], int(parts[-1])
            age_min = (now_ms - ct) / 60000
            if age_min > MAX_AGE_MIN.get(tf, 10 ** 9):      # too old to be useful
                continue
            if age_min >= 3:
                msg += f"\n⏱ تأخیر نسبت به بسته شدن کندل: {age_min:.0f} دقیقه"
            if tg_send(msg):
                sent[key] = time.time()
                new += 1
                time.sleep(0.4)
    print(time.strftime("%H:%M:%S"), f"scanned {','.join(tfs)} -> new signals sent: {new}")
    return new


def due_timeframes(boundary_ts):
    """Which timeframes just closed at this 15-minute boundary (UTC epoch seconds)."""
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
    scan_and_send(symbols, TIMEFRAMES, state)        # catch-up scan (also the only scan when not looping)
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
