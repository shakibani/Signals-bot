# -*- coding: utf-8 -*-
"""
Crypto Signals -> Telegram   (runs free on GitHub Actions)

Timeframes 15m / 1h / 4h / 1d, each scanned and signalled separately, ONLY on the candle that just closed.
Every message says which strategy produced it, with entry, stop and targets.

Strategies
  ma725     MA7 x MA25 + MA99     trend -> FIRST cross beyond MA99 -> support/resistance zone broken -> zone retested
                                  -> candle structure confirms
  ma2550    MA25 x MA50 + MA100   same sequence
  ich       Ichimoku (own rules, no MAs): candle closes outside the cloud + candle structure, trend not exhausted
  pattern   Candle structure at a zone (Kijun, cloud edge, MA50, swing support/resistance)
  bo_retest Breakout + retest     a swing level is broken with volume, price returns to it and holds
  sweep     Liquidity sweep       stops beyond a swing point are taken, price closes back, NEXT candle confirms
  maru      No-wick candle        big momentum candle, near MA25/MA50, trend not exhausted

Filters on every signal
  - trend strength (ADX, DI direction) and "not ranging" (flat MA50, choppy price, inside the cloud)
  - "end of trend" check (RSI extreme, ADX rolling over, price too extended)
  - room to the next support/resistance (no LONG right under resistance, no SHORT right above support)
  - Fibonacci: a pullback deeper than 78.6% is rejected, 38.2-61.8% earns a quality point,
    target 3 is capped at the 1.618 extension when that is closer than 3R
  - higher-timeframe direction (15m MUST agree with 1h)
  - quality score 0-8; the SPECIAL label is only given to strategies whose REAL results (tracked by the bot)
    have proven good
Every sent signal is followed until target/stop; a daily summary shows the real performance per strategy.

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

TIMEFRAMES = ["15m", "1h", "2h", "4h", "1d"]   # 5m is off (BOS on 5m: 813 signals, 81% stopped out)
LOOKBACK = {"5m": 1, "15m": 1, "1h": 1, "2h": 1, "4h": 1, "1d": 1}   # only the candle that just closed (no old candles)
TOP_N = 150
VOLUME_MULT = 1.0
MA_TYPE = "SMA"
STATE_FILE = "state.json"

# ---- trend strength ----
ADX_MIN = 22
ADX_MIN_ICH = 25
ADX_STRONG = 30            # +1 quality point
ADX_RISING = True
ADX_MAX = 55               # above this the trend is usually exhausted (None = off)

# ---- ranging market filter (not applied to Ichimoku / no-wick candle, which have their own rules) ----
RANGE_SLOPE_ATR = 1.0      # MA50 moved less than 1 ATR in 10 candles -> flat
RANGE_ER = 0.25            # Kaufman efficiency ratio over 20 candles below this -> choppy
# a market is "ranging" when: inside the cloud (counts 2) + flat MA50 (1) + choppy (1) >= 2

# ---- end of trend ----
RSI_MAX_LONG, RSI_MIN_SHORT = 78, 22
ADX_PEAK_MIN, ADX_ROLLOVER = 35, 4   # (Ichimoku / no-wick only) ADX peaked >= 35 and fell by 4

# ---- higher-timeframe direction ----
HTF_MAP = {"5m": ["15m", "1h"], "15m": ["1h", "4h"], "1h": ["4h", "1d"], "2h": ["4h", "1d"], "4h": ["1d"], "1d": []}
HTF_REQUIRED = {"5m": True, "15m": True, "1h": False, "2h": False, "4h": False, "1d": False}

# ---- sequence for the moving-average strategies ----
CROSS_WINDOW = 40          # the first cross must be within the last 40 candles
ZONE_BREAK_WINDOW = 15     # the support/resistance break must be within +-15 candles of the cross

# ---- levels, stops, targets ----
TARGET_R = (1.0, 2.0, 3.0)      # targets = 1R / 2R / 3R from the stop distance (all strategies)
MAX_RISK_PCT = {"5m": 2.0, "15m": 3.0, "1h": 4.0, "2h": 5.0, "4h": 6.0, "1d": 8.0}   # skip if the stop is farther than this   # skip if the stop is too far (0/None = off)
MIN_ROOM_R = 2.0           # room to the next swing level must be >= 2R ...
NEAR_SR_ATR = 1.0          # ... and at least 1 ATR
SR_LOOKBACK = 120
SWING_LOOKBACK = 120
PIV_L, PIV_R = 3, 3

# ---- candle structure at a zone ----
PATTERN_ENABLED = True
ZONE_TOUCH_ATR = 0.5
ZONE_PIERCE_ATR = 1.0
PATTERN_SL_ATR = 0.3

# ---- Ichimoku ----
ICH_ENABLED = False         # Ichimoku removed (0 of 14 signals reached a target)
ICH_EXIT_WINDOW = 8        # price must have been inside/other side of the cloud within the last 8 candles
ICH_MAX_DIST_ATR = 3.0     # and still be close to the cloud edge (not extended)
ICH_MIN_THICK_ATR = 0.8    # thin cloud = range -> no signal
ICH_SL_ATR = 0.3

# ---- moving averages: signal only on the FIRST cross, not when price is already far from the MA ----
MA_CONTEXT = 20            # the 20 candles before the cross must have been on the other side of the MA
MA_CONTEXT_MIN = 16        # at least 16 of those 20 closes (the candle just before must be one of them)
MA_MAX_DIST_ATR = 3.0      # skip when the close is more than 3 ATR away from the slow MA
FC_BODY_ATR = 0.8          # first-cross candle: body >= 0.8 ATR, closes in the right 40% of its range
FC_VOL_MULT = 1.2
FC_MAX_DIST_ATR = 1.5      # ... and closes at most 1.5 ATR beyond the MA
FC_MAX_BODY_ATR = 4.0      # ... but is not a giant candle (> 4 ATR body)

# ---- BOS + pullback (5m and 15m) ----
BOS_ENABLED = True
BOS_TFS = ("15m",)
BOS_LOOKBACK = 12          # break the high/low of the previous 12 candles
BOS_VOL_MULT = 1.3         # volume vs the average of the previous 20 candles
BOS_BODY_ATR = 0.8
BOS_RSI_LONG = (52, 78)    # RSI must support the move (and not be exhausted)
BOS_RSI_SHORT = (22, 48)
BOS_PB_WINDOW = 15         # the first pullback must come within 15 candles of the break
BOS_SL_ATR = 0.3
ONLY_BOS_TFS = ("5m",)     # on these timeframes only the BOS strategy runs

# ---- MA100: rejection or break + retest, on every timeframe ----
MA100_ENABLED = True
ADX_MIN_MA100 = 20
MA100_TOUCH_ATR = 0.5      # the wick reaches within 0.5 ATR of MA100 ...
MA100_PIERCE_ATR = 1.0     # ... and may pierce it by up to 1 ATR
MA100_BREAK_WINDOW = 15    # the break must be within the last 15 candles
MA100_SL_ATR = 0.3

# ---- START OF MOVE: first strong candle after a range or after a fall (long) / after a rally (short) ----
START_ENABLED = True
START_TFS = ("1h", "2h", "4h", "1d")
START_BASE = 20            # at least 20 quiet candles before it
START_RANGE_ATR = 5.0      # range base: the last 20 candles fit inside 5 ATR
START_BODY_ATR = 1.8       # body of the start candle >= 1.8 ATR
START_VOL_MULT = 2.0
START_CLOSE_POS = 0.70     # closes in the top (long) / bottom (short) 30% of the candle
START_FIRST_BODY_ATR = 1.5 # "first": no same-direction candle this big in the previous 20 candles
START_MAX_EXT_ATR = 10.0   # the close may not be more than 10 ATR beyond the base edge (not late)
START_MOVE_ATR = 4.0       # reversal: the prior fall/rally was at least 4 ATR ...
START_NEAR_ATR = 3.5       # ... and price is still within 3.5 ATR of its extreme
START_MAX_CANDLE_ATR = 12.0 # a giant candle (>12 ATR) means the move already happened
START_SL_MAX_ATR = 3.0

# ---- no-wick candle ----
MARU_ENABLED = False        # no-wick candle disabled (85% stopped out)
MARU_TFS = ("15m", "1h")
WICK_MAX = 0.12
MARU_BODY_ATR = 1.2
MARU_VOL_MULT = 1.5
MARU_SL_ATR = 0.3
MARU_OPEN_MA25_ATR = 1.5   # the candle must START near MA25 ...
MARU_CLOSE_MA50_ATR = 3.5  # ... and not end far from MA50

# ---- breakout + retest ----
BO_ENABLED = True
BO_WINDOW = 25
BO_VOL_MULT = 1.2
BO_BREAK_ATR = 0.2

# ---- liquidity sweep (confirmed by the next candle) ----
SWEEP_ENABLED = True
SWEEP_MIN_AGE = 5
SWEEP_MIN_ATR, SWEEP_MAX_ATR = 0.1, 2.5
SWEEP_VOL_MULT = 1.3
SWEEP_SL_ATR = 0.3

# ---- quality score (0-8) and the SPECIAL label ----
SPECIAL_SCORE = 6
MIN_SCORE = {"bospb": 5, "ma100": 4, "ma725": 4, "ma2550": 4, "ich": 4, "pattern": 4, "bo_retest": 4, "sweep": 4, "maru": 4, "start": 4}   # raise to 5 for even fewer signals
DAILY_SIGNAL_CAP = 0       # 0 = no limit: every signal that passes the quality filters is sent
BLOCK_HOURS = 6
BLOCK_CAP = 0              # 0 = no limit (kept only as an optional switch)
SPECIAL_MIN_N = 15         # a strategy earns the special label only after 15 tracked signals ...
SPECIAL_MIN_TP1 = 0.60     # ... with >= 60% reaching target 1 ...
SPECIAL_MAX_SL = 0.35      # ... and <= 35% stopped out without any target
SPECIAL_DAYS = 14

# ---- "already pumped / dumped" filter ----
PUMP_MODE = "warn_skip"
EXT_CANDLES = 30
EXT_WARN_ATR, EXT_SKIP_ATR = 8.0, 14.0
DIST_WARN_ATR, DIST_SKIP_ATR = 4.0, 7.0
CANDLE_WARN_ATR, CANDLE_SKIP_ATR = 3.0, 5.0

LEV_LOSS_PCT = 50
MAX_LEV = 25

# ---- outcome tracking ----
TRACK_OUTCOMES = True
OUTCOME_EXPIRE_H = {"5m": 12, "15m": 24, "1h": 72, "2h": 120, "4h": 168, "1d": 336}
SUMMARY_DAYS = 7

# ---- confirmation + entry on a LOWER timeframe (the signal is kept; it is released when the lower TF confirms) ----
CONFIRM_ENABLED = True
CONFIRM_MAP = {"1h": "5m", "2h": "15m", "4h": "15m", "1d": "1h"}
CONFIRM_WAIT_MIN = {"1h": 90, "2h": 180, "4h": 360, "1d": 720}   # after this, an unconfirmed signal is sent anyway (if still valid)
CONFIRM_MAX_CHASE_PCT = 1.5   # do not enter if price already ran more than 1.5% beyond the original entry
CONFIRM_MIN_RISK_ATR = 1.0    # refined stop is at least 1 lower-TF ATR away
LOW_TF_MIN = {"5m": 5, "15m": 15, "1h": 60}

# ---- strategy x timeframe filter (based on the bot's real tracked results) ----
KIND_TFS = {"pattern": ("15m",), "bo_retest": ("15m",), "ma100": ("15m",), "bospb": ("15m",)}
START_RANGE_TFS = ("1h",)      # "start of move: range exit" only on 1h (2h: 10%, 4h: 0% reached target 1)
MA100_REJECT_ENABLED = False   # MA100 rejection: 454 signals, 73% stopped out

# ---- timing ----
CLOSE_DELAY = 8
MAX_AGE_MIN = {"5m": 4, "15m": 10, "1h": 20, "2h": 30, "4h": 40, "1d": 90}   # signals are always for the candle that just closed
# ====================================================

BINANCE = "https://data-api.binance.vision"
BYBIT = "https://api.bybit.com"
KABUL = timezone(timedelta(hours=4, minutes=30))
STABLES = {"USDC", "FDUSD", "TUSD", "USDP", "BUSD", "DAI", "EUR", "EURI", "AEUR", "USD1", "XUSD", "UST", "USDE"}
session = requests.Session()

TG_FATAL = False
CANDLE_CACHE = {}
PROVEN = {}                # kind -> (n, tp1 rate), strategies allowed to carry the SPECIAL label

PULLBACK_KINDS = {"ma725", "ma2550", "pattern", "bo_retest", "ma100"}
NO_RANGE_FILTER = {"ich", "maru", "start", "bospb", "ma100"}
EOT_ADX_KINDS = {"ich", "maru"}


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
    return df[df["close_time"] < now_ms].reset_index(drop=True)


def fetch(symbol, tf):
    """(df, indicators) for a symbol/timeframe, cached during one scan cycle. None if unavailable."""
    key = (symbol, tf)
    if key not in CANDLE_CACHE:
        df = get_candles(symbol, tf)
        CANDLE_CACHE[key] = (df, prepare(df)) if df is not None and len(df) >= 150 else None
    return CANDLE_CACHE[key]


def last_n(s, i, n):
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
    ind["manp"] = {n: s.to_numpy(dtype=float) for n, s in ind["ma"].items()}
    ind["ema20"] = c.ewm(span=20, adjust=False).mean().to_numpy(dtype=float)
    ind["ema50"] = c.ewm(span=50, adjust=False).mean().to_numpy(dtype=float)
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2
    span_a_f = (tenkan + kijun) / 2
    span_b_f = (h.rolling(52).max() + l.rolling(52).min()) / 2
    span_a, span_b = span_a_f.shift(26), span_b_f.shift(26)
    ind["tenkan"], ind["kijun"] = tenkan, kijun
    ind["top"] = pd.concat([span_a, span_b], axis=1).max(axis=1)
    ind["bot"] = pd.concat([span_a, span_b], axis=1).min(axis=1)
    ind["adx"], ind["pdi"], ind["mdi"], ind["atr"] = adx_calc(df)
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    ind["rsi"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    ind["er"] = (c - c.shift(20)).abs() / c.diff().abs().rolling(20).sum()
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


# ---------------------- trend strength / range / end of trend ----------------------
def adx_ok(ind, i, side, min_adx, rising=None, need_dir=True):
    rising = ADX_RISING if rising is None else rising
    adx = ind["adx"].iloc[i]
    if np.isnan(adx) or adx < min_adx:
        return False
    if ADX_MAX and adx > ADX_MAX:
        return False
    if rising and not adx > ind["adx"].iloc[i - 3]:
        return False
    if not need_dir:
        return True
    if side == "SHORT":
        return bool(ind["mdi"].iloc[i] > ind["pdi"].iloc[i])
    return bool(ind["pdi"].iloc[i] > ind["mdi"].iloc[i])


def is_ranging(df, ind, i):
    """(True, reason) when the market is moving sideways."""
    atr = ind["atr"].iloc[i]
    if np.isnan(atr) or atr <= 0:
        return False, ""
    c = df["close"].iloc[i]
    score, why = 0, []
    top, bot = ind["top"].iloc[i], ind["bot"].iloc[i]
    if not (np.isnan(top) or np.isnan(bot)) and bot <= c <= top:
        score += 2
        why.append("قیمت داخل ابر")
    m50 = ind["ma"][50]
    if abs(m50.iloc[i] - m50.iloc[i - 10]) / atr < RANGE_SLOPE_ATR:
        score += 1
        why.append("MA50 تخت")
    er = ind["er"].iloc[i]
    if not np.isnan(er) and er < RANGE_ER:
        score += 1
        why.append("حرکت رفت‌وبرگشتی")
    return score >= 2, " + ".join(why)


def end_of_trend(ind, i, side, kind):
    """Reason string if the trend looks exhausted, else None."""
    rsi = ind["rsi"].iloc[i]
    if not np.isnan(rsi):
        if side == "LONG" and rsi >= RSI_MAX_LONG:
            return f"RSI بسیار بالا ({rsi:.0f})"
        if side == "SHORT" and rsi <= RSI_MIN_SHORT:
            return f"RSI بسیار پایین ({rsi:.0f})"
    if kind in EOT_ADX_KINDS:
        win = ind["adx"].iloc[i - 10:i + 1] if i != -1 else ind["adx"].iloc[-11:]
        peak = win.max()
        if peak >= ADX_PEAK_MIN and ind["adx"].iloc[i] <= peak - ADX_ROLLOVER:
            return "ADX از اوج برگشته"
    return None


def pump_status(df, ind, i, side):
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
    a = ind["np"]
    pos = n + i
    c = a["close"][pos]
    if side == "LONG":
        move = c - a["low"][pos - EXT_CANDLES:pos + 1].min()
        return c - 0.5 * move, c - 0.382 * move
    move = a["high"][pos - EXT_CANDLES:pos + 1].max() - c
    return c + 0.382 * move, c + 0.5 * move


# ---------------------- support / resistance room and Fibonacci ----------------------
def room_ok(ind, pos, side, entry, risk):
    """Enough room (>= ROOM_PCT of price and >= NEAR_SR_ATR) before the nearest recent swing level?"""
    a = ind["np"]
    need = max(MIN_ROOM_R * risk, NEAR_SR_ATR * a["atr"][pos])
    lo = max(pos - SR_LOOKBACK, 0)
    if side == "LONG":
        res = a["high"][lo:pos].max()
        return not (res > entry and res - entry < need)
    sup = a["low"][lo:pos].min()
    return not (sup < entry and entry - sup < need)


def fib_info(ind, i, side, n):
    """Fibonacci of the last impulse leg: retracement of the pullback and the 1.272 / 1.618 extensions."""
    a = ind["np"]
    pos = n + i
    atr = a["atr"][pos]
    if pos < 150 or np.isnan(atr) or atr <= 0:
        return None
    if side == "LONG":
        base = pos - 60
        hidx = base + int(np.argmax(a["high"][base:pos + 1]))
        if hidx >= pos:
            return None
        H = a["high"][hidx]
        L = a["low"][max(hidx - 80, 0):hidx + 1].min()
        leg = H - L
        if leg < 1.5 * atr:
            return None
        pull = a["low"][hidx:pos + 1].min()
        return dict(retr=(H - pull) / leg, e1272=H + 0.272 * leg, e1618=H + 0.618 * leg)
    base = pos - 60
    lidx = base + int(np.argmin(a["low"][base:pos + 1]))
    if lidx >= pos:
        return None
    Lw = a["low"][lidx]
    Hh = a["high"][max(lidx - 80, 0):lidx + 1].max()
    leg = Hh - Lw
    if leg < 1.5 * atr:
        return None
    pull = a["high"][lidx:pos + 1].max()
    return dict(retr=(pull - Lw) / leg, e1272=Lw - 0.272 * leg, e1618=Lw - 0.618 * leg)


def r_targets(entry, sl, side):
    sign = 1 if side == "LONG" else -1
    risk = abs(entry - sl)
    return [entry + sign * risk * k for k in TARGET_R]


# ---------------------- candle structures ----------------------
def patterns_at(ind, i, side, n):
    """Names of candle structures that complete on candle i."""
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
    for k in (2, 3):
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
    pos = len(df) + i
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


def pattern_state(df, ind, i, side):
    long = side == "LONG"
    if trend_dir(df, ind, i) != (1 if long else -1):
        return None
    if not adx_ok(ind, i, side, ADX_MIN, rising=False):
        return None
    a = ind["np"]
    pos = len(df) + i
    if pos < 150 or a["volume"][pos] < VOLUME_MULT * a["volume"][pos - 20:pos].mean():
        return None
    pats = patterns_at(ind, i, side, len(df))
    if not pats:
        return None
    zone = find_zone(df, ind, i, side)
    return (pats, zone) if zone else None


def pattern_signal(df, ind, i):
    n = len(df)
    a = ind["np"]
    for side in ("SHORT", "LONG"):
        st = pattern_state(df, ind, i, side)
        if not st or pattern_state(df, ind, i - 1, side):
            continue
        pats, (zname, zlvl) = st
        pos = n + i
        atr = a["atr"][pos]
        if side == "LONG":
            sl = min(a["low"][pos - 2:pos + 1].min(), zlvl) - PATTERN_SL_ATR * atr
        else:
            sl = max(a["high"][pos - 2:pos + 1].max(), zlvl) + PATTERN_SL_ATR * atr
        return side, sl, pats, (zname, zlvl)
    return None


# ---------------------- break of a level + retest (shared by MA strategies and breakout) ----------------------
def break_retest(ind, i, side, need_vol, b_lo=None, b_hi=None):
    """(level, break_index) if a swing level was broken and is now being retested and held at candle i."""
    long = side == "LONG"
    a = ind["np"]
    n = len(a["close"])
    pos = n + i
    atr = a["atr"][pos]
    c = a["close"][pos]
    if pos < 150 or np.isnan(atr) or atr <= 0:
        return None
    cl, vol = a["close"], a["volume"]
    for pidx, lvl in recent_pivots(ind, "hi" if long else "lo", pos, SR_LOOKBACK)[:12]:
        start = max(pidx + PIV_R + 1, b_lo if b_lo is not None else pos - BO_WINDOW)
        stop = min(b_hi + 1, pos - 1) if b_hi is not None else pos - 1
        for b in range(start, stop):
            ab = a["atr"][b]
            if long:
                broke = cl[b] > lvl + BO_BREAK_ATR * ab and cl[b - 1] <= lvl + 0.1 * ab
            else:
                broke = cl[b] < lvl - BO_BREAK_ATR * ab and cl[b - 1] >= lvl - 0.1 * ab
            if not broke:
                continue
            if need_vol and vol[b] < BO_VOL_MULT * vol[b - 20:b].mean():
                continue
            if long:
                held = cl[b:pos + 1].min() > lvl - 0.3 * atr
                touched = any(lvl - 0.8 * a["atr"][j] <= a["low"][j] <= lvl + 0.5 * a["atr"][j] for j in (pos - 2, pos - 1, pos))
                confirmed = c > lvl + 0.1 * atr
            else:
                held = cl[b:pos + 1].max() < lvl + 0.3 * atr
                touched = any(lvl - 0.5 * a["atr"][j] <= a["high"][j] <= lvl + 0.8 * a["atr"][j] for j in (pos - 2, pos - 1, pos))
                confirmed = c < lvl - 0.1 * atr
            if held and touched and confirmed:
                return float(lvl), b
    return None


def retest_stop(ind, pos, side, lvl, buf_atr=0.3):
    a = ind["np"]
    atr = a["atr"][pos]
    if side == "LONG":
        return min(a["low"][pos - 2:pos + 1].min(), lvl) - buf_atr * atr
    return max(a["high"][pos - 2:pos + 1].max(), lvl) + buf_atr * atr


# ---------------------- MA strategies: trend -> first cross -> zone break -> retest -> candle ----------------------
def cross_count_np(ind, fast, mid, slow, pos, long):
    """Crosses (in the signal direction) since the trend started; trend = fast and mid both beyond the slow MA."""
    f, m, s = ind["manp"][fast], ind["manp"][mid], ind["manp"][slow]
    count = 0
    for p in range(pos, max(pos - 300, 1), -1):
        if np.isnan(s[p]) or np.isnan(f[p - 1]) or np.isnan(m[p - 1]):
            break
        in_trend = (f[p] > s[p] and m[p] > s[p]) if long else (f[p] < s[p] and m[p] < s[p])
        if not in_trend:
            break
        if (f[p - 1] <= m[p - 1] and f[p] > m[p]) if long else (f[p - 1] >= m[p - 1] and f[p] < m[p]):
            count += 1
    return count


def ma_seq_state(df, ind, i, side, fast, mid, slow):
    long = side == "LONG"
    n = len(df)
    pos = n + i
    if pos < 160 or trend_dir(df, ind, i) != (1 if long else -1):
        return None
    f, m, s = ind["manp"][fast], ind["manp"][mid], ind["manp"][slow]
    if np.isnan(s[pos]):
        return None
    if long and not (f[pos] > m[pos] and m[pos] > s[pos]):
        return None
    if not long and not (f[pos] < m[pos] and m[pos] < s[pos]):
        return None
    cx = None
    for p in range(pos, pos - CROSS_WINDOW, -1):
        crossed = (f[p - 1] <= m[p - 1] and f[p] > m[p]) if long else (f[p - 1] >= m[p - 1] and f[p] < m[p])
        if crossed and cross_count_np(ind, fast, mid, slow, p, long) == 1:
            cx = p
            break
    if cx is None or not adx_ok(ind, i, side, ADX_MIN, rising=False):
        return None
    cl_ = ind["np"]["close"]
    opp = sum((cl_[j] < s[j]) if long else (cl_[j] > s[j]) for j in range(cx - MA_CONTEXT, cx))
    if opp < MA_CONTEXT_MIN:                              # a fresh move: the 20 candles before the cross were on the other side
        return None
    pats = patterns_at(ind, i, side, n)
    if not pats:
        return None
    br = break_retest(ind, i, side, False, cx - ZONE_BREAK_WINDOW, cx + ZONE_BREAK_WINDOW)
    if not br:
        return None
    lvl, b = br
    if pos <= max(cx, b):
        return None
    return pats, lvl, pos - cx


def ma_seq_signal(df, ind, i, fast, mid, slow):
    n = len(df)
    for side in ("SHORT", "LONG"):
        st = ma_seq_state(df, ind, i, side, fast, mid, slow)
        if not st or ma_seq_state(df, ind, i - 1, side, fast, mid, slow):
            continue
        pats, lvl, age = st
        return side, retest_stop(ind, n + i, side, lvl), pats, lvl, age
    return None


# ---------------------- breakout + retest ----------------------
def bo_state(df, ind, i, side):
    long = side == "LONG"
    a = ind["np"]
    pos = len(df) + i
    if pos < 150:
        return None
    o, h, l, c = a["open"][pos], a["high"][pos], a["low"][pos], a["close"][pos]
    rng = h - l
    if rng <= 0:
        return None
    if long and not (c > o and (c - l) / rng >= 0.6):
        return None
    if not long and not (c < o and (h - c) / rng >= 0.6):
        return None
    if not adx_ok(ind, i, side, ADX_MIN, rising=False):
        return None
    return break_retest(ind, i, side, True)


def bo_signal(df, ind, i):
    n = len(df)
    for side in ("SHORT", "LONG"):
        st = bo_state(df, ind, i, side)
        if not st or bo_state(df, ind, i - 1, side):
            continue
        lvl, b = st
        pos = n + i
        return side, retest_stop(ind, pos, side, lvl), lvl, pos - b
    return None


# ---------------------- liquidity sweep, confirmed by the NEXT candle ----------------------
def sweep_state(df, ind, i, side):
    """(level, equal_count) when candle i took the liquidity beyond a swing point and closed back inside."""
    long = side == "LONG"
    a = ind["np"]
    pos = len(df) + i
    if pos < 150:
        return None
    o, h, l, c = a["open"][pos], a["high"][pos], a["low"][pos], a["close"][pos]
    atr = a["atr"][pos]
    rng = h - l
    if np.isnan(atr) or atr <= 0 or rng <= 0:
        return None
    if a["volume"][pos] < SWEEP_VOL_MULT * a["volume"][pos - 20:pos].mean():
        return None
    # the sweep candle itself moves against the trend, so only the trend STRENGTH is checked here;
    # direction (DI) is checked on the confirming candle in sweep_signal
    if not adx_ok(ind, i, side, ADX_MIN, rising=False, need_dir=False):
        return None
    if long:
        if (c - l) / rng < 0.6 or (min(o, c) - l) < 0.5 * rng:
            return None
    else:
        if (h - c) / rng < 0.6 or (h - max(o, c)) < 0.5 * rng:
            return None
    pivots = recent_pivots(ind, "lo" if long else "hi", pos, SR_LOOKBACK, min_age=SWEEP_MIN_AGE)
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
    """The sweep happened on candle i-1; candle i confirms the direction (follow-through or a candle structure)."""
    n = len(df)
    a = ind["np"]
    pos = n + i
    for side in ("SHORT", "LONG"):
        st = sweep_state(df, ind, i - 1, side)
        if not st:
            continue
        long = side == "LONG"
        o, h, l, c = a["open"][pos], a["high"][pos], a["low"][pos], a["close"][pos]
        rng = h - l
        if rng <= 0 or (c > o) != long:
            continue
        close_pos = (c - l) / rng if long else (h - c) / rng
        follow = c > a["high"][pos - 1] if long else c < a["low"][pos - 1]
        if close_pos < 0.6 or not (follow or patterns_at(ind, i, side, n)):
            continue
        lvl, eq = st
        atr = a["atr"][pos]
        if long:
            sl = min(a["low"][pos - 1], a["low"][pos]) - SWEEP_SL_ATR * atr
        else:
            sl = max(a["high"][pos - 1], a["high"][pos]) + SWEEP_SL_ATR * atr
        return side, sl, lvl, eq
    return None


# ---------------------- no-wick candle ----------------------
def maru_state(df, ind, i):
    a = ind["np"]
    pos = len(df) + i
    if pos < 150:
        return None
    o, h, l, c = a["open"][pos], a["high"][pos], a["low"][pos], a["close"][pos]
    atr = a["atr"][pos]
    rng = h - l
    if np.isnan(atr) or atr <= 0 or rng <= 0:
        return None
    upper, lower, body = (h - max(o, c)) / rng, (min(o, c) - l) / rng, abs(c - o)
    if upper > WICK_MAX or lower > WICK_MAX or body < MARU_BODY_ATR * atr:
        return None
    if a["volume"][pos] < MARU_VOL_MULT * a["volume"][pos - 20:pos].mean():
        return None
    side = "LONG" if c > o else "SHORT"
    if trend_dir(df, ind, i) != (1 if side == "LONG" else -1):          # a defined trend in the same direction
        return None
    m25, m50 = ind["manp"][25][pos], ind["manp"][50][pos]
    if np.isnan(m25) or np.isnan(m50):
        return None
    if abs(o - m25) > MARU_OPEN_MA25_ATR * atr or abs(c - m50) > MARU_CLOSE_MA50_ATR * atr:
        return None
    if not adx_ok(ind, i, side, ADX_MIN, rising=False):
        return None
    return side


def maru_signal(df, ind, i):
    side = maru_state(df, ind, i)
    if not side or maru_state(df, ind, i - 1) == side:
        return None
    a = ind["np"]
    pos = len(df) + i
    o, c, atr = a["open"][pos], a["close"][pos], a["atr"][pos]
    mid = (o + c) / 2
    sl = mid - MARU_SL_ATR * atr if side == "LONG" else mid + MARU_SL_ATR * atr
    return side, sl


# ---------------------- Ichimoku (own rules, no moving averages) ----------------------
def ich_state(df, ind, i, side):
    """Pattern names if: outside the cloud (recently exited, still close to it), a candle structure,
    Tenkan/Kijun on the right side, Chikou free, cloud thick enough, trend strong."""
    long = side == "LONG"
    n = len(df)
    a = ind["np"]
    pos = n + i
    if pos < 150:
        return None
    top, bot = ind["top"].to_numpy(), ind["bot"].to_numpy()
    cl = a["close"]
    atr = a["atr"][pos]
    if np.isnan(top[pos]) or np.isnan(top[pos - 26]) or np.isnan(atr) or atr <= 0:
        return None

    def outside(p):
        return cl[p] > top[p] if long else cl[p] < bot[p]

    if not outside(pos):
        return None
    if not any(not outside(p) for p in range(pos - ICH_EXIT_WINDOW, pos)):
        return None
    edge = top[pos] if long else bot[pos]
    if abs(cl[pos] - edge) > ICH_MAX_DIST_ATR * atr:
        return None
    if (top[pos] - bot[pos]) < ICH_MIN_THICK_ATR * atr:
        return None
    tk, kj = ind["tenkan"].iloc[i], ind["kijun"].iloc[i]
    if np.isnan(tk) or np.isnan(kj) or (long and not tk > kj) or (not long and not tk < kj):
        return None
    if long and not cl[pos] > top[pos - 26]:
        return None
    if not long and not cl[pos] < bot[pos - 26]:
        return None
    if not adx_ok(ind, i, side, ADX_MIN_ICH):
        return None
    pats = patterns_at(ind, i, side, n)
    return pats or None


def ich_signal(df, ind, i):
    n = len(df)
    a = ind["np"]
    for side in ("SHORT", "LONG"):
        pats = ich_state(df, ind, i, side)
        if not pats or ich_state(df, ind, i - 1, side):
            continue
        pos = n + i
        atr = a["atr"][pos]
        if side == "LONG":
            sl = min(a["low"][pos - 2:pos + 1].min(), ind["top"].iloc[i]) - ICH_SL_ATR * atr
        else:
            sl = max(a["high"][pos - 2:pos + 1].max(), ind["bot"].iloc[i]) + ICH_SL_ATR * atr
        return side, sl, pats
    return None


# ---------------------- MA100: rejection / break + retest ----------------------
def ma100_state(df, ind, i, side):
    """dict(variant=...) when candle i is the confirming candle of an MA100 rejection or a break + retest."""
    long = side == "LONG"
    a = ind["np"]
    n = len(df)
    pos = n + i
    if pos < 130:
        return None
    m = ind["manp"][100]
    atr = a["atr"][pos]
    if np.isnan(m[pos]) or np.isnan(m[pos - 20]) or np.isnan(atr) or atr <= 0:
        return None
    o, h, l, c = a["open"][pos], a["high"][pos], a["low"][pos], a["close"][pos]
    rng = h - l
    if rng <= 0 or (c > o) != long:
        return None
    close_pos = (c - l) / rng if long else (h - c) / rng
    follow = c > a["high"][pos - 1] if long else c < a["low"][pos - 1]
    if close_pos < 0.6 or not (follow or patterns_at(ind, i, side, n)):
        return None
    if not adx_ok(ind, i, side, ADX_MIN_MA100, rising=False, need_dir=False):
        return None
    cl = a["close"]
    hold_ok = all((cl[j] > m[j] - 0.3 * atr) if long else (cl[j] < m[j] + 0.3 * atr) for j in range(pos - 3, pos + 1))
    if not hold_ok or (c <= m[pos] if long else c >= m[pos]):
        return None
    slope = m[pos] - m[pos - 10]
    touch = False
    for j in (pos - 1, pos):
        if long and m[j] - MA100_PIERCE_ATR * atr <= a["low"][j] <= m[j] + MA100_TOUCH_ATR * atr:
            touch = True
        if not long and m[j] - MA100_TOUCH_ATR * atr <= a["high"][j] <= m[j] + MA100_PIERCE_ATR * atr:
            touch = True
    if not touch:
        return None
    # A) rejection: price came to MA100 from the right side and was pushed away (disabled: weak results)
    side_ok = sum((cl[j] > m[j]) if long else (cl[j] < m[j]) for j in range(pos - MA_CONTEXT - 1, pos - 2))
    if MA100_REJECT_ENABLED and side_ok >= MA_CONTEXT_MIN - 2 and ((slope >= -0.5 * atr) if long else (slope <= 0.5 * atr)):
        return dict(variant="reject", lvl=float(m[pos]))
    # B) break + retest
    for b in range(pos - 2, pos - MA100_BREAK_WINDOW - 1, -1):
        ab = a["atr"][b]
        if long:
            broke = cl[b] > m[b] + 0.2 * ab and cl[b - 1] <= m[b - 1] and (cl[b] - a["open"][b]) >= 0.5 * ab
        else:
            broke = cl[b] < m[b] - 0.2 * ab and cl[b - 1] >= m[b - 1] and (a["open"][b] - cl[b]) >= 0.5 * ab
        if not broke:
            continue
        before = sum((cl[j] < m[j]) if long else (cl[j] > m[j]) for j in range(b - MA_CONTEXT, b))
        held = all((cl[j] > m[j] - 0.3 * atr) if long else (cl[j] < m[j] + 0.3 * atr) for j in range(b, pos + 1))
        if before >= MA_CONTEXT_MIN and held:
            return dict(variant="break", lvl=float(m[pos]), age=pos - b)
        break
    return None


def first_cross_state(df, ind, i, side):
    """The candle that crosses MA100 for the FIRST time after >= 16 of the previous 20 candles on the other side."""
    long = side == "LONG"
    a = ind["np"]
    pos = len(df) + i
    if pos < 130:
        return None
    m = ind["manp"][100]
    atr = a["atr"][pos]
    if np.isnan(m[pos]) or np.isnan(atr) or atr <= 0:
        return None
    o, h, l, c = a["open"][pos], a["high"][pos], a["low"][pos], a["close"][pos]
    rng = h - l
    if rng <= 0 or (c > o) != long:
        return None
    cl = a["close"]
    if long and not (c > m[pos] and cl[pos - 1] < m[pos - 1]):
        return None
    if not long and not (c < m[pos] and cl[pos - 1] > m[pos - 1]):
        return None
    before = sum((cl[j] < m[j]) if long else (cl[j] > m[j]) for j in range(pos - MA_CONTEXT, pos))
    if before < MA_CONTEXT_MIN:
        return None
    close_pos = (c - l) / rng if long else (h - c) / rng
    if abs(c - o) < FC_BODY_ATR * atr or close_pos < 0.6 or abs(c - m[pos]) > FC_MAX_DIST_ATR * atr:
        return None
    if abs(c - o) > FC_MAX_BODY_ATR * atr or rng > 1.4 * FC_MAX_BODY_ATR * atr:
        return None                                          # a giant candle: the move has already happened
    if a["volume"][pos] < FC_VOL_MULT * a["volume"][pos - 20:pos].mean():
        return None
    return dict(variant="first", lvl=float(m[pos]), before=int(before))


def ma100_signal(df, ind, i):
    n = len(df)
    a = ind["np"]
    pos = n + i
    for side in ("SHORT", "LONG"):
        st = first_cross_state(df, ind, i, side) or ma100_state(df, ind, i, side)
        if not st or ma100_state(df, ind, i - 1, side) or first_cross_state(df, ind, i - 1, side):
            continue
        atr = a["atr"][pos]
        m = st["lvl"]
        nb = 2 if st["variant"] == "first" else 3      # first cross: stop behind the cross candle (+ the one before)
        if side == "LONG":
            sl = min(a["low"][pos - nb + 1:pos + 1].min(), m if st["variant"] != "first" else 1e18) - MA100_SL_ATR * atr
        else:
            sl = max(a["high"][pos - nb + 1:pos + 1].max(), m if st["variant"] != "first" else -1e18) + MA100_SL_ATR * atr
        return side, sl, st
    return None


# ---------------------- BOS (break of structure) + first pullback ----------------------
def bos_break(df, ind, pos, side):
    """True if candle `pos` is a valid structure break: closes beyond the previous 12 candles' high/low,
    strong body, volume above the 20-candle average, RSI and EMA20/50 confirm. Returns the broken level or None."""
    long = side == "LONG"
    a = ind["np"]
    if pos < 70:
        return None
    atr = a["atr"][pos]
    o, h, l, c = a["open"][pos], a["high"][pos], a["low"][pos], a["close"][pos]
    rng = h - l
    if np.isnan(atr) or atr <= 0 or rng <= 0 or (c > o) != long:
        return None
    level = a["high"][pos - BOS_LOOKBACK:pos].max() if long else a["low"][pos - BOS_LOOKBACK:pos].min()
    if (long and c <= level) or (not long and c >= level):
        return None
    close_pos = (c - l) / rng if long else (h - c) / rng
    if abs(c - o) < BOS_BODY_ATR * atr or close_pos < 0.6:
        return None
    if a["volume"][pos] < BOS_VOL_MULT * a["volume"][pos - 20:pos].mean():
        return None
    rsi = ind["rsi"].iloc[pos]
    lo, hi = BOS_RSI_LONG if long else BOS_RSI_SHORT
    if np.isnan(rsi) or not (lo <= rsi <= hi):
        return None
    e20, e50 = ind["ema20"][pos], ind["ema50"][pos]
    structure = (e20 > e50) if long else (e20 < e50)
    if not structure:                                      # or a visible trend change: higher low / lower high
        piv = recent_pivots(ind, "lo" if long else "hi", pos, 80)
        if len(piv) >= 2:
            structure = (piv[0][1] > piv[1][1]) if long else (piv[0][1] < piv[1][1])
    if not structure:
        return None
    return float(level)


def bos_state(df, ind, i, side):
    """("bos", level, 0) on the break candle itself, ("pullback", level, age) on the first pullback after it."""
    long = side == "LONG"
    a = ind["np"]
    pos = len(df) + i
    lvl = bos_break(df, ind, pos, side)
    if lvl is not None:
        return "bos", lvl, 0
    atr = a["atr"][pos]
    o, h, l, c = a["open"][pos], a["high"][pos], a["low"][pos], a["close"][pos]
    rng = h - l
    if np.isnan(atr) or atr <= 0 or rng <= 0 or (c > o) != long:
        return None
    close_pos = (c - l) / rng if long else (h - c) / rng
    follow = c > a["high"][pos - 1] if long else c < a["low"][pos - 1]
    if close_pos < 0.6 or not (follow or patterns_at(ind, i, side, len(df))):
        return None
    for b in range(pos - 2, pos - BOS_PB_WINDOW - 1, -1):
        lvlb = bos_break(df, ind, b, side)
        if lvlb is None:
            continue
        # first pullback: price returns to the broken level now, and did not return to it before
        rng_b = range(b + 1, pos)
        if long:
            untouched = all(a["low"][j] > lvlb + 0.5 * a["atr"][j] for j in rng_b)
            touch = a["low"][pos] <= lvlb + 0.5 * atr and a["low"][pos] >= lvlb - 1.0 * atr
            held = a["close"][pos] > lvlb and a["close"][b:pos + 1].min() > lvlb - 0.3 * atr
        else:
            untouched = all(a["high"][j] < lvlb - 0.5 * a["atr"][j] for j in rng_b)
            touch = a["high"][pos] >= lvlb - 0.5 * atr and a["high"][pos] <= lvlb + 1.0 * atr
            held = a["close"][pos] < lvlb and a["close"][b:pos + 1].max() < lvlb + 0.3 * atr
        if untouched and touch and held:
            return "pullback", lvlb, pos - b
        return None
    return None


def bos_signal(df, ind, i):
    n = len(df)
    a = ind["np"]
    pos = n + i
    for side in ("SHORT", "LONG"):
        st = bos_state(df, ind, i, side)
        if not st:
            continue
        kind, lvl, age = st
        prev = bos_state(df, ind, i - 1, side)
        if prev and prev[0] == kind:
            continue
        atr = a["atr"][pos]
        if kind == "bos":
            sl = (a["low"][pos] - BOS_SL_ATR * atr) if side == "LONG" else (a["high"][pos] + BOS_SL_ATR * atr)
            if abs(a["close"][pos] - sl) > 2.5 * atr:      # a very big break candle: stop at its middle instead
                mid = (a["open"][pos] + a["close"][pos]) / 2
                sl = (mid - BOS_SL_ATR * atr) if side == "LONG" else (mid + BOS_SL_ATR * atr)
        else:
            sl = retest_stop(ind, pos, side, lvl, BOS_SL_ATR)
        return side, sl, kind, lvl, age
    return None


# ---------------------- start of move ----------------------
def start_state(df, ind, i, side):
    """First strong candle of a new move. Two shapes:
    range     : 20+ quiet candles, then a big candle closes beyond the base edge
    reversal  : after a fall (LONG) / rally (SHORT), the first strong candle at the extreme
    Returns dict or None."""
    long = side == "LONG"
    a = ind["np"]
    n = len(df)
    pos = n + i
    if pos < 80:
        return None
    atr0 = a["atr"][pos - 1]
    o, h, l, c = a["open"][pos], a["high"][pos], a["low"][pos], a["close"][pos]
    rng = h - l
    if np.isnan(atr0) or atr0 <= 0 or rng <= 0:
        return None
    body = abs(c - o)
    if (c > o) != long or body < START_BODY_ATR * atr0 or rng > START_MAX_CANDLE_ATR * atr0:
        return None
    close_pos = (c - l) / rng if long else (h - c) / rng
    if close_pos < START_CLOSE_POS:
        return None
    vavg = a["volume"][pos - 20:pos].mean()
    if not vavg > 0 or a["volume"][pos] < START_VOL_MULT * vavg:
        return None
    # FIRST such candle: no big same-direction candle in the previous 20
    for j in range(pos - START_BASE, pos):
        bj = a["close"][j] - a["open"][j]
        if (bj > 0) == long and abs(bj) >= START_FIRST_BODY_ATR * a["atr"][j] and a["volume"][j] >= 1.5 * a["volume"][j - 20:j].mean():
            return None
    wh, wl = a["high"][pos - START_BASE:pos].max(), a["low"][pos - START_BASE:pos].min()
    typ = None
    if wh - wl <= START_RANGE_ATR * atr0:
        edge = wh if long else wl
        if (long and c > edge and c - edge <= START_MAX_EXT_ATR * atr0) or \
           (not long and c < edge and edge - c <= START_MAX_EXT_ATR * atr0):
            typ, lvl = "range", float(edge)
            tight = (wh - wl) <= 3.5 * atr0
    if typ is None:
        # reversal at the extreme of a fall / rally
        if long:
            top30 = a["high"][pos - 40:pos - 5].max()
            ext = a["low"][pos - 10:pos + 1].min()
            moved = top30 - ext
            near = c - ext
            at_ext = l <= ext + 1.5 * atr0
            wick = (min(o, c) - l) >= 0.3 * rng
            follow = c > a["high"][pos - 1] and c > a["high"][pos - 2]
            below = c < ind["manp"][25][pos]
        else:
            low30 = a["low"][pos - 40:pos - 5].min()
            ext = a["high"][pos - 10:pos + 1].max()
            moved = ext - low30
            near = ext - c
            at_ext = h >= ext - 1.5 * atr0
            wick = (h - max(o, c)) >= 0.3 * rng
            follow = c < a["low"][pos - 1] and c < a["low"][pos - 2]
            below = c > ind["manp"][25][pos]
        if moved >= START_MOVE_ATR * atr0 and 0 < near <= START_NEAR_ATR * atr0 + body and at_ext \
           and below and (follow or wick):
            typ, lvl, tight = "reversal", float(ext), bool(wick)
    if typ is None:
        return None
    clean = True
    return dict(typ=typ, lvl=lvl, tight=bool(tight), vol3=bool(a["volume"][pos] >= 3 * vavg),
                body25=bool(body >= 2.5 * atr0), cp85=bool(close_pos >= 0.85),
                clean=clean, vol_x=float(a["volume"][pos] / vavg), body_atr=float(body / atr0))


def start_signal(df, ind, i):
    n = len(df)
    a = ind["np"]
    pos = n + i
    for side in ("SHORT", "LONG"):
        st = start_state(df, ind, i, side)
        if not st or start_state(df, ind, i - 1, side):
            continue
        atr0 = a["atr"][pos - 1]
        o, c, h, l = a["open"][pos], a["close"][pos], a["high"][pos], a["low"][pos]
        if side == "LONG":
            sl = l - 0.2 * atr0
            if c - sl > START_SL_MAX_ATR * atr0:
                sl = (o + c) / 2 - 0.3 * atr0
        else:
            sl = h + 0.2 * atr0
            if sl - c > START_SL_MAX_ATR * atr0:
                sl = (o + c) / 2 + 0.3 * atr0
        return side, sl, st
    return None


# ---------------------- higher timeframe ----------------------
def htf_trends(symbol, tf, ct):
    out = []
    for t2 in HTF_MAP.get(tf, []):
        got = fetch(symbol, t2)
        if got is None:
            out.append(None)
            continue
        d2, i2 = got
        p = int(np.searchsorted(d2["close_time"].to_numpy(), ct, side="right")) - 1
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


def build_message(c, symbol, tf, score, htf_line, special_note, conf_names, pump_note, zone_text, fib):
    side = c["side"]
    emoji = "🟢" if side == "LONG" else "🔴"
    entry, sl, tps = c["entry"], c["sl"], c["tps"]
    risk_pct = abs(entry - sl) / entry * 100
    lines = []
    if special_note:
        lines.append(special_note)
    lines.append(f"{emoji} سیگنال {'لانگ (خرید)' if side == 'LONG' else 'شارت (فروش)'}")
    lines.append(f"ارز: {symbol}")
    lines.append(f"تایم‌فریم: {tf}")
    lines.append(f"📌 استراتژی: {c['name']}")
    lines.append(f"🔎 جزئیات: {c['detail']}")
    lines.append(f"بسته شدن کندل (وقت کابل): {kabul_time(c['ct'])}")
    lines.append(f"💰 قیمت ورود: {fmt(entry)}")
    lines.append(f"🛑 استاپ‌لاس ({c['sl_text']}): {fmt(sl)}  (ریسک {risk_pct:.2f}%)")
    lines.append(lev_text(risk_pct))
    lines.append("🔒 بعد از رسیدن به تارگت ۱، استاپ را روی نقطهٔ ورود ببر (بدون ضرر).")
    for k, t in enumerate(tps, 1):
        lines.append(f"🎯 تارگت {k} (ریوارد 1 به {TARGET_R[k - 1]:g}، سود {abs(t - entry) / entry * 100:.1f}%): {fmt(t)}")
    lines.append(f"📊 قدرت روند ADX: {c['adx']:.1f}")
    lines.append(f"🧭 جهت تایم‌فریم بالاتر: {htf_line}")
    if fib:
        lines.append(f"📐 فیبوناچی: بازگشت {fib['retr'] * 100:.0f}% از حرکت قبلی | "
                     f"امتداد 1.272: {fmt(fib['e1272'])} | 1.618: {fmt(fib['e1618'])}")
    lines.append(f"⭐ امتیاز کیفیت: {score}/8")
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
def r_cand(kind, name, side, i, price, ct, adx, detail, sl, sl_text, **extra):
    d = dict(kind=kind, name=name, side=side, i=i, entry=float(price), ct=int(ct), adx=float(adx),
             detail=detail, sl=float(sl), tps=[float(t) for t in r_targets(price, sl, side)], sl_text=sl_text)
    d.update(extra)
    return d


def collect_candidates(df, ind, tf):
    n = len(df)
    cands = []
    for k in range(1, LOOKBACK[tf] + 1):
        i = -k
        ct = int(df["close_time"].iloc[i])
        price = df["close"].iloc[i]
        adx = ind["adx"].iloc[i]

        if BOS_ENABLED and tf in BOS_TFS:
            r = bos_signal(df, ind, i)
            if r:
                side, sl, kind_, lvl, age = r
                up = side == "LONG"
                if kind_ == "bos":
                    nm = "BOS + Pullback: شکست ساختار"
                    det = (f"قیمت {'سقف' if up else 'کف'} ۱۲ کندل قبل ({fmt(lvl)}) را با حجم بالا شکست؛ "
                           f"EMA20/50، RSI و قدرت کندل هم‌جهت‌اند")
                else:
                    nm = "BOS + Pullback: اولین پولبک"
                    det = (f"{age} کندل قبل سطح {fmt(lvl)} شکسته شد؛ این اولین بازگشت به سطح است و "
                           f"کندل تأیید {'صعودی' if up else 'نزولی'} آمد")
                cands.append(r_cand("bospb", nm, side, i, price, ct, adx, det, sl,
                                    "پشت کندل شکست" if kind_ == "bos" else "پشت سطح شکسته‌شده"))
        if tf in ONLY_BOS_TFS:
            continue

        for kind, name, fast, mid, slow in (("ma725", "میانگین متحرک MA7/MA25 روی MA99", 7, 25, 99),
                                             ("ma2550", "میانگین متحرک MA25/MA50 روی MA100", 25, 50, 100)):
            r = ma_seq_signal(df, ind, i, fast, mid, slow)
            if r:
                side, sl, pats, lvl, age = r
                cands.append(r_cand(kind, name, side, i, price, ct, adx,
                                    f"اولین کراس MA{fast}/MA{mid} {'بالای' if side == 'LONG' else 'زیر'} MA{slow} "
                                    f"({age} کندل قبل) + شکست ناحیهٔ {fmt(lvl)} + تست دوباره + {' و '.join(pats)}",
                                    sl, "پشت ناحیهٔ تست‌شده"))

        if ICH_ENABLED:
            r = ich_signal(df, ind, i)
            if r:
                side, sl, pats = r
                cands.append(r_cand("ich", "ایچیموکو (خروج از ابر + ساختار کندل)", side, i, price, ct, adx,
                                    f"کندل بیرون ابر بسته شد با {' و '.join(pats)}؛ تنکان/کیجون هم‌جهت، لگینگ اسپن آزاد، ابر ضخیم",
                                    sl, "پشت لبهٔ ابر"))

        if PATTERN_ENABLED:
            r = pattern_signal(df, ind, i)
            if r:
                side, sl, pats, (zname, zlvl) = r
                cands.append(r_cand("pattern", "ساختار کندل در ناحیهٔ ورود", side, i, price, ct, adx,
                                    f"{' + '.join(pats)} در ناحیهٔ {zname} ({fmt(zlvl)})", sl, "پشت ساختار"))

        if BO_ENABLED:
            r = bo_signal(df, ind, i)
            if r:
                side, sl, lvl, age = r
                cands.append(r_cand("bo_retest", "بریک‌اوت + ریتست", side, i, price, ct, adx,
                                    f"شکست سطح {fmt(lvl)} با حجم ({age} کندل قبل)، بازگشت به سطح و تثبیت",
                                    sl, "پشت سطح شکسته"))

        if SWEEP_ENABLED:
            r = sweep_signal(df, ind, i)
            if r:
                side, sl, lvl, eq = r
                eqt = f"، {eq} نقطهٔ هم‌سطح" if eq >= 2 else ""
                what = "استاپ‌های زیر کف" if side == "LONG" else "استاپ‌های بالای سقف"
                cands.append(r_cand("sweep", "جمع‌آوری لیکوئیدیتی + کندل تأیید", side, i, price, ct, adx,
                                    f"قیمت {what} {fmt(lvl)} را جمع کرد، برگشت و کندل بعدی جهت را تأیید کرد{eqt}",
                                    sl, "پشت سایهٔ جمع‌آوری"))

        if MA100_ENABLED:
            r = ma100_signal(df, ind, i)
            if r:
                side, sl, st = r
                up = side == "LONG"
                if st["variant"] == "first":
                    nm = "MA100: اولین عبور"
                    det = (f"اولین عبور قیمت {'به بالای' if up else 'به پایین'} MA100 ({fmt(st['lvl'])}) بعد از "
                           f"{st['before']} کندل از ۲۰ کندل قبل در سمت مخالف؛ کندل قوی با حجم، نزدیک MA")
                elif st["variant"] == "reject":
                    nm = "MA100: برگشت (ریجکت) از MA100"
                    det = (f"قیمت به MA100 ({fmt(st['lvl'])}) رسید و رد شد؛ کندل تأیید {'صعودی' if up else 'نزولی'} "
                           f"همان لحظه بسته شد")
                else:
                    nm = "MA100: شکست + ریتست"
                    det = (f"MA100 ({fmt(st['lvl'])}) {st['age']} کندل قبل {'به بالا' if up else 'به پایین'} شکسته شد، "
                           f"ریتست انجام شد و کندل تأیید آمد")
                cands.append(r_cand("ma100", nm, side, i, price, ct, adx, det, sl, "پشت MA100 و کندل تست"))

        if START_ENABLED and tf in START_TFS:
            r = start_signal(df, ind, i)
            if r:
                side, sl, st = r
                up = side == "LONG"
                if st["typ"] == "range":
                    nm = "شروع حرکت: خروج از رنج"
                    det = (f"بعد از ۲۰+ کندل آرام، کندل قوی اول {'بالای سقف' if up else 'زیر کف'} رنج ({fmt(st['lvl'])}) بسته شد؛ "
                           f"بدنه {st['body_atr']:.1f} ATR، حجم {st['vol_x']:.1f}× میانگین")
                    tip = "💡 اولین کندل حرکت است؛ اگر قیمت بعد از کندل کمی برگشت، ورود پله‌ای (نصف الان، نصف در پولبک) امن‌تر است."
                else:
                    nm = "شروع حرکت: برگشت از کف" if up else "شروع حرکت: برگشت از سقف"
                    det = (f"بعد از {'ریزش' if up else 'صعود'} قبلی، اولین کندل قوی برگشتی در {'کف' if up else 'سقف'} ({fmt(st['lvl'])}) "
                           f"با حجم {st['vol_x']:.1f}× میانگین")
                    tip = "⚠️ ریسک بالاتر: برگشت از کف/سقف خلاف روند قبلی است و ممکن است حرکت قبلی ادامه پیدا کند. حجم کمتر، استاپ را رعایت کن."
                cands.append(r_cand("start", nm, side, i, price, ct, adx, det, sl, "پشت کندل شروع",
                                    sparts=[st["vol3"], st["body25"], st["cp85"], st["tight"], st["clean"]], tip=tip))

        if MARU_ENABLED and tf in MARU_TFS:
            r = maru_signal(df, ind, i)
            if r:
                side, sl = r
                cands.append(r_cand("maru", "کندل بدون سایه (مومنتوم)", side, i, price, ct, adx,
                                    "کندل بزرگ بدون سایه با حجم بالا، نزدیک MA25/MA50 و در روند مشخص",
                                    sl, "وسط بدنهٔ کندل",
                                    tip="💡 کندل بزرگ یعنی بخشی از حرکت انجام شده؛ با حجم کمتر وارد شو یا منتظر پولبک کوچک بمان."))
    return cands


def finalize(symbol, tf, df, ind, cands):
    n = len(df)
    out = []
    by_group = {}
    for c in cands:
        by_group.setdefault((c["side"], c["i"]), []).append(c)
    for c in cands:
        side, i, kind = c["side"], c["i"], c["kind"]
        pos = n + i
        if kind == "start":
            status, pump_note = "ok", ""
        else:
            status, pump_note = pump_status(df, ind, i, side)
        if status == "skip":
            continue
        if kind in KIND_TFS and tf not in KIND_TFS[kind]:
            continue
        if kind == "start" and c["name"].startswith("شروع حرکت: خروج") and tf not in START_RANGE_TFS:
            continue
        if kind in ("ma725", "ma2550", "ma100"):
            slow = ind["manp"][99 if kind == "ma725" else 100][pos]
            if not np.isnan(slow) and abs(c["entry"] - slow) > MA_MAX_DIST_ATR * ind["np"]["atr"][pos]:
                continue                                     # price is already far from the moving average
        if kind not in NO_RANGE_FILTER and is_ranging(df, ind, i)[0]:
            continue
        if end_of_trend(ind, i, side, kind):
            continue
        entry, sl = c["entry"], c["sl"]
        risk = abs(entry - sl)
        if not risk > 0:
            continue
        mx = MAX_RISK_PCT.get(tf)
        if mx and risk / entry * 100 > mx:
            continue
        fib = fib_info(ind, i, side, n)
        if kind in PULLBACK_KINDS and fib and fib["retr"] > 0.786:
            continue                                         # pullback too deep: the structure is broken
        if not room_ok(ind, pos, side, entry, risk):
            continue                                         # too close to the next support/resistance
        tps = list(c["tps"])
        c["tps"] = tps
        trends = htf_trends(symbol, tf, c["ct"])
        want = 1 if side == "LONG" else -1
        aligned = [t == want for t in trends]
        if HTF_REQUIRED.get(tf) and not (aligned and aligned[0]):
            continue
        conf = [x["name"] for x in by_group[(side, i)] if x is not c]
        a = ind["np"]
        s_vol = a["volume"][pos] >= 1.5 * a["volume"][pos - 20:pos].mean()
        s_pat = kind in ("pattern", "ich", "ma725", "ma2550", "ma100") or bool(patterns_at(ind, i, side, n))
        s_fib = bool(fib and 0.382 <= fib["retr"] <= 0.618)
        parts = [c["adx"] >= ADX_STRONG, bool(aligned and aligned[0]), bool(len(aligned) > 1 and aligned[1]),
                 bool(s_vol), bool(s_pat), status == "ok", s_fib, bool(conf)]
        if kind == "start":                                  # ADX is low at the start of a move, so it has its own score
            h1 = trends[0] if trends else None
            parts = list(c["sparts"]) + [h1 is None or h1 == want or h1 == 0, bool(aligned and aligned[0]), bool(conf)]
        score = int(sum(parts))
        if score < MIN_SCORE.get(kind, 0):
            continue
        special_note = ""
        if score >= SPECIAL_SCORE and kind in PROVEN:
            pn, pr = PROVEN[kind]
            special_note = f"🌟 سیگنال ویژه: این استراتژی در آمار واقعی ربات جواب داده ({pn} سیگنال، {pr * 100:.0f}% تارگت ۱)"
        zone_text = ""
        if status == "warn":
            lo, hi = pullback_zone(ind, i, side, n)
            zone_text = (f"📍 پیشنهاد: قیمت قبلاً حرکت کرده؛ بهتر است منتظر پولبک به ناحیهٔ {fmt(lo)} تا {fmt(hi)} "
                         f"(۳۸ تا ۵۰٪ حرکت قبلی) بمانی. نصف حجم سر سیگنال و نصف در پولبک.")
        msg = build_message(c, symbol, tf, score, htf_line_text(tf, trends, side), special_note, conf,
                            pump_note, zone_text, fib)
        key = f"{symbol}|{tf}|{kind}|{side}|{c['ct']}"
        meta = dict(symbol=symbol, tf=tf, kind=kind, name=c["name"], side=side, entry=entry, sl=sl,
                    tps=c["tps"], ct=c["ct"], special=bool(special_note), score=score)
        args = dict(c=c, symbol=symbol, tf=tf, score=score, htf_line=htf_line_text(tf, trends, side),
                    special_note=special_note, conf_names=conf, pump_note=pump_note, zone_text=zone_text, fib=fib)
        out.append({"key": key, "msg": msg, "meta": meta, "args": args})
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
    st.setdefault("pending", {})
    st.setdefault("last_summary", "")
    return st


def save_state(state):
    cutoff = time.time() - 3 * 86400
    state["sent"] = {k: v for k, v in state["sent"].items() if v > cutoff}
    keep = time.time() - 30 * 86400
    state["done"] = [d for d in state["done"] if d["t"] > keep][-4000:]
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def proven_kinds(state):
    """Strategies whose REAL tracked results earn the special label."""
    cut = time.time() - SPECIAL_DAYS * 86400
    stats = {}
    for d in state["done"]:
        if d["t"] < cut:
            continue
        s = stats.setdefault(d["kind"], [0, 0, 0])
        s[0] += 1
        s[1] += d["best"] >= 1
        s[2] += d["res"] == "SL" and d["best"] == 0
    return {k: (n, t1 / n) for k, (n, t1, sl) in stats.items()
            if n >= SPECIAL_MIN_N and t1 / n >= SPECIAL_MIN_TP1 and sl / n <= SPECIAL_MAX_SL}


def evaluate_open(sig, df, now_ms):
    """(resolved, result, best_target_reached). Stop is assumed first when both hit in one candle.
    After target 1 the stop moves to the entry (result "BE" if price comes back to it)."""
    side, sl, tps, ct, entry = sig["side"], sig["sl"], sig["tps"], sig["ct"], sig["entry"]
    sub = df[df["close_time"] > ct]
    best = 0
    for hi, lo in zip(sub["high"].to_numpy(), sub["low"].to_numpy()):
        stop = entry if best >= 1 else sl
        if side == "LONG":
            if lo <= stop:
                return True, ("BE" if best >= 1 else "SL"), best
            hit = sum(hi >= t for t in tps)
        else:
            if hi >= stop:
                return True, ("BE" if best >= 1 else "SL"), best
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
    elif res == "BE":
        r = f"🟡 تارگت {best} رسید و بعد قیمت به نقطهٔ ورود برگشت (بدون ضرر با استاپ روی ورود)"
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


def _quota(state):
    now = datetime.fromtimestamp(time.time(), KABUL)
    day, blk = now.strftime("%Y-%m-%d"), str(now.hour // BLOCK_HOURS)
    dc = state.get("day") or {}
    if dc.get("d") != day:
        dc = {"d": day, "n": 0, "b": {}}
    dc.setdefault("b", {})
    state["day"] = dc
    return dc, blk


def quota_left(state):
    dc, blk = _quota(state)
    if DAILY_SIGNAL_CAP and dc["n"] >= DAILY_SIGNAL_CAP:
        return False
    if BLOCK_CAP and dc["b"].get(blk, 0) >= BLOCK_CAP:
        return False
    return True


def quota_use(state):
    dc, blk = _quota(state)
    dc["n"] += 1
    dc["b"][blk] = dc["b"].get(blk, 0) + 1


# ---------------------- lower-timeframe confirmation ----------------------
def confirm_scan(c, df_low, ind_low, now_ms):
    """Look at the lower-TF candles that closed after the setup candle.
    Returns ("confirmed", info) | ("drop", reason) | ("wait", None)."""
    side, sl0, entry0, ct0 = c["side"], c["sl"], c["entry"], c["ct"]
    long = side == "LONG"
    n = len(df_low)
    a = ind_low["np"]
    ctm = df_low["close_time"].to_numpy()
    p0 = int(np.searchsorted(ctm, ct0, side="right"))
    if p0 >= n:
        return "wait", None
    hi, lo = a["high"][p0:], a["low"][p0:]
    tp1 = c["tps"][0]
    if long and (lo.min() <= sl0 or hi.max() >= tp1):
        return "drop", "stop/target already touched"
    if not long and (hi.max() >= sl0 or lo.min() <= tp1):
        return "drop", "stop/target already touched"
    lowtf = c.get("low_tf", "")
    fresh_ms = (2 * LOW_TF_MIN.get(lowtf, 15) + 2) * 60000
    for p in range(max(p0, 60), n):
        if now_ms - ctm[p] > fresh_ms:
            continue
        o_, h_, l_, c_ = a["open"][p], a["high"][p], a["low"][p], a["close"][p]
        rng = h_ - l_
        if rng <= 0 or (c_ > o_) != long:
            continue
        cpos = (c_ - l_) / rng if long else (h_ - c_) / rng
        follow = c_ > a["high"][p - 1] if long else c_ < a["low"][p - 1]
        pats = patterns_at(ind_low, p - n, side, n)
        if cpos < 0.6 or not (follow or pats):
            continue
        chase = (c_ - entry0) / entry0 * 100 if long else (entry0 - c_) / entry0 * 100
        if chase > CONFIRM_MAX_CHASE_PCT:
            continue
        atr = a["atr"][p]
        if long:
            sl = min(a["low"][p - 2:p + 1].min() - 0.3 * atr, c_ - CONFIRM_MIN_RISK_ATR * atr)
            sl = max(sl, sl0)
            if not (sl < c_ < tp1):
                continue
        else:
            sl = max(a["high"][p - 2:p + 1].max() + 0.3 * atr, c_ + CONFIRM_MIN_RISK_ATR * atr)
            sl = min(sl, sl0)
            if not (tp1 < c_ < sl):
                continue
        how = " و ".join(pats) if pats else ("کندل ادامه‌دهنده" )
        t = int(ctm[p]) + 1
        period = {"1h": 3600, "2h": 7200, "4h": 14400, "1d": 86400}[c["tf_sig"]] * 1000
        track_ct = -(-t // period) * period - 1
        return "confirmed", dict(entry=float(c_), sl=float(sl), how=how, track_ct=int(track_ct), ct_low=int(ctm[p]))
    return "wait", None


def build_from_args(args, info=None, note=""):
    c = dict(args["c"])
    low = CONFIRM_MAP.get(args["tf"], "")
    if info:
        orig = c["entry"]
        c["entry"], c["sl"] = info["entry"], info["sl"]
        c["tps"] = [float(t) for t in r_targets(c["entry"], c["sl"], c["side"])]
        c["detail"] = c["detail"] + f" | ✅ تأیید و ورود دقیق در {low}: {info['how']} (ورود اصلی {args['tf']}: {fmt(orig)})"
        c["sl_text"] = c["sl_text"] + f"، دقیق‌تر با {low}"
        c["ct"] = info["ct_low"]
    elif note:
        c["detail"] = c["detail"] + " | " + note
    msg = build_message(c, args["symbol"], args["tf"], args["score"], args["htf_line"], args["special_note"],
                        args["conf_names"], args["pump_note"], args["zone_text"], args["fib"])
    return msg, c


def release(state, key, args, info=None, note=""):
    msg, c = build_from_args(args, info, note)
    if not tg_send(msg):
        return False
    state["sent"][key] = time.time()
    meta = dict(symbol=args["symbol"], tf=args["tf"], kind=c["kind"], name=c["name"], side=c["side"],
                entry=c["entry"], sl=c["sl"], tps=c["tps"], ct=(info["track_ct"] if info else args["c"]["ct"]),
                special=bool(args["special_note"]), score=args["score"])
    state["open"][key] = meta
    quota_use(state)
    return True


def try_release(state, key, args, now_ms):
    """Returns "sent", "wait" or "drop"."""
    tf = args["tf"]
    low = CONFIRM_MAP[tf]
    got = fetch(args["symbol"], low)
    if got is None:
        return "wait"
    df_low, ind_low = got
    c = args["c"]
    c["low_tf"], c["tf_sig"] = low, tf
    st, info = confirm_scan(c, df_low, ind_low, now_ms)
    if st == "drop":
        return "drop"
    if st == "confirmed":
        return "sent" if release(state, key, args, info=info) else "wait"
    if now_ms - c["ct"] > CONFIRM_WAIT_MIN[tf] * 60000:
        # no lower-TF confirmation in time: keep the signal (it must not be lost) if it is still valid
        last = float(df_low["close"].iloc[-1])
        long = c["side"] == "LONG"
        tp1 = c["tps"][0]
        chase = (last - c["entry"]) / c["entry"] * 100 if long else (c["entry"] - last) / c["entry"] * 100
        valid = (c["sl"] < last < tp1) if long else (tp1 < last < c["sl"])
        if not valid or chase > CONFIRM_MAX_CHASE_PCT:
            return "drop"
        return "sent" if release(state, key, args, note=f"⏳ تأیید {low} نیامد؛ سیگنال اصلی {tf} حفظ شد (ورود را با احتیاط انجام بده)") else "wait"
    return "wait"


def process_pending(state):
    if not CONFIRM_ENABLED:
        return 0
    CANDLE_CACHE.clear()
    now_ms = int(time.time() * 1000)
    sent_n = 0
    for key, args in list(state["pending"].items()):
        if key in state["sent"]:
            del state["pending"][key]
            continue
        try:
            res = try_release(state, key, args, now_ms)
        except Exception as e:
            print("Pending error:", key, e)
            res = "wait"
        if res == "sent":
            sent_n += 1
            del state["pending"][key]
            time.sleep(0.4)
        elif res == "drop" or now_ms - args["c"]["ct"] > 3 * CONFIRM_WAIT_MIN[args["tf"]] * 60000:
            del state["pending"][key]
    if state["pending"] or sent_n:
        print(time.strftime("%H:%M:%S"), f"pending signals: {len(state['pending'])} | released: {sent_n}")
    return sent_n


def scan_and_send(symbols, tfs, state):
    """Scan the given timeframes, send new signals, follow open ones. Returns how many signals were sent."""
    global PROVEN
    CANDLE_CACHE.clear()
    PROVEN = proven_kinds(state)
    sent = state["sent"]
    jobs = [(s, tf) for tf in tfs for s in symbols]
    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(lambda a: safe_scan(*a), jobs))
    new = 0
    now_ms = int(time.time() * 1000)
    fresh = []
    for sigs in results:
        for sg in sigs:
            meta = sg["meta"]
            if sg["key"] in sent:
                continue
            age_min = (now_ms - meta["ct"]) / 60000
            if age_min > MAX_AGE_MIN.get(meta["tf"], 10 ** 9):
                continue
            fresh.append((sg, age_min))
    # best first: higher score, then the start-of-move strategy, then the higher timeframe
    tf_rank = {"5m": -1, "15m": 0, "1h": 1, "2h": 2, "4h": 3, "1d": 4}
    fresh.sort(key=lambda x: (-x[0]["meta"]["score"], x[0]["meta"]["kind"] != "start", -tf_rank.get(x[0]["meta"]["tf"], 0)))
    held = 0
    for sg, age_min in fresh:
        key, msg, meta = sg["key"], sg["msg"], sg["meta"]
        if not quota_left(state):
            held += 1
            continue
        if CONFIRM_ENABLED and meta["tf"] in CONFIRM_MAP and "args" in sg:
            if key not in state["pending"]:
                state["pending"][key] = sg["args"]
            continue
        if age_min >= 3:
            msg += f"\n⏱ تأخیر نسبت به بسته شدن کندل: {age_min:.0f} دقیقه"
        if tg_send(msg):
            sent[key] = time.time()
            state["open"][key] = meta
            quota_use(state)
            new += 1
            time.sleep(0.4)
    if held:
        print(f"quota reached (day {DAILY_SIGNAL_CAP}, block {BLOCK_CAP}): {held} lower-ranked signals not sent")
    try:
        new += process_pending(state)
    except Exception as e:
        print("Pending error:", e)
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
    if boundary_ts % 7200 == 0:
        due.append("2h")
    if boundary_ts % 14400 == 0:
        due.append("4h")
    if boundary_ts % 86400 == 0:
        due.append("1d")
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
        last_5 = int(time.time() // 300)
        print(f"Loop mode: watching candle closes for {loop_min:.0f} minutes")
        while time.time() < deadline and not TG_FATAL:
            now = time.time()
            b = int(now // 900)
            b5 = int(now // 300)
            if b > last_b and now - b * 900 >= CLOSE_DELAY:
                last_b = b
                last_5 = b5
                try:
                    scan_and_send(symbols, (["5m"] if "5m" in TIMEFRAMES else []) + due_timeframes(b * 900), state)
                    save_state(state)
                except Exception as e:
                    print("Loop scan error:", e)
            elif b5 > last_5 and now - b5 * 300 >= CLOSE_DELAY:
                last_5 = b5                       # every 5 minutes: 5m BOS scan + pending lower-TF confirmations
                try:
                    if "5m" in TIMEFRAMES:
                        scan_and_send(symbols, ["5m"], state)
                        save_state(state)
                    elif state["pending"]:
                        process_pending(state)        # lower-TF confirmations are checked every 5 minutes
                        save_state(state)
                except Exception as e:
                    print("5m tick error:", e)
            time.sleep(3)
    if TG_FATAL:
        raise SystemExit("Telegram rejected the messages - check TELEGRAM_TOKEN / TELEGRAM_CHAT_ID")


if __name__ == "__main__":
    main()
