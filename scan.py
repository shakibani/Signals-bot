# -*- coding: utf-8 -*-
"""
Crypto Signals -> Telegram   (runs free on GitHub Actions)

Each timeframe 15m / 1h / 4h is scanned and signalled separately, CLOSED candles only.

Strategies:
  1) MA25 x MA50 with MA100 filter                      (targets 5/10/15 %)
  2) MA7  x MA25 with MA99  filter                      (targets 5/10/15 %)
  3) Ichimoku STRICT (all conditions together)          (stop on the cloud, reward:risk 1:3)

Ichimoku STRICT conditions (SHORT; LONG is the mirror image):
  a) candle closed BELOW the cloud
  b) cloud colour turned green -> red
  c) Tenkan (conversion) crossed Kijun (base) downward
  d) Chikou (lagging span) is outside the cloud, below it
  e) ADX >= 28 and -DI > +DI
  f) candle below MA99 and MA7 crossed MA25 downward
The signal is sent the moment the LAST missing condition is completed.
Events (b, c, f) must have happened within the last few candles (see settings).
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
LOOKBACK = {"15m": 4, "1h": 2, "4h": 2}   # how many last closed candles to check (covers GitHub delays)
TOP_N = 150
TARGETS = [0.05, 0.10, 0.15]               # for the two MA strategies
ATR_STOP_MULT = 2.0                        # for the two MA strategies
ADX_MIN = 22                               # MA strategies
ADX_STRONG = 35
VOLUME_MULT = 1.0
MA_TYPE = "SMA"            # "SMA" or "EMA"
STATE_FILE = "state.json"

# ---- Ichimoku STRICT ----
ADX_MIN_ICH = 25           # trend strength for Ichimoku signals
ICH_EVENT_WINDOW = 15      # Tenkan/Kijun cross and MA7/MA25 cross must be within the last N candles
ICH_FLIP_WINDOW = 26       # cloud colour change must be within the last N candles
RR = 3.0                   # reward : risk = 1 : 3
SL_BUFFER = 0.001          # stop a tiny bit beyond the cloud edge (0.1 %)
MAX_RISK_PCT = {"15m": 6.0, "1h": 10.0, "4h": 15.0}   # skip if the cloud is too far (stop too wide). None/0 = off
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
    ind = {"ma": {n: ma(c, n) for n in (7, 25, 50, 99, 100)}}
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


# ---------------------- MA strategies ----------------------
def strat_ma_cross(ind, fast, mid, slow, i):
    p = i - 1
    f, m, s = ind["ma"][fast], ind["ma"][mid], ind["ma"][slow]
    if np.isnan(s.iloc[p]) or np.isnan(s.iloc[i]):
        return None
    if f.iloc[p] >= m.iloc[p] and f.iloc[i] < m.iloc[i] and f.iloc[i] < s.iloc[i] and m.iloc[i] < s.iloc[i]:
        return "SHORT"
    if f.iloc[p] <= m.iloc[p] and f.iloc[i] > m.iloc[i] and f.iloc[i] > s.iloc[i] and m.iloc[i] > s.iloc[i]:
        return "LONG"
    return None


STRATEGIES = [
    ("MA 25/50 + MA100", lambda df, ind, i: strat_ma_cross(ind, 25, 50, 100, i)),
    ("MA 7/25 + MA99", lambda df, ind, i: strat_ma_cross(ind, 7, 25, 99, i)),
]


def strength_ok(df, ind, i, side):
    adx, pdi, mdi = ind["adx"].iloc[i], ind["pdi"].iloc[i], ind["mdi"].iloc[i]
    if np.isnan(adx) or adx < ADX_MIN:
        return False, 0
    if side == "LONG" and not pdi > mdi:
        return False, 0
    if side == "SHORT" and not mdi > pdi:
        return False, 0
    avg_vol = df["volume"].iloc[i - 20:i].mean()
    if df["volume"].iloc[i] < VOLUME_MULT * avg_vol:
        return False, 0
    return True, adx


# ---------------------- Ichimoku STRICT ----------------------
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
    """True when ALL Ichimoku-strict conditions hold at candle i (negative index)."""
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
    adx = ind["adx"].iloc[i]
    if np.isnan(adx) or adx < ADX_MIN_ICH:
        return False
    if short and not ind["mdi"].iloc[i] > ind["pdi"].iloc[i]:
        return False
    if not short and not ind["pdi"].iloc[i] > ind["mdi"].iloc[i]:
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

    # f) candle vs MA99 and MA7 x MA25 cross
    m7, m25, m99 = ind["ma"][7], ind["ma"][25], ind["ma"][99]
    if np.isnan(m99.iloc[i]):
        return False
    if short and not (price < m99.iloc[i] and m7.iloc[i] < m25.iloc[i]
                      and crossed(m7, m25, i, ICH_EVENT_WINDOW, True)):
        return False
    if not short and not (price > m99.iloc[i] and m7.iloc[i] > m25.iloc[i]
                          and crossed(m7, m25, i, ICH_EVENT_WINDOW, False)):
        return False
    return True


def ich_signal(df, ind, i):
    """Fires only on the candle where the LAST missing condition got completed."""
    for side in ("SHORT", "LONG"):
        if ich_state(df, ind, i, side) and not ich_state(df, ind, i - 1, side):
            return side
    return None


# ---------------------- messages ----------------------
def fmt(x):
    return f"{x:.8g}"


def kabul_time(close_time):
    return datetime.fromtimestamp(close_time / 1000, tz=KABUL).strftime("%Y-%m-%d %H:%M")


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
        f"قدرت روند ADX: {adx_val:.1f} ({power})\n"
        f"⚠️ مدیریت سرمایه را فراموش نکن."
    )


def build_message_ich(symbol, tf, side, entry, sl, adx_val, close_time):
    sign = 1 if side == "LONG" else -1
    emoji = "🟢" if side == "LONG" else "🔴"
    risk = abs(entry - sl)
    tps = [entry + sign * risk * k for k in (1, 2, RR)]
    risk_pct = risk / entry * 100
    return (
        f"{emoji} سیگنال {'لانگ (خرید)' if side == 'LONG' else 'شارت (فروش)'} - ایچیموکو کامل ⭐\n"
        f"ارز: {symbol}\n"
        f"تایم‌فریم: {tf}\n"
        f"بسته شدن کندل (وقت کابل): {kabul_time(close_time)}\n"
        f"قیمت ورود: {fmt(entry)}\n"
        f"🛑 استاپ‌لاس ({'بالای' if side == 'SHORT' else 'زیر'} ابر): {fmt(sl)}  (ریسک {risk_pct:.2f}%)\n"
        f"🎯 تارگت 1 (ریوارد 1 به 1): {fmt(tps[0])}\n"
        f"🎯 تارگت 2 (ریوارد 1 به 2): {fmt(tps[1])}\n"
        f"🎯 تارگت اصلی (ریوارد 1 به 3): {fmt(tps[2])}  ({risk_pct * RR:.2f}%)\n"
        f"قدرت روند ADX: {adx_val:.1f}\n"
        f"✅ شرایط: بسته شدن بیرون ابر، تغییر رنگ ابر، کراس تنکان/کیجون، لگینگ اسپن بیرون ابر، "
        f"MA7/MA25 + MA99\n"
        f"⚠️ مدیریت سرمایه را فراموش نکن."
    )


# ---------------------- scanning ----------------------
def scan_symbol(symbol, tf):
    df = get_candles(symbol, tf)
    if df is None:
        return []
    ind = prepare(df)
    out = []
    for k in range(1, LOOKBACK[tf] + 1):
        i = -k
        ct = int(df["close_time"].iloc[i])
        price = df["close"].iloc[i]

        for name, fn in STRATEGIES:
            side = fn(df, ind, i)
            if not side:
                continue
            ok, adx_val = strength_ok(df, ind, i, side)
            if not ok:
                continue
            key = f"{symbol}|{tf}|{name}|{side}|{ct}"
            msg = build_message(symbol, tf, name, side, price, ind["atr"].iloc[i], adx_val, ct)
            out.append((key, msg))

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
            msg = build_message_ich(symbol, tf, side, price, sl, ind["adx"].iloc[i], ct)
            out.append((key, msg))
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


def main():
    if not TOKEN or not CHAT_ID:
        raise SystemExit("TELEGRAM_TOKEN or TELEGRAM_CHAT_ID secret is empty")
    if os.environ.get("TEST", "").lower() == "true":
        if not tg_send("✅ ربات سیگنال وصل شد و کار می‌کند."):
            raise SystemExit("Test message failed - fix the secrets and run again")
    state = load_state()
    sent = state["sent"]
    symbols = load_symbols()
    jobs = [(s, tf) for tf in TIMEFRAMES for s in symbols]
    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(lambda a: safe_scan(*a), jobs))
    new = 0
    for sigs in results:
        for key, msg in sigs:
            if key in sent:
                continue
            if tg_send(msg):
                sent[key] = time.time()
                new += 1
                time.sleep(0.4)
    save_state(state)
    print(f"Done. New signals sent: {new}")
    if TG_FATAL:
        raise SystemExit("Telegram rejected the messages - check TELEGRAM_TOKEN / TELEGRAM_CHAT_ID")


if __name__ == "__main__":
    main()
