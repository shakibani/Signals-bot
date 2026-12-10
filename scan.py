# -*- coding: utf-8 -*-
"""
Crypto Signals -> Telegram   (runs free on GitHub Actions, every ~15 minutes)

Strategies (each timeframe 15m / 1h / 4h is scanned and signalled separately,
only on CLOSED candles):
  1) MA25 x MA50 with MA100 filter
  2) Ichimoku cloud break
  3) MA7  x MA25 with MA99 filter
Trend strength filter: ADX + DI direction + volume.
Targets: 5% / 10% / 15% from entry, plus ATR stop loss.

Data: Binance public market data (data-api.binance.vision, not blocked in the US,
so it works from GitHub servers). Coins are limited to those also on Bybit
(if Bybit cannot be reached from GitHub, it falls back to Binance only).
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
TARGETS = [0.05, 0.10, 0.15]
ATR_STOP_MULT = 2.0
ADX_MIN = 22
ADX_STRONG = 35
VOLUME_MULT = 1.0
MA_TYPE = "SMA"            # "SMA" or "EMA"
STATE_FILE = "state.json"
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
    span_a = ((tenkan + kijun) / 2).shift(26)
    span_b = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    ind["top"] = pd.concat([span_a, span_b], axis=1).max(axis=1)
    ind["bot"] = pd.concat([span_a, span_b], axis=1).min(axis=1)
    ind["adx"], ind["pdi"], ind["mdi"], ind["atr"] = adx_calc(df)
    return ind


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


def strat_ichimoku(df, ind, i):
    p = i - 1
    c, top, bot = df["close"], ind["top"], ind["bot"]
    if np.isnan(top.iloc[p]) or np.isnan(top.iloc[i]):
        return None
    if c.iloc[p] >= bot.iloc[p] and c.iloc[i] < bot.iloc[i]:
        return "SHORT"
    if c.iloc[p] <= top.iloc[p] and c.iloc[i] > top.iloc[i]:
        return "LONG"
    return None


STRATEGIES = [
    ("MA 25/50 + MA100", lambda df, ind, i: strat_ma_cross(ind, 25, 50, 100, i)),
    ("Ichimoku Cloud", strat_ichimoku),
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


def fmt(x):
    return f"{x:.8g}"


def build_message(symbol, tf, name, side, entry, atr, adx_val, close_time):
    sign = 1 if side == "LONG" else -1
    emoji = "🟢" if side == "LONG" else "🔴"
    sl = entry - sign * ATR_STOP_MULT * atr
    t = [entry * (1 + sign * p) for p in TARGETS]
    power = "قوی 💪" if adx_val >= ADX_STRONG else "متوسط"
    when = datetime.fromtimestamp(close_time / 1000, tz=KABUL).strftime("%Y-%m-%d %H:%M")
    return (
        f"{emoji} سیگنال {'لانگ (خرید)' if side == 'LONG' else 'شارت (فروش)'}\n"
        f"ارز: {symbol}\n"
        f"تایم‌فریم: {tf}\n"
        f"استراتژی: {name}\n"
        f"بسته شدن کندل (وقت کابل): {when}\n"
        f"قیمت ورود: {fmt(entry)}\n"
        f"🎯 تارگت 1 (5%): {fmt(t[0])}\n"
        f"🎯 تارگت 2 (10%): {fmt(t[1])}\n"
        f"🎯 تارگت 3 (15%): {fmt(t[2])}\n"
        f"🛑 استاپ‌لاس (ATR): {fmt(sl)}\n"
        f"قدرت روند ADX: {adx_val:.1f} ({power})\n"
        f"⚠️ مدیریت سرمایه را فراموش نکن."
    )


def scan_symbol(symbol, tf):
    df = get_candles(symbol, tf)
    if df is None:
        return []
    ind = prepare(df)
    out = []
    for k in range(1, LOOKBACK[tf] + 1):
        i = -k
        for name, fn in STRATEGIES:
            side = fn(df, ind, i)
            if not side:
                continue
            ok, adx_val = strength_ok(df, ind, i, side)
            if not ok:
                continue
            ct = int(df["close_time"].iloc[i])
            key = f"{symbol}|{tf}|{name}|{side}|{ct}"
            msg = build_message(symbol, tf, name, side, df["close"].iloc[i], ind["atr"].iloc[i], adx_val, ct)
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
