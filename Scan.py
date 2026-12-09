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


def main():
    if os.environ.get("TEST", "").lower() == "true":
        tg_send("✅ ربات سیگنال وصل شد و کار می‌کند.")
    state = load_state()
    sent = state["sent"]
    symbols = load_symbols()
    jobs = [(s, tf) for tf in TIMEFRAMES for s in symbols]
    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(lambda a: scan_symbol(*a), jobs))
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


if name == "main":
    main()
