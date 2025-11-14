import time
from binance.spot import Spot
import numpy as np


# ================== Tunable Parameters ==================
DAYS = 700           # Backtest length in days
INTERVAL = "15m"     # K-line interval
SYMBOL = "BTCUSDT"

TP_MULT = 2.5        # Initial take profit = ATR * 2.5
SL_MULT = 1.0        # Initial stop loss = ATR * 1.0
ATR_TRAIL_MULT = 1.5 # Trailing stop distance = ATR * 1.5
MIN_RR = 1.8         # Minimum risk/reward threshold

MIN_ATR_PCT = 0.003  # Minimum volatility 0.3%
MAX_ATR_PCT = 0.03   # Maximum volatility 3% (avoid extreme regimes)
# ==============================================


# 1. Download historical klines (public endpoint, no API key needed)
def get_historical_klines(symbol=SYMBOL, interval=INTERVAL, days=DAYS):
    client = Spot()
    klines = []
    limit = 1000

    end_ts = int(time.time() * 1000)
    start_ts = end_ts - days * 24 * 60 * 60 * 1000

    print(f"[INFO] Downloading {symbol} {interval} klines for ~{days} days")

    while start_ts < end_ts:
        raw = client.klines(symbol, interval, limit=limit,
                            startTime=start_ts, endTime=end_ts)
        if not raw:
            break

        klines.extend(raw)
        last_open_time = raw[-1][0]
        start_ts = last_open_time + 1
        print(f"[INFO] Progress: {len(klines)} klines fetched")

    print(f"[INFO] Finished download: {len(klines)} klines total")
    return klines


# 2. Vectorized indicators
def ema_series(values: np.ndarray, period: int) -> np.ndarray:
    n = values.shape[0]
    ema = np.empty(n, dtype=float)
    alpha = 2.0 / (period + 1)
    ema[0] = values[0]
    for i in range(1, n):
        ema[i] = alpha * values[i] + (1 - alpha) * ema[i - 1]
    return ema


def atr_series(high: np.ndarray, low: np.ndarray, close: np.ndarray,
               period: int = 14) -> np.ndarray:
    n = close.shape[0]
    tr = np.empty(n, dtype=float)
    tr[0] = high[0] - low[0]
    prev_close = close[0]
    for i in range(1, n):
        h_l = high[i] - low[i]
        h_pc = abs(high[i] - prev_close)
        l_pc = abs(low[i] - prev_close)
        tr[i] = max(h_l, h_pc, l_pc)
        prev_close = close[i]

    atr = np.full(n, np.nan, dtype=float)
    cumsum = np.cumsum(tr)
    for i in range(period - 1, n):
        if i == period - 1:
            atr[i] = cumsum[i] / period
        else:
            atr[i] = (cumsum[i] - cumsum[i - period]) / period
    return atr


def rolling_max_prev(values: np.ndarray, window: int) -> np.ndarray:
    n = values.shape[0]
    out = np.full(n, np.nan, dtype=float)
    for i in range(window, n):
        out[i] = np.max(values[i - window: i])
    return out


def rolling_min_prev(values: np.ndarray, window: int) -> np.ndarray:
    n = values.shape[0]
    out = np.full(n, np.nan, dtype=float)
    for i in range(window, n):
        out[i] = np.min(values[i - window: i])
    return out


# 3. Backtest core logic v2
def run_backtest_v2(symbol=SYMBOL, interval=INTERVAL, days=DAYS):
    raw_kl = get_historical_klines(symbol, interval, days)
    if not raw_kl:
        print("No kline data available, exiting.")
        return [], []

    opens = np.array([float(k[1]) for k in raw_kl], dtype=float)
    highs = np.array([float(k[2]) for k in raw_kl], dtype=float)
    lows  = np.array([float(k[3]) for k in raw_kl], dtype=float)
    closes = np.array([float(k[4]) for k in raw_kl], dtype=float)
    open_times = np.array([k[0] for k in raw_kl], dtype=np.int64)

    n = closes.shape[0]
    print(f"[INFO] Backtest sample size: {n} bars")

    # Indicators
    ema12 = ema_series(closes, 12)
    ema26 = ema_series(closes, 26)
    ema50 = ema_series(closes, 50)
    ema200 = ema_series(closes, 200)
    atr14 = atr_series(highs, lows, closes, 14)

    high20_prev = rolling_max_prev(highs, 20)
    low20_prev  = rolling_min_prev(lows, 20)

    atr_pct = atr14 / closes   # Volatility as % of price

    # Ensure all indicators are valid before generating signals
    start_idx = max(200, 20, 14 + 1)

    # Trend filters
    trend_long = ema50 > ema200
    trend_short = ema50 < ema200

    short_trend_fast = ema12 < ema26
    long_trend_fast = ema12 > ema26

    # Breakout / breakdown filters
    breakout_up = closes > high20_prev
    breakdown_down = closes < low20_prev

    # Volatility filter
    vol_ok = (atr_pct >= MIN_ATR_PCT) & (atr_pct <= MAX_ATR_PCT)

    # Vectorized candidate signals
    long_candidate = trend_long & long_trend_fast & breakout_up & vol_ok
    short_candidate = trend_short & short_trend_fast & breakdown_down & vol_ok

    # Backtest state
    position = 0      # 0=flat, 1=long, -1=short
    entry_price = None
    tp_price = None
    sl_price = None
    entry_time = None

    trades = []
    balance_curve = [1.0]
    peak = 1.0
    max_drawdown = 0.0
    consecutive_losses = 0
    max_consecutive_losses = 0

    print("\n[INFO] Starting v2 single-pass backtest...\n")

    for i in range(start_idx, n):
        price = closes[i]
        atr_now = atr14[i]

        if np.isnan(atr_now) or atr_now <= 0:
            continue

        # ========== Position management ==========
        if position != 0:
            close_pos = False
            reason = None

            # Update trailing stop
            if position == 1:   # Long
                trail_candidate = price - ATR_TRAIL_MULT * atr_now
                if sl_price is not None:
                    sl_price = max(sl_price, trail_candidate)
                else:
                    sl_price = trail_candidate
            elif position == -1:  # Short
                trail_candidate = price + ATR_TRAIL_MULT * atr_now
                if sl_price is not None:
                    sl_price = min(sl_price, trail_candidate)
                else:
                    sl_price = trail_candidate

            # Check TP / SL
            if position == 1:
                if tp_price is not None and price >= tp_price:
                    close_pos = True
                    reason = "TP_long"
                elif sl_price is not None and price <= sl_price:
                    close_pos = True
                    reason = "SL_long"
            else:  # Short
                if tp_price is not None and price <= tp_price:
                    close_pos = True
                    reason = "TP_short"
                elif sl_price is not None and price >= sl_price:
                    close_pos = True
                    reason = "SL_short"

            # Trend-based exit fail-safe
            if not close_pos:
                if position == 1 and ema12[i] < ema26[i]:
                    close_pos = True
                    reason = "EMA_reverse_long"
                elif position == -1 and ema12[i] > ema26[i]:
                    close_pos = True
                    reason = "EMA_reverse_short"

            if close_pos:
                # Long: PnL = (exit-entry)/entry
                # Short: PnL = (entry-exit)/entry
                if position == 1:
                    pnl = (price - entry_price) / entry_price
                else:
                    pnl = (entry_price - price) / entry_price

                trades.append(pnl)

                last_balance = balance_curve[-1]
                new_balance = last_balance * (1 + pnl)
                balance_curve.append(new_balance)

                if new_balance > peak:
                    peak = new_balance
                dd = (peak - new_balance) / peak
                max_drawdown = max(max_drawdown, dd)

                if pnl < 0:
                    consecutive_losses += 1
                else:
                    if consecutive_losses > max_consecutive_losses:
                        max_consecutive_losses = consecutive_losses
                    consecutive_losses = 0

                position = 0
                entry_price = tp_price = sl_price = entry_time = None

                # Skip opening a new trade on the same bar
                continue

        # ========== Entry logic ==========
        if position == 0:
            opened = False

            # Try long first
            if long_candidate[i]:
                entry = price
                tp = entry + TP_MULT * atr_now
                sl = entry - SL_MULT * atr_now
                if sl < 0:
                    pass
                else:
                    rr = (tp - entry) / max(entry - sl, 1e-9)
                    if rr >= MIN_RR:
                        position = 1
                        entry_price = entry
                        tp_price = tp
                        sl_price = sl
                        entry_time = open_times[i]
                        opened = True

            # If no long trade triggered, try short
            if (not opened) and short_candidate[i]:
                entry = price
                tp = entry - TP_MULT * atr_now
                sl = entry + SL_MULT * atr_now
                rr = (entry - tp) / max(sl - entry, 1e-9)
                if rr >= MIN_RR:
                    position = -1
                    entry_price = entry
                    tp_price = tp
                    sl_price = sl
                    entry_time = open_times[i]
                    opened = True

    # Force-close at final bar
    if position != 0 and entry_price is not None:
        last_price = closes[-1]
        if position == 1:
            pnl = (last_price - entry_price) / entry_price
        else:
            pnl = (entry_price - last_price) / entry_price
        trades.append(pnl)
        last_balance = balance_curve[-1]
        new_balance = last_balance * (1 + pnl)
        balance_curve.append(new_balance)

    # Results
    print("\n=================== 📊 v2 Backtest Results ===================")
    if trades:
        tr = np.array(trades, dtype=float)
        total = tr.shape[0]
        wins = (tr > 0).sum()
        loses = (tr <= 0).sum()
        winrate = wins / total * 100
        avg_pnl = tr.mean() * 100
        max_win = tr.max() * 100
        max_loss = tr.min() * 100

        print(f"Total trades: {total}")
        print(f"Win rate: {winrate:.2f}%")
        print(f"Average PnL per trade: {avg_pnl:.3f}%")
        print(f"Largest win: {max_win:.2f}%")
        print(f"Largest loss: {max_loss:.2f}%")
        print(f"Max consecutive losses: {max_consecutive_losses}")
        print(f"Max drawdown: {max_drawdown * 100:.2f}%")
        print(f"Final equity multiple: {balance_curve[-1]:.3f}x")
        print(f"Balance curve points: {len(balance_curve)}")
    else:
        print("No trades triggered.")

    print("====================================================\n")
    return trades, balance_curve


if __name__ == "__main__":
    run_backtest_v2()
