import time
from binance.spot import Spot
import numpy as np


# ================== Tunable Parameters ==================
DAYS = 700            # Backtest length in days
INTERVAL = "15m"      # K-line interval
SYMBOL = "BTCUSDT"

TP_MULT = 2.5         # Initial take profit = ATR * 2.5
SL_MULT = 1.0         # Initial stop loss = ATR * 1.0
ATR_TRAIL_MULT = 1.5  # Trailing stop distance = ATR * 1.5
MIN_RR = 1.5          # Minimum risk/reward threshold

N_HIGH = 20           # Longs: break above the prior N_HIGH highs
N_LOW = 20            # Shorts: break below the prior N_LOW lows
# ==============================================


# 1. Download historical klines (public endpoint, no API key)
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

    print(f"[INFO] Finished download: {len(klines)} klines")
    return klines


# 2. Indicators: EMA / ATR / rolling high & low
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


# 3. v3 simplified multi-factor backtest: trend + structure + ATR risk control
def run_backtest_v3(symbol=SYMBOL, interval=INTERVAL, days=DAYS):
    raw_kl = get_historical_klines(symbol, interval, days)
    if not raw_kl:
        print("No kline data available, exiting.")
        return [], []

    highs = np.array([float(k[2]) for k in raw_kl], dtype=float)
    lows  = np.array([float(k[3]) for k in raw_kl], dtype=float)
    closes = np.array([float(k[4]) for k in raw_kl], dtype=float)
    open_times = np.array([k[0] for k in raw_kl], dtype=np.int64)

    n = closes.shape[0]
    print(f"[INFO] Backtest sample size: {n} bars")

    ema12 = ema_series(closes, 12)
    ema26 = ema_series(closes, 26)
    ema50 = ema_series(closes, 50)
    ema200 = ema_series(closes, 200)

    atr14 = atr_series(highs, lows, closes, 14)
    high_prev = rolling_max_prev(highs, N_HIGH)
    low_prev  = rolling_min_prev(lows, N_LOW)

    # Require all indicators to have valid history
    start_idx = max(200, N_HIGH, N_LOW, 14 + 1)

    # Medium-term trend
    trend_long_mid = ema50 > ema200
    trend_short_mid = ema50 < ema200

    # Short-term trend
    trend_long_short = ema12 > ema26
    trend_short_short = ema12 < ema26

    # Structural breakout / breakdown
    breakout_up = closes > high_prev
    breakdown_dn = closes < low_prev

    # Candidate signals (intentionally minimal)
    long_candidate = (
        trend_long_mid &
        trend_long_short &
        breakout_up
    )

    short_candidate = (
        trend_short_mid &
        trend_short_short &
        breakdown_dn
    )

    print(f"[DEBUG] Total long candidates: {int(long_candidate.sum())}")
    print(f"[DEBUG] Total short candidates: {int(short_candidate.sum())}")

    position = 0  # 0 = flat, 1 = long, -1 = short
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

    print("\n[INFO] Starting v3 simplified multi-factor backtest...\n")

    for i in range(start_idx, n):
        price = closes[i]
        atr_now = atr14[i]
        if np.isnan(atr_now) or atr_now <= 0:
            continue

        # ===== Position management =====
        if position != 0:
            close_pos = False

            # Update trailing stop
            if position == 1:
                trail_candidate = price - ATR_TRAIL_MULT * atr_now
                if sl_price is not None:
                    sl_price = max(sl_price, trail_candidate)
                else:
                    sl_price = trail_candidate
            else:
                trail_candidate = price + ATR_TRAIL_MULT * atr_now
                if sl_price is not None:
                    sl_price = min(sl_price, trail_candidate)
                else:
                    sl_price = trail_candidate

            # TP / SL checks
            if position == 1:
                if tp_price is not None and price >= tp_price:
                    close_pos = True
                elif sl_price is not None and price <= sl_price:
                    close_pos = True
            else:
                if tp_price is not None and price <= tp_price:
                    close_pos = True
                elif sl_price is not None and price >= sl_price:
                    close_pos = True

            # Short-term trend reversal exit
            if not close_pos:
                if position == 1 and ema12[i] < ema26[i]:
                    close_pos = True
                elif position == -1 and ema12[i] > ema26[i]:
                    close_pos = True

            if close_pos:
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
                continue

        # ===== Entry logic =====
        if position == 0:
            opened = False

            # Try long first
            if long_candidate[i]:
                entry = price
                tp = entry + TP_MULT * atr_now
                sl = entry - SL_MULT * atr_now
                if sl > 0:
                    rr = (tp - entry) / max(entry - sl, 1e-9)
                    if rr >= MIN_RR:
                        position = 1
                        entry_price = entry
                        tp_price = tp
                        sl_price = sl
                        entry_time = open_times[i]
                        opened = True

            # If no long, check for short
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

    # Force-close final bar if still in position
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
    print("\n=================== 📊 v3 Backtest Results ===================")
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
    run_backtest_v3()
