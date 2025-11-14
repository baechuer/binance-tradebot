import time
from binance.spot import Spot
import numpy as np


# =====================================================
# 1. Download historical klines (no API key required)
# =====================================================
def get_historical_klines(symbol="BTCUSDT", interval="15m", days=700):
    """
    Download `days` worth of historical klines.
    Binance returns at most 1000 rows per request, so batch the calls.
    """
    client = Spot()  # Public market data – no key required

    klines = []
    limit = 1000

    end_ts = int(time.time() * 1000)
    start_ts = end_ts - days * 24 * 60 * 60 * 1000

    print(f"[INFO] Downloading {symbol} {interval} klines for ~{days} days")

    while start_ts < end_ts:
        raw = client.klines(symbol, interval, limit=limit, startTime=start_ts, endTime=end_ts)
        if not raw:
            break

        klines.extend(raw)

        last_open_time = raw[-1][0]
        start_ts = last_open_time + 1
        print(f"[INFO] Progress: {len(klines)} klines fetched")

    print(f"[INFO] Finished download: {len(klines)} klines")
    return klines


# =====================================================
# 2. Vectorized indicators: EMA / ATR / trailing highs
# =====================================================
def ema_series(values: np.ndarray, period: int) -> np.ndarray:
    """
    Simple EMA calculated in O(N) for the whole series.
    values: close-price array
    """
    n = values.shape[0]
    ema = np.empty(n, dtype=float)
    alpha = 2.0 / (period + 1)
    ema[0] = values[0]
    for i in range(1, n):
        ema[i] = alpha * values[i] + (1 - alpha) * ema[i - 1]
    return ema


def atr_series(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    """
    Standard ATR calculation:
      TR = max(high-low, |high-prev_close|, |low-prev_close|)
      ATR = simple moving average of TR
    Returns an array with the same length as close; the first period-1 values are NaN.
    """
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
    """
    Compute the maximum of the previous `window` candles, excluding the current bar:
      out[i] = max(values[i-window : i])

    This allows a “break the prior high” condition rather than the impossible “break the bar you are on”.
    """
    n = values.shape[0]
    out = np.full(n, np.nan, dtype=float)
    for i in range(window, n):
        out[i] = np.max(values[i - window : i])
    return out


# =====================================================
# 3. Vectorized signal generation + single-pass backtest
# =====================================================
def run_backtest(symbol="BTCUSDT", interval="15m", days=700):
    raw_kl = get_historical_klines(symbol, interval, days)
    if not raw_kl:
        print("No kline data available, exiting.")
        return [], []

    # Convert to numpy arrays
    opens = np.array([float(k[1]) for k in raw_kl], dtype=float)
    highs = np.array([float(k[2]) for k in raw_kl], dtype=float)
    lows  = np.array([float(k[3]) for k in raw_kl], dtype=float)
    closes = np.array([float(k[4]) for k in raw_kl], dtype=float)
    open_times = np.array([k[0] for k in raw_kl], dtype=np.int64)

    n = closes.shape[0]
    print(f"[INFO] Backtest sample size: {n} bars")

    # --------- Pre-compute indicators: EMA12, EMA26, ATR14, previous 20-bar high ---------
    ema_fast = ema_series(closes, 12)
    ema_slow = ema_series(closes, 26)
    atr14    = atr_series(highs, lows, closes, period=14)
    high20_prev = rolling_max_prev(highs, window=20)

    # First index where all indicators are defined
    start_idx = max(26, 14 + 1, 20)

    # ========= Vectorized signal: uptrend + 20-bar breakout =========
    trend_up = ema_fast > ema_slow
    breakout_up = closes > high20_prev
    long_signal = trend_up & breakout_up  # Candidate long entries

    # ========= Backtest loop =========
    in_position = False
    entry_price = None
    tp_price = None
    sl_price = None
    entry_time = None

    trades = []
    balance_curve = [1.0]  # Start with normalized equity of 1
    peak = 1.0
    max_drawdown = 0.0
    consecutive_losses = 0
    max_consecutive_losses = 0

    print("\n[INFO] Starting single-pass backtest...\n")

    for i in range(start_idx, n):
        price = closes[i]

        # ================= Exit logic =================
        if in_position:
            close_pos = False
            reason = None

            # Take-profit / stop-loss
            if tp_price is not None and price >= tp_price:
                close_pos = True
                reason = "TP"
            elif sl_price is not None and price <= sl_price:
                close_pos = True
                reason = "SL"
            # EMA crossover exit
            elif ema_fast[i] < ema_slow[i]:
                close_pos = True
                reason = "EMA_reverse"

            if close_pos:
                pnl = (price - entry_price) / entry_price
                trades.append(pnl)

                last_balance = balance_curve[-1]
                new_balance = last_balance * (1 + pnl)
                balance_curve.append(new_balance)

                # Update drawdown
                if new_balance > peak:
                    peak = new_balance
                dd = (peak - new_balance) / peak
                max_drawdown = max(max_drawdown, dd)

                # Track losing streaks
                if pnl < 0:
                    consecutive_losses += 1
                else:
                    if consecutive_losses > max_consecutive_losses:
                        max_consecutive_losses = consecutive_losses
                    consecutive_losses = 0

                in_position = False
                entry_price = None
                tp_price = None
                sl_price = None
                entry_time = None

                # After exit, skip to next bar
                continue

        # ================= Entry logic =================
        if (not in_position) and long_signal[i]:
            atr_now = atr14[i]
            if np.isnan(atr_now) or atr_now <= 0:
                continue

            entry_price = price
            tp_price = entry_price + 2 * atr_now
            sl_price = entry_price - 1 * atr_now
            entry_time = open_times[i]
            in_position = True
            # 继续下一根K线
            continue

    # 如果最后还在持仓，可以用最后收盘价强制平仓
    if in_position and entry_price is not None:
        pnl = (closes[-1] - entry_price) / entry_price
        trades.append(pnl)
        last_balance = balance_curve[-1]
        new_balance = last_balance * (1 + pnl)
        balance_curve.append(new_balance)

    # ==================== 输出结果 ====================
    print("\n=================== 📊 回测结果 ===================")
    if trades:
        trades_arr = np.array(trades, dtype=float)
        total_trades = trades_arr.shape[0]
        win_trades = (trades_arr > 0).sum()
        lose_trades = (trades_arr <= 0).sum()

        winrate = win_trades / total_trades * 100
        avg_pnl = trades_arr.mean() * 100
        max_win = trades_arr.max() * 100
        max_loss = trades_arr.min() * 100

        print(f"总交易次数: {total_trades}")
        print(f"胜率: {winrate:.2f}%")
        print(f"平均收益/交易: {avg_pnl:.3f}%")
        print(f"最大单笔盈利: {max_win:.2f}%")
        print(f"最大单笔亏损: {max_loss:.2f}%")
        print(f"最大连续亏损次数: {max_consecutive_losses}")
        print(f"最大回撤: {max_drawdown * 100:.2f}%")
        print(f"最终资金倍数: {balance_curve[-1]:.3f}x")
        print(f"资金曲线点数: {len(balance_curve)}")
    else:
        print("没有任何交易。")

    print("====================================================\n")
    return trades, balance_curve


if __name__ == "__main__":
    run_backtest(symbol="BTCUSDT", interval="15m", days=700)
