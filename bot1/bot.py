import os
import time
import json
from typing import Dict, Any, List

from dotenv import load_dotenv
from binance.spot import Spot as SpotClient
from binance.error import ClientError

from strategy_local import get_local_signal
from strategy_llm import get_llm_signal

"""
This trading bot is provided for research and educational use only.

The default rule-based strategy and the optional LLM strategy have both shown
negative long-term expectancy in historical backtesting. This script is *not*
a profitable automated trading system and should not be used for real-money
trading or leverage execution.

Paper trading only.
"""


load_dotenv()

BINANCE_API_KEY = os.getenv("BINANCE_API_KEY")
BINANCE_API_SECRET = os.getenv("BINANCE_API_SECRET")
BINANCE_BASE_URL = os.getenv("BINANCE_BASE_URL")  # optional

USE_LLM = False  # default to local rule-based strategy


def create_client() -> SpotClient:
    if not BINANCE_API_KEY or not BINANCE_API_SECRET:
        raise RuntimeError("BINANCE_API_KEY / BINANCE_API_SECRET not set in environment.")
    if BINANCE_BASE_URL:
        return SpotClient(api_key=BINANCE_API_KEY, api_secret=BINANCE_API_SECRET, base_url=BINANCE_BASE_URL)
    return SpotClient(api_key=BINANCE_API_KEY, api_secret=BINANCE_API_SECRET)


def get_server_timestamp(client: SpotClient) -> int:
    server_time = client.time()
    return int(server_time["serverTime"])


def print_account_summary(client: SpotClient) -> None:
    try:
        ts = get_server_timestamp(client)
        account_info = client.account(timestamp=ts)
    except ClientError as e:
        print(f"[ERROR] Failed to fetch account info: {e}")
        return

    print("=== Account Balances (non-zero) ===")
    for balance in account_info.get("balances", []):
        free = float(balance["free"])
        locked = float(balance["locked"])
        if free > 0.0 or locked > 0.0:
            print(f"{balance['asset']}: free={free}, locked={locked}")
    print("===================================")


def fetch_recent_klines(client: SpotClient, symbol: str, interval: str = "5m", limit: int = 50) -> List[Dict[str, Any]]:
    try:
        raw = client.klines(symbol, interval, limit=limit)
    except ClientError as e:
        print(f"[ERROR] Failed to fetch klines: {e}")
        return []

    klines = []
    for k in raw:
        klines.append(
            {
                "open_time": k[0],
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "volume": float(k[5]),
                "close_time": k[6],
            }
        )
    return klines


def get_price(client: SpotClient, symbol: str) -> float:
    try:
        ticker = client.ticker_price(symbol)
        return float(ticker["price"])
    except ClientError as e:
        print(f"[ERROR] Failed to fetch price: {e}")
        return 0.0


def paper_trading_loop(symbol: str = "BTCUSDT", interval_sec: int = 60, kline_interval: str = "5m", kline_limit: int = 50) -> None:
    client = create_client()
    print_account_summary(client)

    position_state: Dict[str, Any] = {
        "side": "flat",       # "flat", "long", "short"
        "entry_price": None,
        "size": 0.0,
        "take_profit": None,
        "stop_loss": None,
    }

    print("\n=== Starting paper-trading loop (no real orders) ===")

    while True:
        price = get_price(client, symbol)
        if price <= 0.0:
            time.sleep(interval_sec)
            continue

        klines = fetch_recent_klines(client, symbol, kline_interval, kline_limit)

        market_context = {
            "symbol": symbol,
            "timestamp": int(time.time() * 1000),
            "price": price,
            "kline_interval": kline_interval,
            "klines": klines,
            "position": position_state,
        }

        debug_ctx = {
            "symbol": market_context["symbol"],
            "price": market_context["price"],
            "kline_interval": market_context["kline_interval"],
            "position": market_context["position"],
        }
        print("\n--- New tick ---")
        print(json.dumps(debug_ctx, indent=2))

        if USE_LLM:
            signal = get_llm_signal(market_context)
            source = "LLM"
        else:
            signal = get_local_signal(market_context)
            source = "LOCAL"

        print(f"[{source} SIGNAL] {signal}")

        action = signal.get("action", "hold")
        tp = signal.get("take_profit")
        sl = signal.get("stop_loss")
        confidence = float(signal.get("confidence", 0.0))

        if confidence < 0.55:
            print(f"[INFO] Low confidence ({confidence:.2f}), ignoring signal.")
            time.sleep(interval_sec)
            continue

        # Simple paper-trading state update
        if position_state["side"] == "flat":
            if action in ("long", "short"):
                position_state["side"] = action
                position_state["entry_price"] = price
                position_state["size"] = 1.0
                position_state["take_profit"] = tp
                position_state["stop_loss"] = sl
                print(f"[PAPER] Opened {action} at {price}, tp={tp}, sl={sl}")
            else:
                print("[PAPER] No position, holding.")
        else:
            entry = position_state["entry_price"]
            tp_price = position_state["take_profit"]
            sl_price = position_state["stop_loss"]
            side = position_state["side"]

            close_reason = None

            if side == "long":
                if tp_price is not None and price >= tp_price:
                    close_reason = f"Hit take profit ({price} >= {tp_price})"
                if sl_price is not None and price <= sl_price:
                    close_reason = f"Hit stop loss ({price} <= {sl_price})"
            elif side == "short":
                if tp_price is not None and price <= tp_price:
                    close_reason = f"Hit take profit ({price} <= {tp_price})"
                if sl_price is not None and price >= sl_price:
                    close_reason = f"Hit stop loss ({price} >= {sl_price})"

            if action == "close":
                close_reason = "Received close signal"

            if close_reason and entry is not None:
                if side == "long":
                    pnl_pct = (price - entry) / entry * 100.0
                else:
                    pnl_pct = (entry - price) / entry * 100.0
                print(f"[PAPER] Closed {side} at {price}, entry={entry}, pnl={pnl_pct:.2f}% | Reason: {close_reason}")

                position_state = {
                    "side": "flat",
                    "entry_price": None,
                    "size": 0.0,
                    "take_profit": None,
                    "stop_loss": None,
                }
            else:
                print(
                    f"[PAPER] Holding {side}, entry={entry}, "
                    f"current={price}, tp={tp_price}, sl={sl_price}"
                )

        time.sleep(interval_sec)


if __name__ == "__main__":
    paper_trading_loop("BTCUSDT", interval_sec=60, kline_interval="5m", kline_limit=50)
