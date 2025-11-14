# Binance BTCUSDT Trading Bot & Backtesting Framework (Research Project)

> **Important Notice**  
> This project is for research and educational purposes only.  
> All included strategies have negative long-term expectancy on BTCUSDT 15m data.  
> This is NOT a profitable automated trading bot and must NOT be used for real trading.

This repository provides a clean Pythonic framework for:

- Connecting to Binance Spot and Isolated Margin accounts
- Running a rule-based trading strategy in a live or paper-trading loop
- Integrating LLM-based signals (optional)
- Running high-performance vectorized backtests on historical K-line data

This project is for **research and educational purposes only**.  
All strategies implemented here have shown **negative long-term expectancy** on BTCUSDT 15-minute data across ~700 days of history.

The goal of this repository is to demonstrate:

- How to structure a trading bot
- How to design modular strategies
- How to build and run vectorized backtests
- How to validate whether a strategy actually works (most do not)

This is **not** intended for real trading or high leverage use.

---

## Features

### Trading Bot

- Binance Spot connectivity (and compatible with Isolated Margin via API keys)
- Local rule-based strategy (EMA + breakout + ATR)
- Optional LLM strategy interface (OpenAI)
- Paper-trading mode with simulated positions (no live orders by default)

### Backtesting

- Fully vectorized Numpy-based computation
- EMA / ATR / breakout logic
- Long/short entries
- ATR-based stop loss and take profit
- ATR trailing stop
- Transaction fee model included

### Utilities

- Shared indicators module (EMA, ATR, rolling high/low)
- Configurable parameters
- Extensible architecture for new strategies

---

## Project Structure

```text
.
├── bot.py
├── strategy_local.py
├── strategy_llm.py
├── backtest_v1.py
├── backtest_v2.py
├── backtest_v3.py
├── common_indicators.py
├── requirements.txt
├── .env.example
└── README.md
```

## Installation

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Environment Variables

Copy `.env.example`:

```bash
cp .env.example .env
```

Set your Binance keys:

```
BINANCE_API_KEY=your_binance_api_key
BINANCE_API_SECRET=your_binance_api_secret
```

```bash
# Optional: Binance Testnet
# BINANCE_BASE_URL=https://testnet.binance.vision
```

```bash
# Optional: OpenAI (for LLM strategy)
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-4.1-mini
```

## Running Backtests

All backtests use public market data via the Binance Spot client and do not require API keys.

### Backtest v1

```bash
python backtest_v1.py
```

Simple trend + breakout strategy (long only, no fees, baseline).

### Backtest v2

```bash
python backtest_v2.py
```

Adds short-side logic and trailing stop. Still rule-based and naive.

### Backtest v3 (recommended for analysis)

```bash
python backtest_v3.py
```

Simplified multi-factor strategy with:

- Medium and short-term trend filters (EMA)
- Structural breakout/breakdown (rolling high/low)
- ATR-based TP/SL
- ATR trailing stop
- Fee model (open + close)

For BTCUSDT 15-minute data over ~700 days, all implemented strategies show:

- Negative average return per trade
- Significant drawdowns
- Degraded performance when including realistic fees

## Running the Bot (Paper Trading Loop)

```bash
python bot.py
```

The bot will:

- Connect to Binance using keys from `.env`
- Print account balances (to verify connectivity)
- Periodically fetch BTCUSDT price and recent K-lines
- Call either:
  - `strategy_local.get_local_signal(...)` (default), or
  - `strategy_llm.get_llm_signal(...)` (if enabled)
- Simulate position state in memory (no live orders)

To enable LLM-driven signals, set:

```python
USE_LLM = True
```

inside `bot.py`.

By default, `USE_LLM = False` to avoid OpenAI API usage.

## Strategy Results (High-Level Summary)

On BTCUSDT 15m data over ~700 days:

- Total trades: on the order of 800–1700, depending on version
- Win rate: typically 30–35%
- Average PnL per trade: negative
- Max drawdown: often 30–35% (or worse with leverage)
- Final equity multiple: typically 0.7–0.8x

These are pre-selection experiments and intentionally left "as is" to show that:

> Most simple rule-based strategies that look reasonable on paper  
> do not survive realistic backtesting with fees.

## Disclaimer

This repository is not financial advice.  
The implemented strategies are intentionally simple and have shown negative expectancy in historical backtesting.  
They are provided solely for quantitative research practice and system design demonstration.

Do **not** use this software for real leveraged trading.  
The author assumes no responsibility for any financial loss.

## Possible Extensions

If you want to extend this project, potential directions include:

- Different timeframes (1h, 4h, 1D)
- Multi-asset backtesting (ETHUSDT, SOLUSDT, etc.)
- Additional features: volume, funding rates, open interest
- Walk-forward analysis and cross-validation
- Machine-learning-based signal models instead of fixed rules

