import json
import os
from typing import Dict, Any

from dotenv import load_dotenv

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore[assignment]


load_dotenv()

_OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
_OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")


def get_llm_signal(market_context: Dict[str, Any]) -> Dict[str, Any]:
    """
    Obtain a trading signal from an LLM, given the market context.

    Returns a dict with:
      - action: "long" / "short" / "close" / "hold"
      - take_profit: optional float
      - stop_loss: optional float
      - confidence: float in [0, 1]
    """
    if not _OPENAI_API_KEY or OpenAI is None:
        # Fallback: no API, just hold
        return {
            "action": "hold",
            "take_profit": None,
            "stop_loss": None,
            "confidence": 0.0,
        }

    client = OpenAI(api_key=_OPENAI_API_KEY)

    prompt = (
        "You are a systematic trading decision engine. "
        "Given the following JSON context (including price, recent klines, and current position), "
        "decide whether to go long, go short, close an existing position, or hold.\n\n"
        "You must respond with a JSON object with the following fields:\n"
        '{ "action": "long|short|close|hold", '
        '"take_profit": float or null, '
        '"stop_loss": float or null, '
        '"confidence": float between 0 and 1 }.\n\n"'
        f"Market context JSON:\n{json.dumps(market_context, ensure_ascii=False)}"
    )

    completion = client.chat.completions.create(
        model=_OPENAI_MODEL,
        messages=[
            {"role": "system", "content": "You output only JSON. No explanations."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=256,
    )

    content = completion.choices[0].message.content or "{}"

    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        return {
            "action": "hold",
            "take_profit": None,
            "stop_loss": None,
            "confidence": 0.0,
        }

    action = data.get("action", "hold")
    tp = data.get("take_profit")
    sl = data.get("stop_loss")
    confidence = float(data.get("confidence", 0.0))

    return {
        "action": action,
        "take_profit": tp,
        "stop_loss": sl,
        "confidence": confidence,
    }
