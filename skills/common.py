"""Общие чистые помощники для скиллов."""
from __future__ import annotations

from typing import Any, Dict, List

# Индикаторы, которые умеем распознавать в свободном тексте запроса.
KNOWN_INDICATORS: List[str] = [
    "RSI", "MACD", "ATR", "Bollinger", "OBV", "VWAP", "EMA", "SMA", "ADX",
    "Stochastic", "CCI", "MFI", "Volume", "Funding Rate", "DXY",
]

# Рыночные режимы, по которым строим контекст из графа.
MARKET_REGIMES: List[str] = [
    "Bull", "Bear", "Sideways", "High Volatility", "Low Liquidity",
    "Trending", "Mean Reverting",
]


def extract_indicators(query: str) -> List[str]:
    """Извлекает упомянутые в запросе индикаторы (по списку известных)."""
    low = query.lower()
    return [ind for ind in KNOWN_INDICATORS if ind.lower() in low]


def graph_context_text(rows: List[Dict[str, Any]], max_items: int = 20) -> str:
    """Преобразует строки Cypher-результата в текст для промпта."""
    if not rows:
        return "Нет данных в графе.\n"
    lines = []
    for i, row in enumerate(rows[:max_items], 1):
        body = "; ".join(f"{k}: {v}" for k, v in row.items() if v is not None)
        lines.append(f"  {i}. {body}")
    return "\n".join(lines) + "\n"


def unique_by(rows: List[Dict[str, Any]], key) -> List[Dict[str, Any]]:
    """Убирает дубликаты по результату функции `key(row)`."""
    seen = set()
    out = []
    for row in rows:
        k = key(row)
        if k not in seen:
            seen.add(k)
            out.append(row)
    return out
