"""Скилл «Режимщик» — классификация рыночного режима."""
from __future__ import annotations

from typing import Any, Dict, List

from core.llm import ensemble_structured
from core.neo4j_client import Neo4jClient
from skills.common import MARKET_REGIMES

NAME = "regime_classifier"
AUTONOMY = "autonomous"


def _market_summary(market_data: Dict[str, Any], asset: str) -> str:
    """Краткое текстовое описание рыночных данных для промпта."""
    lines = [f"Актив: {asset}"]
    ohlcv = market_data.get("ohlcv", [])
    if ohlcv:
        last = ohlcv[-1]
        lines.append(f"Последняя цена: {last.get('close', 'N/A')}")
        lines.append(f"Диапазон: {last.get('low', 'N/A')} - {last.get('high', 'N/A')}")
        lines.append(f"Объём: {last.get('volume', 'N/A')}")
    for k, v in list(market_data.get("indicators", {}).items())[:8]:
        lines.append(f"{k}: {v}")
    for k, v in market_data.get("macro", {}).items():
        lines.append(f"{k}: {v}")
    return "\n".join(lines)


def _graph_context(neo4j: Neo4jClient) -> str:
    """Признаки режимов и стратегии по режимам из графа."""
    feature_lines: List[str] = []
    strategy_lines: List[str] = []
    for regime in MARKET_REGIMES:
        feats = neo4j.get_regime_features(regime)
        if feats:
            feature_lines.append(f"Режим {regime}:")
            feature_lines += [
                f"  - {f.get('feature', '?')}: {f.get('value', 'N/A')} (conf: {f.get('confidence', 'N/A')})"
                for f in feats[:5]
            ]
        for s in neo4j.get_strategies_by_regime(regime)[:3]:
            strategy_lines.append(
                f"  [{regime}] {s.get('strategy', '?')}: "
                f"win_rate={s.get('win_rate', 'N/A')}, conf={s.get('confidence', 'N/A')}"
            )
    return "\n".join(feature_lines + ["\nСтратегии по режимам:"] + strategy_lines[:20])


def _build_prompt(market_summary: str, graph_context: str) -> str:
    return f"""Ты — эксперт по макроэкономике и рыночным режимам. Классифицируй текущий режим.

РЫНОЧНЫЕ ДАННЫЕ:
{market_summary}

КОНТЕКСТ ИЗ ГРАФА ЗНАНИЙ:
{graph_context}

ТРЕБОВАНИЯ:
1. Основной и дополнительный режим (Bull / Bear / Sideways / High Volatility / Low Liquidity / Trending / Mean Reverting).
2. Для каждого — ключевые признаки и уверенность (0.0–1.0).
3. Стратегии, которые работали в этом режиме, и которых стоит избегать.
4. Предупреждения и риски.

Формат ответа — строго JSON:
{{
  "primary_regime": {{"name": "Sideways", "confidence": 0.85, "indicators": ["ADX < 20"]}},
  "secondary_regime": {{"name": "Low Liquidity", "confidence": 0.72, "indicators": ["спред расширился"]}},
  "recommended_strategies": [{{"name": "Grid Trading", "expected_win_rate": 0.62, "rationale": "..."}}],
  "avoid_strategies": [{{"name": "Momentum Breakout", "expected_win_rate": 0.28, "rationale": "..."}}],
  "warnings": ["возможен ложный пробой"],
  "overall_confidence": 0.81
}}

Только JSON, без markdown.
"""


def run(
    neo4j: Neo4jClient,
    market_data: Dict[str, Any],
    current_strategy: str = "",
    asset: str = "BTC/USDT",
) -> Dict[str, Any]:
    """Классификация рыночного режима и подбор стратегий."""
    prompt = _build_prompt(_market_summary(market_data, asset), _graph_context(neo4j))
    result = ensemble_structured(prompt, "primary_regime", temperature=0.2, max_tokens=3500)
    data = result["data"]

    if not data:
        return {
            "status": "partial",
            "asset": asset,
            "regime": {"name": "unknown", "confidence": 0},
            "raw_text": result["best_answer"],
            "note": "Не удалось получить структурированный JSON",
        }

    primary = data.get("primary_regime", {"name": "unknown", "confidence": 0})
    avoid = data.get("avoid_strategies", [])

    strategy_warning = None
    if current_strategy:
        for a in avoid:
            if current_strategy.lower() in a.get("name", "").lower():
                strategy_warning = (
                    f"Ваша стратегия '{current_strategy}' имеет низкий win rate "
                    f"({a.get('expected_win_rate', '?')}) в режиме {primary.get('name')}"
                )
                break

    return {
        "status": "ok",
        "asset": asset,
        "primary_regime": primary,
        "secondary_regime": data.get("secondary_regime", {}),
        "recommended_strategies": data.get("recommended_strategies", []),
        "avoid_strategies": avoid,
        "warnings": data.get("warnings", []),
        "current_strategy_warning": strategy_warning,
        "overall_confidence": data.get("overall_confidence", primary.get("confidence", 0)),
        "ensemble_agreement": result["agreement_level"],
        "models_used": result["models_used"],
    }
