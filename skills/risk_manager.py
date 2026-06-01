"""Скилл «Рисколог» — оценка и контроль рисков на уровне портфеля."""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List

from core.llm import ensemble_structured
from core.neo4j_client import Neo4jClient
from skills.analyst import pearson

NAME = "risk_manager"
AUTONOMY = "autonomous"


def historical_var(returns: List[float], confidence: float = 0.95) -> float:
    """Исторический VaR (чистая функция)."""
    if not returns:
        return 0.0
    ordered = sorted(returns)
    idx = max(0, min(int(len(ordered) * (1 - confidence)), len(ordered) - 1))
    return abs(ordered[idx])


def portfolio_correlations(bots: List[Dict]) -> List[Dict]:
    """Корреляции доходностей между ботами (чистая функция)."""
    correlations = []
    for i, a in enumerate(bots):
        for j, b in enumerate(bots[i + 1:], i + 1):
            ra, rb = a.get("returns", []), b.get("returns", [])
            if len(ra) < 3 or len(rb) < 3:
                continue
            n = min(len(ra), len(rb))
            correlations.append({
                "bot_a": a.get("name", f"bot_{i}"),
                "bot_b": b.get("name", f"bot_{j}"),
                "correlation": round(pearson(ra, rb), 3),
                "window": n,
            })
    return correlations


def _bot_metrics(bots: List[Dict]) -> List[Dict]:
    metrics = []
    for i, bot in enumerate(bots):
        returns = bot.get("returns", [])
        mean_ret = sum(returns) / len(returns) if returns else 0
        std_ret = math.sqrt(sum((r - mean_ret) ** 2 for r in returns) / len(returns)) if returns else 0
        metrics.append({
            "name": bot.get("name", f"bot_{i}"),
            "var_95": round(historical_var(returns), 4),
            "mean_return": round(mean_ret, 4),
            "std": round(std_ret, 4),
            "sharpe": round(mean_ret / std_ret, 2) if std_ret > 0 else 0,
            "capital_pct": bot.get("capital_pct", 0),
        })
    return metrics


def _black_swan_context(neo4j: Neo4jClient) -> str:
    events = neo4j.get_black_swan_events()
    if not events:
        return "Нет данных о чёрных лебедях в графе."
    return "\n".join(
        f"  {e.get('event', '?')} ({e.get('date', '?')}): {e.get('asset', '?')} impact={e.get('impact', '?')}"
        for e in events[:10]
    )


def _build_prompt(portfolio: Dict, metrics: Dict, correlations: List[Dict], black_swan: str) -> str:
    return f"""Ты — риск-менеджер портфеля. Проанализируй риски и дай рекомендации.

ПОРТФЕЛЬ:
{json.dumps(portfolio, ensure_ascii=False, indent=2)}

РАСЧЁТНЫЕ МЕТРИКИ:
{json.dumps(metrics, ensure_ascii=False, indent=2)}

КОРРЕЛЯЦИИ БОТОВ:
{json.dumps(correlations, ensure_ascii=False, indent=2)}

ЧЁРНЫЕ ЛЕБЕДИ (из графа):
{black_swan}

ТРЕБОВАНИЯ: VaR / просадка / концентрация, сценарный анализ, практические рекомендации,
уровень угрозы (low/medium/high/critical), уверенность.

Формат — строго JSON:
{{
  "risk_assessment": {{"portfolio_var_95": 0.085, "expected_dd": 0.12, "concentration_score": 0.74, "level": "high"}},
  "scenarios": [{{"name": "BTC -15%", "portfolio_impact": -0.23, "probability": 0.15}}],
  "recommendations": [{{"action": "Снизить позиции на 30%", "votes": "3/3", "urgency": "immediate"}}],
  "warnings": ["Высокая корреляция BTC-ETH"], "confidence": 0.89, "overall_level": "high"
}}

Только JSON, без markdown.
"""


def run(neo4j: Neo4jClient, portfolio: Dict[str, Any], market_data: Dict[str, Any] = None) -> Dict[str, Any]:
    """Анализ рисков портфеля."""
    bots = portfolio.get("bots", [])
    all_returns = [r for bot in bots for r in bot.get("returns", [])]
    total_capital = sum(b.get("capital_pct", 0) for b in bots)
    concentration = (
        sum(b.get("capital_pct", 0) ** 2 for b in bots) / (total_capital ** 2)
        if total_capital > 0 else 0
    )

    metrics = {
        "portfolio_var_95": round(historical_var(all_returns), 4),
        "total_bots": len(bots),
        "concentration_score": round(concentration, 3),
        "bot_metrics": _bot_metrics(bots),
    }
    correlations = portfolio_correlations(bots)

    prompt = _build_prompt(portfolio, metrics, correlations, _black_swan_context(neo4j))
    result = ensemble_structured(prompt, "risk_assessment", temperature=0.2, max_tokens=3500)
    data = result["data"]

    return {
        "status": "ok",
        "portfolio_id": portfolio.get("id", "default"),
        "metrics": metrics,
        "correlations": correlations,
        "risk_assessment": data.get("risk_assessment", {}),
        "scenarios": data.get("scenarios", []),
        "recommendations": data.get("recommendations", []),
        "warnings": data.get("warnings", []),
        "overall_level": data.get("overall_level", "medium"),
        "confidence": data.get("confidence", 0.5),
        "ensemble_agreement": result["agreement_level"],
        "models_used": result["models_used"],
    }
