"""Скилл «Гипотезёр» — генерация торговых гипотез на основе графа знаний."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from core.llm import ensemble_structured
from core.neo4j_client import Neo4jClient
from skills.common import extract_indicators, graph_context_text, unique_by

NAME = "hypothesizer"
AUTONOMY = "active"


def _fetch_context(neo4j: Neo4jClient, indicators: List[str], regime_hint: str) -> Dict[str, List[Dict]]:
    """Собирает релевантные стратегии и характеристики режима из графа."""
    strategies: List[Dict] = []
    regimes: List[Dict] = []

    for ind in indicators:
        strategies.extend(neo4j.get_related_strategies(ind))
    if regime_hint:
        strategies.extend(neo4j.get_strategies_by_regime(regime_hint))
        regimes.extend(neo4j.get_regime_features(regime_hint))

    dedup = lambda rows: unique_by(rows, lambda r: json.dumps(r, sort_keys=True, default=str))[:10]
    return {"strategies": dedup(strategies), "regimes": dedup(regimes)}


def _build_prompt(query: str, indicators: List[str], regime_hint: str, context: Dict[str, List[Dict]]) -> str:
    return f"""Ты — эксперт по алгоритмической торговле. На основе графа знаний сгенерируй 3–5 торговых гипотез для запроса:
"{query}"

ИНДИКАТОРЫ из запроса: {', '.join(indicators) if indicators else 'не указаны'}
РЕЖИМ РЫНКА: {regime_hint or 'не указан'}

СВЯЗАННЫЕ СТРАТЕГИИ ИЗ ГРАФА:
{graph_context_text(context['strategies'], max_items=15)}
ХАРАКТЕРИСТИКИ РЕЖИМА ИЗ ГРАФА:
{graph_context_text(context['regimes'], max_items=10)}
ТРЕБОВАНИЯ:
1. Каждая гипотеза: название, правило входа/выхода, индикаторы, режим, макро-условия,
   оценочные Sharpe / win rate / max DD, обоснование, уверенность (0.0–1.0).
2. Избегай дублирования существующих стратегий — предлагай новые комбинации.
3. Формат ответа — строго JSON:
{{
  "hypotheses": [
    {{
      "name": "...", "description": "...", "indicators": ["..."], "regime": "...",
      "macro_conditions": "...", "expected_sharpe": 1.2, "expected_win_rate": 0.55,
      "expected_max_dd": 0.12, "rationale": "...", "confidence": 0.85, "novelty_score": 0.7
    }}
  ]
}}

Только JSON, без markdown.
"""


def _enrich(neo4j: Neo4jClient, hypotheses: List[Dict], indicators: List[str], strategies: List[Dict]) -> None:
    """Дополняет гипотезы ссылками на похожие стратегии в графе (in-place)."""
    sources = [r for r in strategies if r.get("strategy")]
    for h in hypotheses:
        try:
            similar = neo4j.run(
                "MATCH (s:Strategy) WHERE s.name CONTAINS $name RETURN s.name as name LIMIT 3",
                {"name": h.get("name", "")},
            )
        except Exception:
            similar = []
        h["similar_in_graph"] = [s["name"] for s in similar]
        h["sources_from_graph"] = sources
        h.setdefault("indicators", indicators)


def run(
    neo4j: Neo4jClient,
    query: str,
    indicators: Optional[List[str]] = None,
    regime_hint: str = "",
) -> Dict[str, Any]:
    """Генерация торговых гипотез."""
    indicators = indicators or extract_indicators(query)
    context = _fetch_context(neo4j, indicators, regime_hint)
    prompt = _build_prompt(query, indicators, regime_hint, context)

    result = ensemble_structured(prompt, "hypotheses", temperature=0.3, max_tokens=4000)
    hypotheses = result["data"].get("hypotheses", [])

    if not hypotheses:
        return {
            "status": "partial",
            "query": query,
            "hypotheses": [],
            "raw_text": result["best_answer"],
            "note": "Не удалось получить структурированный JSON от ансамбля",
        }

    _enrich(neo4j, hypotheses, indicators, context["strategies"])
    avg_conf = sum(h.get("confidence", 0) for h in hypotheses) / len(hypotheses)

    return {
        "status": "ok",
        "query": query,
        "indicators": indicators,
        "regime_hint": regime_hint,
        "hypotheses_count": len(hypotheses),
        "hypotheses": hypotheses,
        "ensemble_agreement": result["agreement_level"],
        "avg_confidence": round(avg_conf, 2),
        "models_used": result["models_used"],
    }
