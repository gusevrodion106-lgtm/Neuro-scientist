"""Скилл «Ансамблер» — построение ансамблей моделей под рыночный режим."""
from __future__ import annotations

import json
from typing import Any, Dict, List

from core.llm import ensemble_structured
from core.neo4j_client import Neo4jClient

NAME = "ensemble_designer"
AUTONOMY = "active"


def _model_correlations(neo4j: Neo4jClient, names: List[str]) -> List[Dict]:
    results: List[Dict] = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            results.extend(neo4j.run(
                "MATCH (m1:Model {name: $a})-[r:CORRELATES_WITH]-(m2:Model {name: $b}) "
                "RETURN r.coefficient as coeff, r.regime as regime",
                {"a": a, "b": b},
            ))
    return results


def _regime_performance(neo4j: Neo4jClient, names: List[str]) -> Dict[str, List[Dict]]:
    performance: Dict[str, List[Dict]] = {}
    for name in names:
        perf = neo4j.run(
            "MATCH (m:Model {name: $name})-[r:PERFORMS_IN]-(regime:Regime) "
            "RETURN regime.name as regime, r.win_rate as win_rate, r.sharpe as sharpe",
            {"name": name},
        )
        if perf:
            performance[name] = perf
    return performance


def _build_prompt(strategies: List[Dict], correlations: List[Dict], performance: Dict[str, List[Dict]]) -> str:
    return f"""Ты — архитектор ансамблей. Построй оптимальную схему ансамбля.

СТРАТЕГИИ/МОДЕЛИ:
{json.dumps(strategies, ensure_ascii=False, indent=2)}

КОРРЕЛЯЦИИ СИГНАЛОВ (из графа):
{json.dumps(correlations, ensure_ascii=False, indent=2)}

ПРОИЗВОДИТЕЛЬНОСТЬ ПО РЕЖИМАМ:
{json.dumps(performance, ensure_ascii=False, indent=2)}

ТРЕБОВАНИЯ: веса моделей по режимам (сумма = 1.0), порог входа, fallback,
мета-модель, проверка на переобучение (walk-forward), ожидаемые метрики.

Формат — строго JSON:
{{
  "ensemble_scheme": {{"Bull": {{"weights": {{"CNN": 0.5}}, "threshold": 0.6}}}},
  "fallback_rules": [{{"if_unavailable": "CNN", "recalculate": {{"RSI": 1.0}}}}],
  "meta_model": "...", "overfitting_check": "...",
  "expected_metrics": {{"sharpe": 1.85, "max_dd": 0.092, "win_rate": 0.64}},
  "rationale": "...", "confidence": 0.82
}}

Только JSON, без markdown.
"""


def run(neo4j: Neo4jClient, strategies: List[Dict[str, Any]], regime_hint: str = "") -> Dict[str, Any]:
    """Построение схемы ансамбля стратегий."""
    names = [s.get("name", f"model_{i}") for i, s in enumerate(strategies)]
    correlations = _model_correlations(neo4j, names)
    performance = _regime_performance(neo4j, names)

    prompt = _build_prompt(strategies, correlations, performance)
    result = ensemble_structured(prompt, "ensemble_scheme", temperature=0.2, max_tokens=4000)
    data = result["data"]

    return {
        "status": "ok",
        "strategies": names,
        "ensemble_scheme": data.get("ensemble_scheme", {}),
        "fallback_rules": data.get("fallback_rules", []),
        "meta_model": data.get("meta_model", ""),
        "overfitting_check": data.get("overfitting_check", ""),
        "expected_metrics": data.get("expected_metrics", {}),
        "rationale": data.get("rationale", ""),
        "confidence": data.get("confidence", 0.5),
        "ensemble_agreement": result["agreement_level"],
        "models_used": result["models_used"],
    }
