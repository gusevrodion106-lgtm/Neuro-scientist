"""Скилл «Аналитик» — поиск корреляций, построение признаков, оценка значимости."""
from __future__ import annotations

import math
from typing import Any, Dict, List

from core.llm import ensemble_structured
from core.neo4j_client import Neo4jClient
from skills.common import graph_context_text, unique_by

NAME = "analyst"
AUTONOMY = "passive"


def basic_stats(ohlcv: List[Dict]) -> Dict[str, Any]:
    """Базовая статистика по OHLCV (чистая функция)."""
    if not ohlcv or len(ohlcv) < 2:
        return {}
    closes = [float(c["close"]) for c in ohlcv if "close" in c]
    if not closes:
        return {}

    n = len(closes)
    mean = sum(closes) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in closes) / n)
    stats = {
        "count": n,
        "mean_close": round(mean, 4),
        "std_close": round(std, 4),
        "min_close": round(min(closes), 4),
        "max_close": round(max(closes), 4),
        "last_close": round(closes[-1], 4),
    }

    volumes = [float(c["volume"]) for c in ohlcv if "volume" in c]
    if volumes:
        stats["mean_volume"] = round(sum(volumes) / len(volumes), 2)
        stats["last_volume"] = round(volumes[-1], 2)

    trs = []
    for i in range(1, len(ohlcv)):
        high = float(ohlcv[i].get("high", closes[i]))
        low = float(ohlcv[i].get("low", closes[i]))
        prev_close = closes[i - 1]
        trs.append(max(high - low, abs(high - prev_close), abs(low - prev_close)))
    if trs:
        stats["avg_tr"] = round(sum(trs) / len(trs), 4)
    return stats


def pearson(series_a: List[float], series_b: List[float]) -> float:
    """Коэффициент корреляции Пирсона (чистая функция)."""
    n = min(len(series_a), len(series_b))
    if n < 3:
        return 0.0
    a, b = series_a[:n], series_b[:n]
    mean_a, mean_b = sum(a) / n, sum(b) / n
    num = sum((a[i] - mean_a) * (b[i] - mean_b) for i in range(n))
    den_a = math.sqrt(sum((x - mean_a) ** 2 for x in a))
    den_b = math.sqrt(sum((x - mean_b) ** 2 for x in b))
    return num / (den_a * den_b) if den_a and den_b else 0.0


def _collect_series(data: Dict[str, Any]) -> Dict[str, List[float]]:
    """Собирает числовые ряды из ohlcv / features / macro."""
    series: Dict[str, List[float]] = {}
    ohlcv = data.get("ohlcv", [])
    if ohlcv:
        series["close"] = [float(c["close"]) for c in ohlcv if "close" in c]
        series["volume"] = [float(c["volume"]) for c in ohlcv if "volume" in c]
    for source in (data.get("features", {}), data.get("macro", {})):
        for k, v in source.items():
            if isinstance(v, list) and len(v) > 2:
                series[k] = [float(x) for x in v]
    return series


def _computed_correlations(series: Dict[str, List[float]]) -> List[Dict]:
    keys = list(series)
    corrs = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            corrs.append({
                "from": keys[i],
                "to": keys[j],
                "coefficient": round(pearson(series[keys[i]], series[keys[j]]), 3),
                "window": len(series[keys[i]]),
                "source": "computed",
            })
    return corrs


def _build_prompt(asset: str, data_summary: str, graph_context: str) -> str:
    return f"""Ты — количественный аналитик. Проанализируй данные актива {asset}.

ДАННЫЕ АКТИВА:
{data_summary}

КОНТЕКСТ ИЗ ГРАФА ЗНАНИЙ:
{graph_context}

ТРЕБОВАНИЯ:
1. Значимые корреляции (коэффициент, окно, обоснование).
2. 3–5 новых признаков (feature engineering) с формулой и интерпретацией.
3. Аномалии и выбросы.
4. Причинно-следственные гипотезы (lead-lag).

Формат ответа — строго JSON:
{{
  "correlations": [{{"from": "BTC", "to": "DXY", "coefficient": -0.72, "window_days": 90, "confidence": 0.91, "rationale": "..."}}],
  "new_features": [{{"name": "...", "formula": "...", "interpretation": "...", "graph_support": "...", "confidence": 0.84}}],
  "anomalies": ["..."],
  "causal_hypotheses": [{{"cause": "DXY rise", "effect": "BTC drop", "lag_hours": 12, "confidence": 0.78}}],
  "overall_confidence": 0.86
}}

Только JSON, без markdown.
"""


def run(neo4j: Neo4jClient, asset: str = "BTC/USDT", data: Dict[str, Any] = None) -> Dict[str, Any]:
    """Анализ данных актива: статистика, корреляции, новые признаки."""
    data = data or {}
    stats = basic_stats(data.get("ohlcv", []))
    series = _collect_series(data)
    computed = _computed_correlations(series)

    indicators = neo4j.run("MATCH (n:Indicator) RETURN n.name as name, n.description as desc LIMIT 20")
    graph_corrs: List[Dict] = []
    for other in series:
        if other != "close":
            graph_corrs.extend(neo4j.get_correlation(asset.split("/")[0], other))

    summary_lines = [
        f"Статистика ({stats.get('count', 0)} точек):",
        f"- Средняя цена: {stats.get('mean_close', 'N/A')}, std: {stats.get('std_close', 'N/A')}",
        f"- Диапазон: {stats.get('min_close', 'N/A')} - {stats.get('max_close', 'N/A')}",
        f"- Последняя: {stats.get('last_close', 'N/A')}, средний TR: {stats.get('avg_tr', 'N/A')}",
        "Вычисленные корреляции:",
    ]
    summary_lines += [f"  {c['from']} ↔ {c['to']}: {c['coefficient']}" for c in computed[:10]]
    data_summary = "\n".join(summary_lines)

    graph_context = (
        "\n".join(f"  - {g['name']}: {g.get('desc', '')}" for g in indicators[:15])
        + f"\n\nКорреляции из графа:\n{graph_context_text(graph_corrs, max_items=10)}"
    )

    prompt = _build_prompt(asset, data_summary, graph_context)
    result = ensemble_structured(prompt, "correlations", temperature=0.2, max_tokens=4000)
    parsed = result["data"]

    all_corrs = computed + parsed.get("correlations", [])
    unique_corrs = [
        c for c in unique_by(all_corrs, lambda c: tuple(sorted([c.get("from", ""), c.get("to", "")])))
        if (c.get("from"), c.get("to")) != ("", "")
    ]

    return {
        "status": "ok",
        "asset": asset,
        "basic_stats": stats,
        "correlations": unique_corrs,
        "new_features": parsed.get("new_features", []),
        "anomalies": parsed.get("anomalies", []),
        "causal_hypotheses": parsed.get("causal_hypotheses", []),
        "overall_confidence": parsed.get("overall_confidence", result["agreement_level"]),
        "ensemble_agreement": result["agreement_level"],
        "models_used": result["models_used"],
    }
