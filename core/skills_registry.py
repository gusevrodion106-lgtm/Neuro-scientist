"""Реестр скиллов и инструментов базы знаний для LLM-агентов.

Содержит описания инструментов (для системного промпта) и функции их вызова.
Сами скиллы — чистые функции из пакета `skills` (см. `skills.SKILLS`).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

from core.neo4j_client import Neo4jClient

SKILL_SPECS: List[Dict[str, Any]] = [
    {
        "name": "hypothesizer",
        "description": "Генерация новых торговых гипотез на основе графа знаний. Создаёт 3–5 идей с оценками Sharpe, win rate, max DD.",
        "params": {
            "query": {"type": "str", "required": True, "description": "Текстовый запрос пользователя"},
            "indicators": {"type": "list[str]", "required": False, "description": "Список индикаторов (иначе извлекается из query)"},
            "regime_hint": {"type": "str", "required": False, "description": "Подсказка по рыночному режиму"},
        },
    },
    {
        "name": "regime_classifier",
        "description": "Классификация текущего рыночного режима на основе OHLCV + индикаторов.",
        "params": {
            "market_data": {"type": "dict", "required": True, "description": "JSON с ohlcv и indicators"},
            "current_strategy": {"type": "str", "required": False, "description": "Название текущей стратегии"},
            "asset": {"type": "str", "required": False, "default": "BTC/USDT", "description": "Торговая пара"},
        },
    },
    {
        "name": "analyst",
        "description": "Аналитик — поиск корреляций, feature engineering, статистический анализ.",
        "params": {
            "asset": {"type": "str", "required": True, "description": "Торговая пара"},
            "data": {"type": "dict", "required": True, "description": "JSON с OHLCV и фичами"},
        },
    },
    {
        "name": "ensemble_designer",
        "description": "Ансамблер — построение оптимального ансамбля стратегий под режим рынка.",
        "params": {
            "strategies": {"type": "list[dict]", "required": True, "description": "Список стратегий с метриками"},
            "regime_hint": {"type": "str", "required": False, "description": "Текущий рыночный режим"},
        },
    },
    {
        "name": "coder",
        "description": "Кодер — генерация кода торгового бота по гипотезе и результатам бэктеста.",
        "params": {
            "hypothesis": {"type": "dict", "required": True, "description": "JSON с гипотезой"},
            "backtest": {"type": "dict", "required": False, "description": "JSON с результатами бэктеста"},
            "exchange": {"type": "str", "required": False, "default": "Binance", "description": "Биржа"},
        },
    },
    {
        "name": "risk_manager",
        "description": "Рисколог — оценка рисков портфеля, VaR, Kelly, рекомендации по позициям.",
        "params": {
            "portfolio": {"type": "dict", "required": True, "description": "JSON с портфелем"},
            "market_data": {"type": "dict", "required": False, "description": "Текущие рыночные данные"},
        },
    },
]

KB_SPECS: List[Dict[str, Any]] = [
    {
        "name": "kb_lookup",
        "description": "Поиск сущностей в графе Neo4j по ключевым словам.",
        "params": {
            "keywords": {"type": "str", "required": True, "description": "Ключевые слова через пробел/запятую"},
            "limit": {"type": "int", "required": False, "default": 15, "description": "Максимум результатов"},
        },
    },
    {
        "name": "kb_related",
        "description": "Соседи (связанные сущности) для конкретной ноды графа.",
        "params": {
            "entity_name": {"type": "str", "required": True, "description": "Имя сущности"},
            "entity_type": {"type": "str", "required": False, "description": "Тип сущности (Strategy, Indicator, ...)"},
            "limit": {"type": "int", "required": False, "default": 15, "description": "Максимум результатов"},
        },
    },
    {
        "name": "kb_cypher",
        "description": "Read-only Cypher-запрос к Neo4j. Разрешено только чтение (MATCH/RETURN/WHERE/ORDER BY).",
        "params": {
            "query": {"type": "str", "required": True, "description": "Cypher только на чтение"},
        },
    },
    {
        "name": "article_search",
        "description": "Поиск свежих статей/новостей в графе (загружены парсером).",
        "params": {
            "keywords": {"type": "str", "required": True, "description": "Ключевые слова"},
            "limit": {"type": "int", "required": False, "default": 10, "description": "Максимум статей"},
        },
    },
]

HERMES_TOOL_SPECS: List[Dict[str, Any]] = [
    {
        "name": "ensemble_think",
        "description": "Запустить ансамбль подчинённых LLM-агентов и синтезировать консенсус.",
        "params": {
            "query": {"type": "str", "required": True, "description": "Запрос для ансамбля"},
            "models": {"type": "list[str]", "required": False, "description": "Список моделей (по умолчанию — все кроме Hermes)"},
        },
    },
]

_FORBIDDEN_CYPHER = ("create", "delete", "set ", "merge", "remove", "drop", "call")


# ---------------------------------------------------------------------------
# Описание инструментов для промпта
# ---------------------------------------------------------------------------

def _render_specs(specs: List[Dict[str, Any]], header: str) -> List[str]:
    lines = [f"{header}\n"]
    for spec in specs:
        lines.append(f"• {spec['name']} — {spec['description']}")
        lines.append("  Параметры:")
        for pname, pmeta in spec.get("params", {}).items():
            req = "обязательный" if pmeta.get("required") else "опциональный"
            default = f", по умолчанию: {pmeta['default']}" if "default" in pmeta else ""
            lines.append(f"    - {pname} ({pmeta['type']}, {req}{default}): {pmeta['description']}")
        lines.append("")
    return lines


def get_skills_prompt() -> str:
    """Текстовое описание всех инструментов для системного промпта."""
    lines = _render_specs(SKILL_SPECS, "ДОСТУПНЫЕ ИНСТРУМЕНТЫ (скиллы):")
    lines += _render_specs(KB_SPECS, "ИНСТРУМЕНТЫ БАЗЫ ЗНАНИЙ (Neo4j):")
    lines += _render_specs(HERMES_TOOL_SPECS, "СПЕЦИАЛЬНЫЕ ИНСТРУМЕНТЫ HERMES:")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Вызов скиллов
# ---------------------------------------------------------------------------

def execute_skill(name: str, params: Dict[str, Any], neo4j: Neo4jClient | None = None) -> Dict[str, Any]:
    """Вызывает скилл по имени.

    Если `neo4j` не передан — открывает собственное подключение и закрывает его.
    """
    from skills import SKILLS

    fn = SKILLS.get(name)
    if fn is None:
        raise ValueError(f"Неизвестный скилл: {name}")

    own_client = neo4j is None
    client = neo4j or Neo4jClient()
    try:
        return fn(client, **params)
    finally:
        if own_client:
            client.close()


# ---------------------------------------------------------------------------
# Инструменты базы знаний
# ---------------------------------------------------------------------------

def _is_readonly_cypher(query: str) -> bool:
    lower = query.lower()
    return not any(f in lower for f in _FORBIDDEN_CYPHER)


def _terms(keywords: str, min_len: int) -> List[str]:
    return [t for t in re.split(r"[,;\s]+", str(keywords)) if len(t) > min_len][:5]


def execute_kb_tool(name: str, params: Dict[str, Any], neo4j: Neo4jClient) -> Dict[str, Any]:
    """Выполняет виртуальный инструмент базы знаний."""
    def fail(msg: str) -> Dict[str, Any]:
        return {"tool": name, "params": params, "results": [], "count": 0, "error": msg}

    try:
        if name == "kb_lookup":
            limit = int(params.get("limit", 15))
            rows: List[Dict] = []
            seen = set()
            for term in _terms(params.get("keywords", ""), 1):
                for r in neo4j.run(
                    "MATCH (n) WHERE toLower(n.name) CONTAINS toLower($term) "
                    "RETURN labels(n)[0] as type, n.name as name, n.description as description LIMIT $limit",
                    {"term": term, "limit": limit},
                ):
                    key = (r.get("type"), r.get("name"))
                    if key not in seen:
                        seen.add(key)
                        rows.append(r)
            return {"tool": name, "params": params, "results": rows[:limit], "count": len(rows[:limit])}

        if name == "kb_related":
            entity_name = str(params.get("entity_name", "")).strip()
            entity_type = re.sub(r"[^A-Za-z0-9_]", "", str(params.get("entity_type", "")))
            limit = int(params.get("limit", 15))
            if not entity_name:
                return fail("entity_name обязателен")
            label = f":{entity_type}" if entity_type else ""
            query = (
                f"MATCH (n{label} {{name: $name}})-[r]-(m) "
                "RETURN type(r) as relation, labels(m)[0] as related_type, "
                "m.name as related_name, m.description as related_description LIMIT $limit"
            )
            results = neo4j.run(query, {"name": entity_name, "limit": limit})
            return {"tool": name, "params": params, "results": results, "count": len(results)}

        if name == "kb_cypher":
            query = str(params.get("query", "")).strip()
            if not query:
                return fail("query обязателен")
            if not _is_readonly_cypher(query):
                return fail("Запрос содержит запрещённые операции. Разрешено только чтение.")
            results = neo4j.run(query)
            return {"tool": name, "params": params, "results": results, "count": len(results)}

        if name == "article_search":
            limit = int(params.get("limit", 10))
            rows = []
            seen = set()
            for term in _terms(params.get("keywords", ""), 2):
                for r in neo4j.run(
                    "MATCH (a:Article) WHERE toLower(a.title) CONTAINS toLower($term) "
                    "OR toLower(a.summary) CONTAINS toLower($term) "
                    "RETURN a.title as title, a.url as url, a.summary as summary, "
                    "a.source as source, a.published as published "
                    "ORDER BY a.created DESC LIMIT $limit",
                    {"term": term, "limit": limit},
                ):
                    key = r.get("url") or r.get("title")
                    if key not in seen:
                        seen.add(key)
                        rows.append(r)
            return {"tool": name, "params": params, "results": rows[:limit], "count": len(rows[:limit])}

        return fail(f"Неизвестный KB-инструмент: {name}")
    except Exception as exc:  # noqa: BLE001
        return fail(str(exc))
