"""Извлечение контекста из графа знаний Neo4j для промптов.

Общий код для оркестратора Hermes и агентов (ранее дублировался).
"""
from __future__ import annotations

import json
from typing import List, Optional

from core.config import HERMES_MODEL, KB_GRAPH_DEPTH
from core.neo4j_client import Neo4jClient

_TAG_SELECT_COUNT = 5
_ALL_TAGS_LIMIT = 300


def _fetch_all_tags(neo4j: Neo4jClient) -> List[dict]:
    """Все ноды графа (тип + имя), до _ALL_TAGS_LIMIT штук."""
    try:
        return neo4j.run(
            "MATCH (n) WHERE n.name IS NOT NULL "
            "RETURN labels(n)[0] as type, n.name as name "
            "LIMIT $limit",
            {"limit": _ALL_TAGS_LIMIT},
        )
    except Exception:
        return []


def _select_tags_with_llm(query: str, tags: List[dict]) -> List[str]:
    """LLM выбирает _TAG_SELECT_COUNT наиболее релевантных тегов из графа."""
    from core.llm import chat, extract_json

    if not tags:
        return []

    # Передаём только имена — короче промпт, меньше думает модель
    names_list = ", ".join(f'"{r["name"]}"' for r in tags if r.get("name"))
    messages = [
        {
            "role": "system",
            "content": (
                "Output ONLY a valid JSON object, no thinking, no explanation. "
                "Format: {\"selected\": [\"name1\", \"name2\", ...]}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Query: {query}\n\n"
                f"Pick exactly {_TAG_SELECT_COUNT} most relevant names from this list:\n"
                f"[{names_list}]\n\n"
                f'JSON only: {{"selected": [...]}}'
            ),
        },
    ]
    raw = chat(HERMES_MODEL, messages, temperature=0.0, max_tokens=1500)
    parsed = extract_json(raw, required_key="selected")
    # Fallback: попробовать без required_key если основной парсинг не дал результата
    if parsed is None:
        parsed = extract_json(raw)
    if parsed and isinstance(parsed.get("selected"), list):
        valid_names = {r["name"] for r in tags if r.get("name")}
        return [n for n in parsed["selected"] if n in valid_names][:_TAG_SELECT_COUNT]
    return []


def _traverse_from_tags(
    neo4j: Neo4jClient,
    tag_names: List[str],
    depth: int,
    per_tag_limit: int = 30,
) -> List[dict]:
    """Обход графа на depth уровней от каждого тега, дедупликация по (type, name)."""
    seen: set[tuple] = set()
    rows: List[dict] = []

    for name in tag_names:
        try:
            # Сначала добавляем сам тег
            start = neo4j.run(
                "MATCH (n {name: $name}) "
                "RETURN labels(n)[0] as type, n.name as name, n.context as description LIMIT 1",
                {"name": name},
            )
            for r in start:
                key = (r.get("type"), r.get("name"))
                if key not in seen:
                    seen.add(key)
                    rows.append(r)

            # Обход связей на depth уровней
            found = neo4j.run(
                "MATCH (start {name: $name})-[*1..$depth]-(related) "
                "WHERE related.name IS NOT NULL "
                "RETURN DISTINCT labels(related)[0] as type, related.name as name, "
                "related.context as description "
                "LIMIT $limit",
                {"name": name, "depth": depth, "limit": per_tag_limit},
            )
            for r in found:
                key = (r.get("type"), r.get("name"))
                if key not in seen:
                    seen.add(key)
                    rows.append(r)
        except Exception:
            continue

    return rows


def fetch_kb_context(
    neo4j: Neo4jClient,
    query: str,
    limit: int = 25,
    depth: Optional[int] = None,
) -> str:
    """Релевантный контекст из графа: LLM выбирает теги → обход связей на depth уровней."""
    if depth is None:
        depth = KB_GRAPH_DEPTH

    all_tags = _fetch_all_tags(neo4j)
    selected = _select_tags_with_llm(query, all_tags)

    rows: List[dict] = []

    if selected:
        rows = _traverse_from_tags(neo4j, selected, depth=depth)
    else:
        # Fallback: свежие статьи, если LLM не выбрал ничего
        try:
            rows = neo4j.run(
                "MATCH (a:Article) "
                "RETURN a.title as name, a.summary as description, 'Article' as type "
                "ORDER BY a.created DESC LIMIT 10"
            )
        except Exception:
            pass

    if not rows:
        return "База знаний пуста или нет релевантных данных."

    lines = []
    for r in rows[:limit]:
        desc = str(r.get("description") or "")[:150]
        line = f"- [{r.get('type', 'Entity')}] {r.get('name', '')}"
        if desc:
            line += f": {desc}"
        lines.append(line)

    header = f"(теги: {', '.join(selected) if selected else '—'}, глубина: {depth})"
    return header + "\n" + "\n".join(lines)
