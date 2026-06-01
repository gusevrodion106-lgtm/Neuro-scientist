"""LLM-агент с ReAct-подобным циклом tool-calling (функциональный стиль)."""
from __future__ import annotations

import json
from typing import Any, Dict, List

from core.llm import chat, extract_json
from core.kb import fetch_kb_context
from core.neo4j_client import Neo4jClient
from core.skills_registry import get_skills_prompt, execute_skill, execute_kb_tool

SYSTEM_PROMPT_TEMPLATE = """Ты — агент алгоритмической торговли в системе neuro-trainee.
У тебя есть доступ к графу знаний (Neo4j) и инструментам-скиллам.

Задача: проанализировать запрос, выбрать подходящие инструменты, вызвать их и сформировать ответ.

{skills_description}

КОНТЕКСТ ИЗ БАЗЫ ЗНАНИЙ:
{kb_context}

ПРАВИЛА:
1. Обращайся к базе знаний (kb_lookup, kb_related, kb_cypher), чтобы найти нужное в графе.
2. Для действий (гипотеза, бэктест, анализ) — вызывай соответствующий скилл.
3. Можно делать несколько циклов: поиск → скилл → снова поиск.
4. Если данных недостаточно — укажи это в final_answer.
5. Формат ответа — строго JSON:
{{
  "thought": "Твои рассуждения (на русском)",
  "tool_calls": [{{"tool": "имя_скилла", "params": {{...}}}}],
  "final_answer": null
}}

Если инструменты уже вызваны и результаты получены — заполни final_answer и оставь tool_calls пустым.
Только JSON, без markdown-блоков.
"""

FOLLOWUP_PROMPT_TEMPLATE = """Ты продолжаешь работу над запросом.

Исходный запрос: {query}
Твои предыдущие рассуждения: {thought}

РЕЗУЛЬТАТЫ ВЫЗОВА ИНСТРУМЕНТОВ:
{tool_results}

Сформируй финальный ответ. Формат — строго JSON:
{{
  "thought": "Твои рассуждения",
  "tool_calls": [],
  "final_answer": "Подробный ответ пользователю (на русском, с выводами и рекомендациями)"
}}

Только JSON, без markdown-блоков.
"""


def _execute_tools(tool_calls: List[Dict[str, Any]], neo4j: Neo4jClient) -> List[Dict[str, Any]]:
    """Выполняет список tool_calls, возвращает результаты с пометкой об ошибках."""
    results = []
    for tc in tool_calls:
        tool_name = tc.get("tool", "")
        params = tc.get("params", {})
        try:
            if tool_name.startswith("kb_") or tool_name == "article_search":
                result = execute_kb_tool(tool_name, params, neo4j)
            else:
                result = execute_skill(tool_name, params, neo4j=neo4j)
            results.append({"tool": tool_name, "params": params, "result": result, "error": None})
        except Exception as exc:  # noqa: BLE001
            results.append({"tool": tool_name, "params": params, "result": None, "error": str(exc)})
    return results


def run_agent(model_id: str, query: str, neo4j: Neo4jClient, max_steps: int = 3) -> Dict[str, Any]:
    """ReAct-цикл одного агента (одна модель).

    Returns: dict с полями model_id, final_answer, trace, tool_calls_history, status.
    """
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
        skills_description=get_skills_prompt(),
        kb_context=fetch_kb_context(neo4j, query),
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Запрос пользователя: {query}"},
    ]

    trace: List[Dict[str, Any]] = []
    history: List[Dict[str, Any]] = []

    def result(answer: str, status: str) -> Dict[str, Any]:
        return {
            "model_id": model_id,
            "final_answer": answer,
            "trace": trace,
            "tool_calls_history": history,
            "status": status,
        }

    for step in range(max_steps):
        raw = chat(model_id, messages, temperature=0.2, max_tokens=1000)
        parsed = extract_json(raw)

        if not parsed:
            trace.append({"step": step, "raw": raw, "action": "fallback"})
            return result(raw, "fallback")

        trace.append({"step": step, "parsed": parsed})
        final_answer = parsed.get("final_answer")
        tool_calls = parsed.get("tool_calls") or []

        if final_answer is not None and not tool_calls:
            return result(final_answer, "ok")

        if not tool_calls:
            return result(parsed.get("thought", raw), "partial")

        tool_results = _execute_tools(tool_calls, neo4j)
        history.extend(tool_results)
        followup = FOLLOWUP_PROMPT_TEMPLATE.format(
            query=query,
            thought=parsed.get("thought", ""),
            tool_results=json.dumps(tool_results, ensure_ascii=False, indent=2, default=str),
        )
        messages.append({"role": "assistant", "content": json.dumps(parsed, ensure_ascii=False)})
        messages.append({"role": "user", "content": followup})

    last = (trace[-1].get("parsed") or {}) if trace else {}
    return result(last.get("final_answer") or last.get("thought", ""), "max_steps")
