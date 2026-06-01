"""Контроллер — суммаризатор ответов нескольких LLM-агентов (функциональный стиль)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from core.config import ENSEMBLE_MODELS
from core.llm import complete, extract_json

CONTROLLER_PROMPT = """Ты — контроллер (супервизор) в системе алгоритмической торговли neuro-trainee.

Тебе пришли ответы независимых LLM-агентов, проанализировавших запрос и, возможно,
вызвавших инструменты и базу знаний.

Задача:
1. Проанализировать ответы.
2. Найти консенсус и ключевые договорённости.
3. Разрешить противоречия (выбрать наиболее обоснованную позицию).
4. Сформировать единый структурированный финальный ответ.
5. Указать уверенность (0.0–1.0) и отметить расхождения.

Исходный запрос пользователя:
{query}

Ответы агентов:
{answers}

Формат ответа — строго JSON:
{{
  "final_answer": "Единый развёрнутый ответ (на русском, с конкретикой)",
  "confidence": 0.87,
  "consensus_level": "high",
  "key_agreements": ["..."],
  "dissent_areas": ["..."],
  "recommended_tools": ["hypothesizer", "analyst"],
  "next_steps": ["..."]
}}

Только JSON, без markdown-блоков.
"""


def _format_answers(agent_results: List[Dict[str, Any]]) -> str:
    blocks = []
    for i, res in enumerate(agent_results, 1):
        tools = {t["tool"] for t in res.get("tool_calls_history", []) if "tool" in t}
        blocks.append(
            f"--- Агент {i} ({res.get('model_id', 'unknown')}) [status={res.get('status', 'ok')}] ---\n"
            f"Использованные инструменты: {', '.join(tools) if tools else 'нет'}\n"
            f"Ответ:\n{res.get('final_answer', '(пусто)')}\n"
        )
    return "\n".join(blocks)


def run_controller(query: str, agent_results: List[Dict[str, Any]], model_id: Optional[str] = None) -> Dict[str, Any]:
    """Суммаризирует ответы агентов через LLM-контроллер."""
    model_id = model_id or (ENSEMBLE_MODELS[0] if ENSEMBLE_MODELS else "")
    prompt = CONTROLLER_PROMPT.format(query=query, answers=_format_answers(agent_results))

    raw = complete(model_id, prompt, temperature=0.2, max_tokens=1000)
    parsed = extract_json(raw, "final_answer")

    if parsed:
        return {
            "status": "ok",
            "query": query,
            "controller_model": model_id,
            **parsed,
            "raw_answers": agent_results,
        }

    combined = "\n\n---\n\n".join(
        f"Агент {i + 1} ({r.get('model_id', '?')}):\n{r.get('final_answer', '')}"
        for i, r in enumerate(agent_results)
    )
    return {
        "status": "fallback",
        "query": query,
        "controller_model": model_id,
        "final_answer": f"Контроллер не смог сформировать консенсус. Ответы агентов:\n\n{combined}",
        "confidence": 0.0,
        "consensus_level": "low",
        "key_agreements": [],
        "dissent_areas": [],
        "recommended_tools": [],
        "next_steps": [],
        "raw_answers": agent_results,
    }
