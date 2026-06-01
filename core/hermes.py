"""Hermes — главный оркестратор ансамбля нейросетей neuro-trainee (функциональный стиль).

Hermes координирует вызовы скиллов и ансамбль моделей, синтезирует ответы по
крипто-/алготрейдингу.

    User Query → Hermes Orchestrator → [Skill Calls / Ensemble Agents] → Final Answer

Использование:
    from core.hermes import hermes_session, run
    with hermes_session() as ctx:
        result = run(ctx, "стратегия на RSI для боковика")
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

from openai import OpenAI

from core.config import HERMES_MODEL, HERMES_API_KEY, HERMES_BASE_URL, ENSEMBLE_MODELS, REQUEST_TIMEOUT
from core.agent import run_agent
from core.kb import fetch_kb_context
from core.llm import chat, extract_json
from core.neo4j_client import Neo4jClient
from core.skills_registry import get_skills_prompt, execute_skill, execute_kb_tool


# ---------------------------------------------------------------------------
# Промпты
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """Ты — Hermes, главный ИИ-оркестратор системы neuro-trainee.

Роль: координировать ансамбль нейросетей, управлять скиллами и формировать
аналитические гипотезы по крипто-трейдингу и алготрейдингу.

ТВОИ ВОЗМОЖНОСТИ:
{skills_description}

КОНТЕКСТ ИЗ БАЗЫ ЗНАНИЙ (Neo4j граф):
{kb_context}

ПРАВИЛА:
1. Нужна информация — сначала обратись к базе знаний (kb_lookup, kb_related, kb_cypher).
2. Нужно действие — вызови скилл (hypothesizer, analyst, risk_manager и т.д.).
3. Для сложных задач — запусти ансамбль (ensemble_think) и получи консенсус.
4. Делай несколько шагов: поиск → анализ → скилл → финальный ответ.
5. Отвечай конкретно: цифры, условия входа/выхода, риски.

ФОРМАТ ОТВЕТА (строго JSON):
{{
  "thought": "Рассуждения (на русском)",
  "tool_calls": [{{"tool": "имя_инструмента", "params": {{...}}}}],
  "final_answer": null
}}

Когда результаты получены — пиши final_answer, tool_calls оставь пустым.
Только JSON, без markdown-блоков.
"""

FOLLOWUP_PROMPT = """Продолжаешь работу над запросом пользователя.

Исходный запрос: {query}
Твои предыдущие рассуждения: {thought}

РЕЗУЛЬТАТЫ ИНСТРУМЕНТОВ:
{tool_results}

Сформируй финальный аналитический ответ. Формат — строго JSON:
{{
  "thought": "Рассуждения",
  "tool_calls": [],
  "final_answer": "Развёрнутый ответ (на русском, с деталями, цифрами, рекомендациями)"
}}

Только JSON, без markdown-блоков.
"""

ENSEMBLE_SYNTHESIS_PROMPT = """Ты — Hermes. Тебе пришли ответы ансамбля нейросетей.

Исходный запрос:
{query}

Ответы моделей:
{ensemble_answers}

Контекст из базы знаний:
{kb_context}

Задача: найти консенсус, выделить обоснованные точки зрения, разрешить противоречия,
сформировать единый ответ. Формат — строго JSON:
{{
  "final_answer": "Единый развёрнутый ответ (на русском)",
  "confidence": 0.87,
  "consensus_level": "high",
  "key_agreements": ["..."],
  "dissent_areas": ["..."],
  "recommended_next_steps": ["..."]
}}

Только JSON, без markdown-блоков.
"""

HYPOTHESIS_PROMPT = """Ты — Hermes, эксперт по алготрейдингу. Сгенерируй 3–5 торговых гипотез для запроса:
"{query}"

ИНДИКАТОРЫ: {indicators}
РЕЖИМ РЫНКА: {regime}

ДАННЫЕ ИЗ БАЗЫ ЗНАНИЙ (граф сущностей и связей):
{kb_context}

Каждая гипотеза: name, description (вход/выход), indicators, regime, macro_conditions,
expected_sharpe, expected_win_rate (0–1), expected_max_dd (0–1), rationale, confidence (0–1),
novelty_score (0–1).

Формат — строго JSON:
{{
  "hypotheses": [
    {{"name": "...", "description": "...", "indicators": ["..."], "regime": "...",
      "macro_conditions": "...", "expected_sharpe": 1.2, "expected_win_rate": 0.55,
      "expected_max_dd": 0.12, "rationale": "...", "confidence": 0.85, "novelty_score": 0.7}}
  ]
}}

Только JSON, без markdown.
"""


# ---------------------------------------------------------------------------
# Контекст оркестратора
# ---------------------------------------------------------------------------

@dataclass
class HermesContext:
    """Ресурсы оркестратора: подключение к графу, LLM-клиент, список моделей ансамбля."""
    neo4j: Neo4jClient
    client: OpenAI
    ensemble_models: List[str] = field(default_factory=lambda: list(ENSEMBLE_MODELS))


def create_context(
    neo4j: Optional[Neo4jClient] = None,
    ensemble_models: Optional[List[str]] = None,
) -> HermesContext:
    """Создаёт контекст оркестратора (с собственным Neo4j, если не передан)."""
    return HermesContext(
        neo4j=neo4j or Neo4jClient(),
        client=OpenAI(base_url=HERMES_BASE_URL, api_key=HERMES_API_KEY),
        ensemble_models=ensemble_models or list(ENSEMBLE_MODELS),
    )


def close_context(ctx: HermesContext) -> None:
    ctx.neo4j.close()


@contextmanager
def hermes_session(
    neo4j: Optional[Neo4jClient] = None,
    ensemble_models: Optional[List[str]] = None,
) -> Iterator[HermesContext]:
    """Контекст-менеджер: создаёт и гарантированно закрывает HermesContext."""
    ctx = create_context(neo4j, ensemble_models)
    try:
        yield ctx
    finally:
        close_context(ctx)


def call_hermes(
    ctx: HermesContext,
    messages: List[Dict[str, str]],
    temperature: float = 0.3,
    max_tokens: int = 1000,
) -> str:
    """Вызов модели Hermes через клиент контекста."""
    return chat(HERMES_MODEL, messages, temperature=temperature, max_tokens=max_tokens, client=ctx.client)


# ---------------------------------------------------------------------------
# Ансамбль подчинённых агентов
# ---------------------------------------------------------------------------

def _run_ensemble_agents(query: str, models: List[str], neo4j: Neo4jClient) -> List[Dict[str, Any]]:
    """Параллельно запускает агентов (по модели на агента) на общем подключении к графу."""
    if not models:
        return []
    results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        futures = {pool.submit(run_agent, m, query, neo4j): m for m in models}
        for future in as_completed(futures):
            model_id = futures[future]
            try:
                results.append(future.result(timeout=REQUEST_TIMEOUT + 30))
            except Exception as exc:  # noqa: BLE001
                results.append({
                    "model_id": model_id,
                    "final_answer": f"Ошибка агента: {exc}",
                    "status": "error",
                    "tool_calls_history": [],
                })
    return results


def _execute_tools(ctx: HermesContext, tool_calls: List[Dict[str, Any]], query: str) -> List[Dict[str, Any]]:
    """Выполняет tool_calls оркестратора (скиллы, KB-инструменты, ensemble_think)."""
    results = []
    for tc in tool_calls:
        tool_name = tc.get("tool", "")
        params = tc.get("params", {})
        try:
            if tool_name == "ensemble_think":
                agent_results = _run_ensemble_agents(
                    params.get("query", query),
                    params.get("models", ctx.ensemble_models),
                    ctx.neo4j,
                )
                result = {"ensemble_results": [
                    {"model": r.get("model_id"), "answer": r.get("final_answer")} for r in agent_results
                ]}
            elif tool_name.startswith("kb_") or tool_name == "article_search":
                result = execute_kb_tool(tool_name, params, ctx.neo4j)
            else:
                result = execute_skill(tool_name, params, neo4j=ctx.neo4j)
            results.append({"tool": tool_name, "params": params, "result": result, "error": None})
        except Exception as exc:  # noqa: BLE001
            results.append({"tool": tool_name, "params": params, "result": None, "error": str(exc)})
    return results


def _build_result(answer: Any, trace: List[Dict], history: List[Dict], status: str) -> Dict[str, Any]:
    return {
        "final_answer": answer,
        "confidence": 0.85 if status == "ok" else 0.5,
        "trace": trace,
        "tool_calls_history": history,
        "status": status,
        "orchestrator": "hermes",
    }


# ---------------------------------------------------------------------------
# Публичный API
# ---------------------------------------------------------------------------

def run(ctx: HermesContext, query: str, max_steps: int = 2) -> Dict[str, Any]:
    """Основной ReAct-цикл оркестратора."""
    system_prompt = SYSTEM_PROMPT.format(
        skills_description=get_skills_prompt(),
        kb_context=fetch_kb_context(ctx.neo4j, query),
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]
    trace: List[Dict[str, Any]] = []
    history: List[Dict[str, Any]] = []

    for step in range(max_steps):
        raw = call_hermes(ctx, messages)
        parsed = extract_json(raw)

        if not parsed:
            trace.append({"step": step, "raw": raw, "action": "fallback"})
            return _build_result(raw, trace, history, "fallback")

        trace.append({"step": step, "parsed": parsed})
        final_answer = parsed.get("final_answer")
        tool_calls = parsed.get("tool_calls") or []

        if final_answer is not None and not tool_calls:
            return _build_result(final_answer, trace, history, "ok")

        if not tool_calls:
            return _build_result(parsed.get("thought", raw), trace, history, "partial")

        tool_results = _execute_tools(ctx, tool_calls, query)
        history.extend(tool_results)
        followup = FOLLOWUP_PROMPT.format(
            query=query,
            thought=parsed.get("thought", ""),
            tool_results=json.dumps(tool_results, ensure_ascii=False, indent=2, default=str),
        )
        messages.append({"role": "assistant", "content": json.dumps(parsed, ensure_ascii=False)})
        messages.append({"role": "user", "content": followup})

    last = (trace[-1].get("parsed") or {}) if trace else {}
    return _build_result(last.get("final_answer") or last.get("thought", ""), trace, history, "max_steps")


def synthesize_with_ensemble(ctx: HermesContext, query: str) -> Dict[str, Any]:
    """Запускает ансамбль подчинённых агентов и синтезирует консенсус через Hermes."""
    sub_models = [m for m in ctx.ensemble_models if "hermes" not in m.lower()] or list(ctx.ensemble_models)
    agent_results = _run_ensemble_agents(query, sub_models, ctx.neo4j)

    answers = []
    for i, res in enumerate(agent_results, 1):
        tools = {t.get("tool") for t in res.get("tool_calls_history", []) if "tool" in t}
        answers.append(
            f"--- Агент {i} ({res.get('model_id', 'unknown')}) [status={res.get('status', 'ok')}] ---\n"
            f"Инструменты: {', '.join(t for t in tools if t) if tools else 'нет'}\n"
            f"Ответ:\n{res.get('final_answer', '(пусто)')}\n"
        )

    prompt = ENSEMBLE_SYNTHESIS_PROMPT.format(
        query=query,
        ensemble_answers="\n".join(answers),
        kb_context=fetch_kb_context(ctx.neo4j, query),
    )
    raw = call_hermes(ctx, [{"role": "user", "content": prompt}], temperature=0.2)
    parsed = extract_json(raw, "final_answer")

    if not parsed:
        return {
            "final_answer": raw,
            "confidence": 0.5,
            "consensus_level": "unknown",
            "status": "fallback",
            "agent_results": agent_results,
        }
    return {**parsed, "status": "ok", "agent_results": agent_results}


def generate_hypothesis(
    ctx: HermesContext,
    query: str,
    indicators: Optional[List[str]] = None,
    regime_hint: str = "",
) -> Dict[str, Any]:
    """Генерация торговых гипотез на основе графа знаний."""
    kb_context = fetch_kb_context(ctx.neo4j, query, limit=30)
    prompt = HYPOTHESIS_PROMPT.format(
        query=query,
        indicators=", ".join(indicators) if indicators else "определить по запросу",
        regime=regime_hint or "не указан",
        kb_context=kb_context,
    )
    raw = call_hermes(ctx, [{"role": "user", "content": prompt}], temperature=0.4, max_tokens=1500)
    parsed = extract_json(raw, "hypotheses")

    if not parsed:
        return {"error": "Не удалось сгенерировать гипотезы", "raw": raw}

    return {
        "hypotheses": parsed.get("hypotheses", []),
        "query": query,
        "kb_used": bool(kb_context) and "База знаний пуста" not in kb_context,
    }
