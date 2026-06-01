"""Функциональный LLM-слой: выбор клиента, вызовы моделей, парсинг JSON, ансамбль.

Единая точка для всех обращений к моделям. Заменяет дублированные `_ensure_client`
в agent.py / controller.py и устраняет тройные вызовы ансамбля в скиллах:
один вызов ансамбля → один разбор → консенсус.
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Tuple

from openai import OpenAI

from core.config import (
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    MINIMAX_API_KEY,
    MINIMAX_BASE_URL,
    HERMES_API_KEY,
    HERMES_BASE_URL,
    ENSEMBLE_MODELS,
    REQUEST_TIMEOUT,
)

# Сырой ответ модели: (model_id, текст | None при ошибке).
ModelReply = Tuple[str, Optional[str]]


# ---------------------------------------------------------------------------
# Выбор клиента по имени модели
# ---------------------------------------------------------------------------

def client_for(model_id: str = "") -> OpenAI:
    """Возвращает OpenAI-совместимый клиент под конкретную модель.

    Маршрутизация по подстроке в имени: hermes / minimax → свои эндпоинты,
    иначе OpenRouter.
    """
    name = (model_id or "").lower()
    if "hermes" in name:
        return OpenAI(base_url=HERMES_BASE_URL, api_key=HERMES_API_KEY)
    if "minimax" in name:
        return OpenAI(base_url=MINIMAX_BASE_URL, api_key=MINIMAX_API_KEY)
    return OpenAI(base_url=OPENROUTER_BASE_URL, api_key=OPENROUTER_API_KEY)


# ---------------------------------------------------------------------------
# Вызовы моделей
# ---------------------------------------------------------------------------

def chat(
    model_id: str,
    messages: List[Dict[str, str]],
    *,
    temperature: float = 0.2,
    max_tokens: int = 1000,
    client: Optional[OpenAI] = None,
) -> str:
    """Вызов модели списком сообщений. Возвращает текст или '' при ошибке."""
    client = client or client_for(model_id)
    try:
        response = client.chat.completions.create(
            model=model_id,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=REQUEST_TIMEOUT,
        )
        return response.choices[0].message.content or ""
    except Exception as exc:  # noqa: BLE001 — изолируем сбой одной модели
        print(f"    ⚠️ {model_id}: ошибка — {exc}")
        return ""


def complete(
    model_id: str,
    prompt: str,
    *,
    temperature: float = 0.2,
    max_tokens: int = 1000,
    client: Optional[OpenAI] = None,
) -> str:
    """Вызов модели одним user-промптом."""
    return chat(
        model_id,
        [{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
        client=client,
    )


# ---------------------------------------------------------------------------
# Ансамбль
# ---------------------------------------------------------------------------

def ensemble_complete(
    prompt: str,
    models: Optional[List[str]] = None,
    *,
    temperature: float = 0.1,
    max_tokens: int = 3000,
) -> List[ModelReply]:
    """Параллельно опрашивает модели одним промптом."""
    models = models or ENSEMBLE_MODELS
    if not models:
        return []

    def _one(model_id: str) -> ModelReply:
        return (model_id, complete(model_id, prompt, temperature=temperature, max_tokens=max_tokens) or None)

    replies: List[ModelReply] = []
    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        futures = {pool.submit(_one, m): m for m in models}
        for future in as_completed(futures):
            model_id = futures[future]
            try:
                replies.append(future.result(timeout=REQUEST_TIMEOUT + 5))
            except Exception as exc:  # noqa: BLE001
                print(f"    ⚠️ {model_id}: таймаут/ошибка — {exc}")
                replies.append((model_id, None))
    return replies


def consensus_text(replies: List[ModelReply]) -> Dict[str, Any]:
    """Текстовый консенсус ансамбля.

    Выбирает самый содержательный (длинный) непустой ответ как «лучший»
    и оценивает согласие как долю ответивших моделей.
    """
    valid = [(mid, text) for mid, text in replies if text and text.strip()]
    if not valid:
        return {"best_answer": None, "best_model": None, "all_answers": [], "agreement_level": 0.0}

    best_model, best_answer = max(valid, key=lambda r: len(r[1].strip()))
    return {
        "best_answer": best_answer,
        "best_model": best_model,
        "all_answers": [{"model": mid, "text": text} for mid, text in valid],
        "agreement_level": round(len(valid) / len(replies), 3) if replies else 0.0,
    }


# ---------------------------------------------------------------------------
# Разбор JSON из ответов LLM
# ---------------------------------------------------------------------------

def extract_json(text: Optional[str], required_key: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Извлекает первый валидный JSON-объект из ответа LLM.

    Убирает reasoning-блоки (<think>…</think>) и markdown-ограждения,
    чинит висячие запятые. Если задан `required_key`, ищет объект, в котором
    этот ключ присутствует.
    """
    if not text:
        return None

    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"```json\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```", "", cleaned)

    if required_key:
        match = re.search(r"\{.*\"" + re.escape(required_key) + r"\".*\}", cleaned, re.DOTALL)
        candidates = [match.group(0)] if match else []
    else:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        candidates = [match.group(0)] if match else []

    for raw in candidates:
        fixed = re.sub(r",\s*([}\]])", r"\1", raw)
        try:
            return json.loads(fixed)
        except json.JSONDecodeError:
            continue
    return None


# ---------------------------------------------------------------------------
# Высокоуровневый помощник для скиллов
# ---------------------------------------------------------------------------

def ensemble_structured(
    prompt: str,
    required_key: str,
    *,
    models: Optional[List[str]] = None,
    temperature: float = 0.2,
    max_tokens: int = 4000,
    fallback_keys: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Один вызов ансамбля → разбор лучшего ответа в структуру.

    Возвращает dict:
        data            — распарсенный JSON лучшего ответа (или {})
        best_answer     — сырой текст лучшего ответа
        agreement_level — доля ответивших моделей
        models_used     — число ответивших моделей
    """
    replies = ensemble_complete(prompt, models=models, temperature=temperature, max_tokens=max_tokens)
    consensus = consensus_text(replies)
    best = consensus.get("best_answer") or ""

    data = extract_json(best, required_key)
    if data is None:
        for key in fallback_keys or []:
            data = extract_json(best, key)
            if data is not None:
                break

    return {
        "data": data or {},
        "best_answer": best,
        "agreement_level": consensus.get("agreement_level", 0.0),
        "models_used": len(consensus.get("all_answers", [])),
    }
