"""Ансамбль LLM через OpenRouter + majority voting."""
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from openai import OpenAI
from .config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, ENSEMBLE_MODELS, REQUEST_TIMEOUT, REQUEST_DELAY


def _ensure_client():
    return OpenAI(base_url=OPENROUTER_BASE_URL, api_key=OPENROUTER_API_KEY)


def call_single_model(client, model_id, prompt, temperature=0.1, max_tokens=3000):
    """Запрос к одной модели. Возвращает (model_id, raw_text) или (model_id, None)."""
    try:
        response = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=REQUEST_TIMEOUT,
        )
        return (model_id, response.choices[0].message.content)
    except Exception as e:
        print(f"    ⚠️ {model_id}: ошибка — {e}")
        return (model_id, None)


def call_ensemble(prompt, models=None, temperature=0.1, max_tokens=3000):
    """Параллельно запускает модели и возвращает список (model_id, raw_text)."""
    models = models or ENSEMBLE_MODELS
    client = _ensure_client()
    raw_results = []
    with ThreadPoolExecutor(max_workers=len(models)) as executor:
        futures = {
            executor.submit(call_single_model, client, model_id, prompt, temperature, max_tokens): model_id
            for model_id in models
        }
        for future in as_completed(futures):
            model_id = futures[future]
            try:
                result = future.result(timeout=REQUEST_TIMEOUT + 5)
                raw_results.append(result)
            except Exception as e:
                print(f"    ⚠️ {model_id}: таймаут/ошибка — {e}")
                raw_results.append((model_id, None))
    return raw_results


def parse_json(raw_text):
    """Извлекает JSON из ответа LLM."""
    if not raw_text:
        return None

    # Убираем reasoning-блоки (например, <think>...</think> у MiniMax)
    cleaned = re.sub(r'<think>.*?</think>', '', raw_text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'```json\s*', '', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'\s*```', '', cleaned)

    matches = re.findall(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', cleaned, re.DOTALL)
    if not matches:
        return None

    best_match = max(matches, key=len)
    fixed = re.sub(r',\s*}', '}', best_match)
    fixed = re.sub(r',\s*]', ']', fixed)

    try:
        return json.loads(fixed)
    except json.JSONDecodeError:
        entities = []
        relations = []
        ent_match = re.search(r'"entities"\s*:\s*(\[.*?\])', fixed, re.DOTALL)
        if ent_match:
            try:
                entities = json.loads(ent_match.group(1))
            except Exception:
                pass
        rel_match = re.search(r'"relations"\s*:\s*(\[.*?\])', fixed, re.DOTALL)
        if rel_match:
            try:
                relations = json.loads(rel_match.group(1))
            except Exception:
                pass
        if entities or relations:
            return {"entities": entities, "relations": relations}
        return None


def ensemble_vote(parsed_results, synonyms=None):
    """Majority voting: возвращает consensus-сущности и связи.
    parsed_results: [(model_id, data), ...]
    """
    synonyms = synonyms or {}

    # --- Голосование по сущностям ---
    entity_votes = {}
    entity_meta = {}

    for model_id, data in parsed_results:
        if not data:
            continue
        for e in data.get("entities", []):
            name = str(e.get("name", "")).strip()
            etype = str(e.get("type", "Concept")).strip()
            if len(name) < 2 or name.isdigit():
                continue
            key = (name.lower(), etype)
            entity_votes.setdefault(key, []).append(model_id)
            if key not in entity_meta:
                entity_meta[key] = {"contexts": [], "actions": [], "name": name, "type": etype}
            entity_meta[key]["contexts"].append(str(e.get("context", "")))
            entity_meta[key]["actions"].append(e.get("action", "create"))

    consensus_entities = []
    vote_stats = {"3/3": 0, "2/3": 0}
    for key, voters in entity_votes.items():
        count = len(voters)
        if count >= 2:
            meta = entity_meta[key]
            best_context = max(meta["contexts"], key=len) if meta["contexts"] else ""
            action = "merge" if "merge" in meta["actions"] else "create"
            confidence = 0.95 if count >= 3 else 0.75
            consensus_entities.append({
                "name": meta["name"],
                "type": meta["type"],
                "context": best_context,
                "action": action,
                "confidence": confidence,
                "models": voters
            })
            if count >= 3:
                vote_stats["3/3"] += 1
            else:
                vote_stats["2/3"] += 1

    # --- Голосование по связям ---
    relation_votes = {}

    for model_id, data in parsed_results:
        if not data:
            continue
        for r in data.get("relations", []):
            from_name = str(r.get("from", "")).strip()
            to_name = str(r.get("to", "")).strip()
            from_type = str(r.get("from_type", "")).strip()
            to_type = str(r.get("to_type", "")).strip()
            if not from_name or not to_name:
                continue
            key = (from_name.lower(), to_name.lower(), from_type, to_type)
            rel_type = _normalize_relation(r.get("type", "RELATED_TO"), synonyms)
            if key not in relation_votes:
                relation_votes[key] = {
                    "voters": [], "types": [], "from": from_name,
                    "to": to_name, "from_type": from_type, "to_type": to_type
                }
            relation_votes[key]["voters"].append(model_id)
            relation_votes[key]["types"].append(rel_type)

    consensus_relations = []
    for key, meta in relation_votes.items():
        voter_count = len(meta["voters"])
        if voter_count >= 2:
            type_counts = Counter(meta["types"])
            winner_type, winner_count = type_counts.most_common(1)[0]
            if winner_count >= 2:
                confidence = 0.95 if voter_count >= 3 else 0.75
                consensus_relations.append({
                    "from": meta["from"],
                    "to": meta["to"],
                    "from_type": meta["from_type"],
                    "to_type": meta["to_type"],
                    "type": winner_type,
                    "confidence": confidence,
                    "models": meta["voters"]
                })

    return {
        "entities": consensus_entities,
        "relations": consensus_relations,
        "meta": {
            "entity_votes": {f"{k[0]}|{k[1]}": v for k, v in entity_votes.items()},
            "models_used": len([r for r in parsed_results if r[1]]),
            "entity_stats": vote_stats
        }
    }


def _normalize_relation(rel_type, synonyms=None):
    """Приводит тип связи к каноническому виду."""
    synonyms = synonyms or {}
    raw = str(rel_type).strip()
    cleaned = re.sub(r'[^a-zA-Z0-9_\s]', '', raw)
    key = cleaned.lower().replace(" ", "_")
    return synonyms.get(key, key.upper() if key else "RELATED_TO")


def ensemble_consensus_text(raw_results, topic="ответ"):
    """Простое текстовое голосование: собирает все ответы и выбирает лучший по heuristics.
    Для скиллов, которым нужен текстовый консенсус, а не структурированный JSON.
    Возвращает dict с полями: best_answer, all_answers, agreement_level (0-1).
    """
    valid = [(mid, text) for mid, text in raw_results if text]
    if not valid:
        return {"best_answer": None, "all_answers": [], "agreement_level": 0.0}

    # Если все 3 ответили — высокое согласие
    agreement = len(valid) / len(raw_results)

    # Выбираем самый длинный непустой ответ как "лучший" (heuristic)
    best = max(valid, key=lambda x: len(x[1].strip()))

    return {
        "best_answer": best[1],
        "best_model": best[0],
        "all_answers": [{"model": mid, "text": text} for mid, text in valid],
        "agreement_level": agreement
    }
