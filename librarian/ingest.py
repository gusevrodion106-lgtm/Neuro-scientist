"""Библиотекарь — единственный модуль, который пишет в Neo4j.

Обрабатывает JSON-файлы из books/articles/:
- Статьи из интернета (article_parser.py)
- Чанки из PDF (pdf_converter.py)

Извлекает сущности и связи через ансамбль LLM, сохраняет в граф знаний.
"""
import os
import json
import re
import time
from neo4j import GraphDatabase
from dotenv import load_dotenv
from openai import OpenAI

from core.config import (
    NEO4J_URI,
    NEO4J_USER,
    NEO4J_PASS,
    ENSEMBLE_MODELS,
    REQUEST_DELAY,
    REQUEST_TIMEOUT,
    BOOKS_DIR,
    ONTOLOGY_PATH,
    USE_ENSEMBLE,
    SINGLE_MODEL,
    OPENROUTER_BASE_URL,
    MINIMAX_API_KEY,
    MINIMAX_BASE_URL,
    KNOWLEDGE_GRAPH_LANGUAGE,
)
from core.llm_ensemble import call_single_model, parse_json, ensemble_vote
from core.ontology import (
    load_relation_ontology,
    save_relation_ontology,
    sync_relation_ontology_with_neo4j,
    get_existing_relation_types_text,
    normalize_relation,
)

load_dotenv()

ARTICLES_DIR = os.path.join(BOOKS_DIR, "articles")


def deduplicate_entities(entities):
    """Удаляет дубли сущностей внутри одного чанка; фильтрует шум (однобуквенные, цифры)."""
    seen = {}
    result = []
    for e in entities:
        name = str(e.get("name", "")).strip()
        etype = str(e.get("type", "Concept")).strip()
        if len(name) < 2:
            continue
        if name.isdigit():
            continue
        key = (name.lower(), etype)
        action = e.get("action", "create")
        if key in seen:
            if action == "merge":
                seen[key]["action"] = "merge"
            continue
        seen[key] = e
        result.append(e)
    return result


def get_existing_entities(driver):
    query = "MATCH (n) RETURN labels(n)[0] as type, n.name as name LIMIT 200"
    with driver.session() as session:
        result = session.run(query)
        return [{"type": r["type"], "name": r["name"]} for r in result]


def _build_prompt_en(text_chunk, existing_entities, existing_relations_text, chunk_num, total_chunks):
    existing_text = ""
    if existing_entities:
        existing_text = "EXISTING ENTITIES IN KNOWLEDGE GRAPH:\n"
        for e in existing_entities[:50]:
            existing_text += f"- [{e['type']}] {e['name']}\n"
        existing_text += "\n"

    prompt = f"""You are an intelligent knowledge graph builder.
Read the text below and extract ALL significant entities and relationships.
Return ONLY valid JSON. No markdown code blocks. No text outside JSON.

Format:
{{
  "entities": [
    {{"name": "...", "type": "...", "context": "...", "action": "create|merge"}}
  ],
  "relations": [
    {{"from": "...", "from_type": "...", "to": "...", "to_type": "...", "type": "..."}}
  ]
}}

Rules:
1. If entity matches existing list above, use SAME name and type, action=merge.
2. If new, action=create.
3. context must be ONE sentence, no quotes inside, no newlines.
4. Prefer EXISTING RELATION TYPES listed above. If none fit semantically, invent a NEW short UPPER_CASE type with underscores (e.g., MENTIONS, BUILDS_ON, CRITIQUES).
5. from_type and to_type MUST match the entity types used above.
6. DO NOT use single-letter names or mathematical variables as entities.
7. ALL entity names, context descriptions, and relation endpoint names MUST be in English.

{existing_text}{existing_relations_text}TEXT CHUNK {chunk_num} of {total_chunks}:
{text_chunk}
"""
    return prompt


def _build_prompt_ru(text_chunk, existing_entities, existing_relations_text, chunk_num, total_chunks):
    existing_text = ""
    if existing_entities:
        existing_text = "СУЩЕСТВУЮЩИЕ СУЩНОСТИ В ГРАФЕ:\n"
        for e in existing_entities[:50]:
            existing_text += f"- [{e['type']}] {e['name']}\n"
        existing_text += "\n"

    prompt = f"""Ты строишь граф знаний. Прочитай текст и извлеки ВСЕ значимые сущности и связи.
Верни ТОЛЬКО валидный JSON. Без markdown-блоков. Без текста вне JSON.

Пример правильного ответа:
{{
  "entities": [
    {{"name": "Дисперсия", "type": "StatisticalMeasure", "context": "Мера разброса значений", "action": "create"}}
  ],
  "relations": [
    {{"from": "Дисперсия", "from_type": "StatisticalMeasure", "to": "Портфель", "to_type": "Portfolio", "type": "влияет на"}}
  ]
}}

Правила:
1. Если сущность уже есть в списке выше — используй ТОТ ЖЕ name и type, action=merge.
2. Если новая — action=create.
3. context — одно предложение, без кавычек внутри, без переносов строк.
4. type связи — короткая русская глагольная фраза: "влияет на", "состоит из", "связан с", "определяет", "включает". НЕ используй английские названия связей.
5. from_type и to_type должны совпадать с типами сущностей.
6. НЕ используй однобуквенные имена сущностей.
7. ВСЕ name сущностей, context и названия связей — только на русском языке.

{existing_text}{existing_relations_text}ТЕКСТ (фрагмент {chunk_num} из {total_chunks}):
{text_chunk}
"""
    return prompt


def build_prompt(text_chunk, existing_entities, existing_relations_text, chunk_num, total_chunks):
    if KNOWLEDGE_GRAPH_LANGUAGE == "ru":
        return _build_prompt_ru(text_chunk, existing_entities, existing_relations_text, chunk_num, total_chunks)
    return _build_prompt_en(text_chunk, existing_entities, existing_relations_text, chunk_num, total_chunks)


def call_llm_for_ingest(client, text_chunk, existing_entities, existing_relations_text, chunk_num, total_chunks):
    """Запускает LLM: ансамбль (parallel) или single mode."""
    prompt = build_prompt(text_chunk, existing_entities, existing_relations_text, chunk_num, total_chunks)
    raw_results = []

    if USE_ENSEMBLE:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=len(ENSEMBLE_MODELS)) as executor:
            futures = {
                executor.submit(call_single_model, client, model_id, prompt): model_id
                for model_id in ENSEMBLE_MODELS
            }
            for future in as_completed(futures):
                model_id = futures[future]
                try:
                    result = future.result(timeout=REQUEST_TIMEOUT + 5)
                    raw_results.append(result)
                except Exception as e:
                    print(f"    ⚠️ {model_id}: таймаут/ошибка — {e}")
                    raw_results.append((model_id, None))
    else:
        model_id = SINGLE_MODEL
        try:
            result = call_single_model(client, model_id, prompt)
            raw_results.append(result)
        except Exception as e:
            print(f"    ⚠️ {model_id}: ошибка — {e}")
            raw_results.append((model_id, None))

    return raw_results


def save_chunk_to_graph(driver, data, source_name, ontology):
    entities = data.get("entities", [])
    relations = data.get("relations", [])

    entities = deduplicate_entities(entities)

    if not entities and not relations:
        return 0, 0, set()

    new_types = set()

    def write(tx, entities, relations):
        nodes = 0
        rels = 0

        for e in entities:
            name = str(e.get("name", "Unknown")).strip()
            label = str(e.get("type", "Concept")).strip()
            context = str(e.get("context", ""))
            context = context.replace('"', "'").replace('\n', ' ').replace('\\', '/')[:500]

            safe_label = re.sub(r'[^\w]', '_', label, flags=re.UNICODE)
            if safe_label and safe_label[0].isdigit():
                safe_label = "Type_" + safe_label
            if not safe_label:
                safe_label = "Concept"

            confidence = float(e.get("confidence", 0.75))
            models = e.get("models", [])
            tx.run(f"""
                MERGE (n:{safe_label} {{name: $name}})
                ON CREATE SET n.created = datetime(), n.source = $source, n.context = $context,
                              n.confidence = $confidence, n.models = $models
                ON MATCH SET n.updated = datetime(), n.context = coalesce(n.context, '') + ' | ' + $context
            """, name=name, source=source_name, context=context, confidence=confidence, models=models)
            nodes += 1

        for r in relations:
            from_name = str(r.get("from", "")).strip()
            to_name = str(r.get("to", "")).strip()
            from_type = str(r.get("from_type", "")).strip()
            to_type = str(r.get("to_type", "")).strip()

            rel_type = normalize_relation(r.get("type", "RELATED_TO"), ontology.get("synonyms"))
            safe_rel = re.sub(r'[^\w]', '_', rel_type, flags=re.UNICODE)
            if not safe_rel or set(safe_rel) <= {"_"}:
                safe_rel = "СВЯЗАН_С"

            if rel_type not in ontology["canonical"]:
                new_types.add(rel_type)

            if from_name and to_name:
                if from_type and to_type:
                    safe_from_label = re.sub(r'[^\w]', '_', from_type, flags=re.UNICODE)
                    safe_to_label = re.sub(r'[^\w]', '_', to_type, flags=re.UNICODE)
                    if safe_from_label and safe_from_label[0].isdigit():
                        safe_from_label = "Type_" + safe_from_label
                    if safe_to_label and safe_to_label[0].isdigit():
                        safe_to_label = "Type_" + safe_to_label
                    if not safe_from_label:
                        safe_from_label = "Concept"
                    if not safe_to_label:
                        safe_to_label = "Concept"

                    tx.run(f"""
                        MATCH (a:{safe_from_label} {{name: $from_name}})
                        MATCH (b:{safe_to_label} {{name: $to_name}})
                        WITH a, b LIMIT 1
                        MERGE (a)-[rel:{safe_rel}]->(b)
                        ON CREATE SET rel.source = $source, rel.confidence = $confidence, rel.models = $models
                    """, from_name=from_name, to_name=to_name, source=source_name, confidence=r.get("confidence", 0.75), models=r.get("models", []))
                else:
                    tx.run(f"""
                        MATCH (a {{name: $from_name}})
                        MATCH (b {{name: $to_name}})
                        WITH a, b LIMIT 1
                        MERGE (a)-[rel:{safe_rel}]->(b)
                        ON CREATE SET rel.source = $source, rel.confidence = $confidence, rel.models = $models
                    """, from_name=from_name, to_name=to_name, source=source_name, confidence=r.get("confidence", 0.75), models=r.get("models", []))
                rels += 1

        return nodes, rels

    with driver.session() as session:
        n, r = session.execute_write(write, entities, relations)
    return n, r, new_types


def collect_article_jsons(articles_dir: str) -> list:
    """Собирает все JSON-файлы статей для обработки."""
    if not os.path.isdir(articles_dir):
        return []
    return sorted([
        os.path.join(articles_dir, f)
        for f in os.listdir(articles_dir)
        if f.lower().endswith(".json")
    ])


def process_json_article(driver, client, ontology, filepath: str, existing: list, existing_relations_text: str):
    """Обрабатывает один JSON-файл (статья или PDF-чанк)."""
    print("=" * 60)
    print(f"ОБРАБОТКА: {os.path.basename(filepath)}")
    print("=" * 60)

    with open(filepath, "r", encoding="utf-8") as f:
        article = json.load(f)

    # Формируем текст для анализа
    parts = []
    if article.get("title"):
        parts.append(f"Title: {article['title']}")
    if article.get("summary"):
        parts.append(f"Summary: {article['summary']}")
    if article.get("content"):
        parts.append(f"Content: {article['content']}")

    text = "\n\n".join(parts)
    print(f"Текст: {len(text)} символов")

    if len(text) < 100:
        print("Слишком мало текста. Пропускаем.")
        return 0, 0

    mode_label = "ансамбль" if USE_ENSEMBLE else "single mode"
    print(f"  🚀 Запуск {mode_label}...")
    raw_results = call_llm_for_ingest(client, text, existing, existing_relations_text, 1, 1)

    parsed_results = []
    for model_id, raw in raw_results:
        if raw:
            data = parse_json(raw)
            if data:
                parsed_results.append((model_id, data))
                print(f"    ✅ {model_id}: {len(data.get('entities', []))} сущ, {len(data.get('relations', []))} связ")
            else:
                print(f"    ❌ {model_id}: JSON не распарсен")
        else:
            print(f"    ❌ {model_id}: нет ответа")

    if USE_ENSEMBLE:
        if len(parsed_results) < 2:
            print("  Пропускаем (менее 2 моделей ответили)")
            return 0, 0
        consensus = ensemble_vote(parsed_results, ontology.get("synonyms"))
    else:
        if not parsed_results:
            print("  Пропускаем (модель не ответила)")
            return 0, 0
        model_id, data = parsed_results[0]
        # Нормализуем типы связей: пробелы → подчёркивания, UPPER_CASE
        for r in data.get("relations", []):
            rel_type = str(r.get("type", "")).strip()
            rel_type = re.sub(r'\s+', ' ', rel_type).upper().replace(" ", "_")
            if not rel_type or set(rel_type) <= {"_"}:
                rel_type = "СВЯЗАН_С"
            r["type"] = rel_type
            r["models"] = [model_id]
            r.setdefault("confidence", 0.5)
        # Добавляем метаданные для совместимости с save_chunk_to_graph
        for e in data.get("entities", []):
            e["models"] = [model_id]
            e.setdefault("confidence", 0.5)
        consensus = data
        print(f"  📊 Single: {len(consensus.get('entities', []))} сущностей, {len(consensus.get('relations', []))} связей")
    entities = consensus.get("entities", [])
    relations = consensus.get("relations", [])

    if not entities and not relations:
        print("  Пропускаем (пустой результат)")
        return 0, 0

    print(f"  📊 Консенсус: {len(entities)} сущностей, {len(relations)} связей")
    for e in entities[:3]:
        print(f"    [{e.get('action','?')}] [{e.get('type')}] {e.get('name')} (conf: {e.get('confidence')})")

    source_name = article.get("source", os.path.basename(filepath))
    nodes, rels, new_types = save_chunk_to_graph(driver, consensus, source_name, ontology)
    print(f"  Записано: {nodes} узлов, {rels} связей")

    if new_types:
        ontology["canonical"].update(new_types)
        save_relation_ontology(ontology)
        print(f"  ➕ Новые типы связей добавлены в онтологию: {', '.join(sorted(new_types))}")

    return nodes, rels


def main_ingest():
    json_files = collect_article_jsons(ARTICLES_DIR)
    if not json_files:
        print("Нет JSON-статей для обработки в books/articles/")
        print("  Сначала запустите парсер статей или конвертер PDF.")
        return

    print(f"Найдено JSON-файлов: {len(json_files)}")
    for path in json_files:
        print(f"  • {os.path.basename(path)}")

    print("\nПодключение к Neo4j...")
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))

    existing = get_existing_entities(driver)
    print(f"В графе уже есть: {len(existing)} сущностей")

    ontology = load_relation_ontology()
    ontology = sync_relation_ontology_with_neo4j(driver, ontology)
    save_relation_ontology(ontology)
    print(f"Онтология связей: {len(ontology['canonical'])} типов")
    print(f"Язык графа: {KNOWLEDGE_GRAPH_LANGUAGE.upper()}")

    if USE_ENSEMBLE:
        client = OpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=os.getenv("OPENROUTER_API_KEY"),
        )
        print("Режим: АНСАМБЛЬ (OpenRouter)")
    else:
        client = OpenAI(
            base_url=MINIMAX_BASE_URL,
            api_key=MINIMAX_API_KEY,
        )
        print(f"Режим: SINGLE ({SINGLE_MODEL} via MiniMax)")

    total_nodes = 0
    total_rels = 0

    for i, filepath in enumerate(json_files, 1):
        existing_relations_text = get_existing_relation_types_text(ontology)
        nodes, rels = process_json_article(driver, client, ontology, filepath, existing, existing_relations_text)
        total_nodes += nodes
        total_rels += rels

        # Обновляем existing для следующего файла
        existing = get_existing_entities(driver)

        if i < len(json_files):
            print(f"\nПауза {REQUEST_DELAY} сек...")
            time.sleep(REQUEST_DELAY)

    driver.close()

    print("\n" + "=" * 60)
    print(f"ИТОГО: Записано {total_nodes} узлов, {total_rels} связей")
    print("=" * 60)
    print("Проверь граф: http://localhost:7474")
    print("Запрос: MATCH (n) RETURN n LIMIT 100;")


if __name__ == "__main__":
    main_ingest()
