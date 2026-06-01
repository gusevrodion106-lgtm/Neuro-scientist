"""Управление онтологией связей."""
import os
import json
import re
from .config import ONTOLOGY_PATH


def _ensure_default_ontology():
    """Создаёт пустой relation_ontology.json, если файла нет."""
    if not os.path.exists(ONTOLOGY_PATH):
        with open(ONTOLOGY_PATH, "w", encoding="utf-8") as f:
            json.dump({"canonical": [], "synonyms": {}}, f, indent=2, ensure_ascii=False)


def load_relation_ontology():
    """Загружает онтологию связей из JSON-файла.
    Возвращает {"canonical": set(), "synonyms": dict}"""
    _ensure_default_ontology()
    with open(ONTOLOGY_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {
        "canonical": set(data.get("canonical", [])),
        "synonyms": dict(data.get("synonyms", {}))
    }


def save_relation_ontology(ontology):
    """Сохраняет онтологию связей в JSON-файл."""
    payload = {
        "canonical": sorted(ontology["canonical"]),
        "synonyms": dict(sorted(ontology["synonyms"].items()))
    }
    with open(ONTOLOGY_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def sync_relation_ontology_with_neo4j(driver, ontology):
    """Дополняет онтологию типами связей, уже существующими в Neo4j."""
    with driver.session() as session:
        result = session.run("MATCH ()-[r]->() RETURN DISTINCT type(r) as t")
        for r in result:
            ontology["canonical"].add(r["t"])
    return ontology


def get_existing_relation_types_text(ontology):
    """Формирует текстовый блок с типами связей для промпта."""
    canonical = ontology.get("canonical", set())
    if not canonical:
        return ""
    lines = "EXISTING RELATION TYPES:\n"
    for t in sorted(canonical):
        lines += f"- {t}\n"
    lines += "\n"
    return lines


def normalize_relation(rel_type, synonyms=None):
    """Приводит тип связи к каноническому виду, используя synonyms из JSON."""
    if synonyms is None:
        _ensure_default_ontology()
        with open(ONTOLOGY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        synonyms = dict(data.get("synonyms", {}))
    raw = str(rel_type).strip()
    cleaned = re.sub(r'[^\w\s]', '', raw, flags=re.UNICODE)
    key = cleaned.lower().replace(" ", "_")
    return synonyms.get(key, key.upper() if key else "RELATED_TO")
