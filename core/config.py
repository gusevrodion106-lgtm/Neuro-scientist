"""Централизованная конфигурация проекта."""
import json
import os
from dotenv import load_dotenv

load_dotenv()

# Neo4j
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASS = os.getenv("NEO4J_PASS", "password123")

# OpenRouter / LLM
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Режим работы LLM: ensemble (true) или single (false)
USE_ENSEMBLE = os.getenv("USE_ENSEMBLE", "true").lower() == "true"
SINGLE_MODEL = os.getenv("SINGLE_MODEL", "MiniMax-M2.7")

try:
    ENSEMBLE_MODELS = json.loads(os.getenv("ENSEMBLE_MODELS", '["MiniMax-M2.7"]'))
except Exception:
    ENSEMBLE_MODELS = ["MiniMax-M2.7"]

# MiniMax (OpenAI-compatible API)
MINIMAX_API_KEY = os.getenv("MINIMAX_API_KEY", "")
MINIMAX_BASE_URL = os.getenv("MINIMAX_BASE_URL", "https://api.minimax.io/v1")
MINIMAX_MODEL = os.getenv("MINIMAX_MODEL", "MiniMax-M2.7")

# Hermes (теперь работает через MiniMax)
HERMES_API_KEY = os.getenv("HERMES_API_KEY", MINIMAX_API_KEY)
HERMES_BASE_URL = os.getenv("HERMES_BASE_URL", MINIMAX_BASE_URL)
HERMES_MODEL = os.getenv("HERMES_MODEL", MINIMAX_MODEL)

# Таймауты и размеры
REQUEST_DELAY = 1.5
REQUEST_TIMEOUT = 30
CHUNK_SIZE = 3000
CHUNK_OVERLAP = 300

# Пути
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Язык графа знаний (влияет на онтологию связей и язык сущностей)
KNOWLEDGE_GRAPH_LANGUAGE = os.getenv("KG_LANGUAGE", "ru").lower()
ONTOLOGY_PATH = os.path.join(PROJECT_ROOT, f"relation_ontology_{KNOWLEDGE_GRAPH_LANGUAGE}.json")
BOOKS_DIR = os.path.join(PROJECT_ROOT, "books")

# Парсер статей
PARSER_INTERVAL_HOURS = float(os.getenv("PARSER_INTERVAL_HOURS", "2"))
PARSER_USE_LLM_SUMMARY = os.getenv("PARSER_USE_LLM_SUMMARY", "true").lower() == "true"
FEEDS_FILE = os.path.join(PROJECT_ROOT, "parser_feeds.json")

# База знаний: глубина обхода графа (уровни связей от выбранных тегов)
KB_GRAPH_DEPTH = int(os.getenv("KB_GRAPH_DEPTH", "3"))
