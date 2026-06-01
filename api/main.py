"""FastAPI-сервер neuro-trainee.

Endpoints:
    POST /query          — Запрос к Hermes-оркестратору
    POST /hypothesis     — Генерация торговых гипотез
    POST /ensemble       — Ансамблевый анализ (Hermes + все модели)
    GET  /articles       — Список статей из базы знаний
    POST /parse          — Запустить парсер вручную
    GET  /sites          — Список источников для парсинга
    POST /sites          — Добавить источник
    DELETE /sites        — Удалить источник
    GET  /status         — Статус системы
    POST /skills/{name}  — Прямой вызов скилла
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from core.hermes import (
    HermesContext,
    create_context,
    close_context,
    run as hermes_run,
    synthesize_with_ensemble,
    generate_hypothesis as hermes_generate_hypothesis,
)
from core.neo4j_client import Neo4jClient
from librarian.parser.feed_manager import FeedManager
from librarian.parser.scheduler import ParserScheduler
from core.skills_registry import execute_skill, SKILL_SPECS
from core.config import PARSER_INTERVAL_HOURS, PARSER_USE_LLM_SUMMARY

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------

_neo4j: Optional[Neo4jClient] = None
_hermes: Optional[HermesContext] = None
_scheduler: Optional[ParserScheduler] = None
_feed_manager: Optional[FeedManager] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Инициализация и завершение работы приложения."""
    global _neo4j, _hermes, _scheduler, _feed_manager

    logger.info("Инициализация neuro-trainee API...")

    # Neo4j
    try:
        _neo4j = Neo4jClient()
        logger.info("✅ Neo4j подключён")
    except Exception as e:
        logger.warning(f"⚠️ Neo4j недоступен: {e}. Продолжаем без БД.")
        _neo4j = None

    # Hermes Orchestrator (функциональный контекст)
    _hermes = create_context(neo4j=_neo4j)
    if _neo4j is None:
        _neo4j = _hermes.neo4j  # переиспользуем созданное подключение
    logger.info("✅ Hermes оркестратор инициализирован")

    # Feed Manager
    _feed_manager = FeedManager()
    logger.info("✅ FeedManager инициализирован")

    # Parser Scheduler — запускаем фоновый парсер
    _scheduler = ParserScheduler(
        interval_hours=PARSER_INTERVAL_HOURS,
        use_llm_summary=PARSER_USE_LLM_SUMMARY,
    )
    started = _scheduler.start()
    if started:
        logger.info("✅ Планировщик парсера запущен (каждые 2 часа)")
    else:
        logger.warning("⚠️ APScheduler недоступен — автопарсинг выключен")

    yield  # Приложение работает

    # Завершение
    if _scheduler:
        _scheduler.stop()
    if _hermes:
        close_context(_hermes)
    logger.info("API завершил работу.")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="neuro-trainee API",
    description="Hermes AI Orchestrator — ансамбль нейросетей для крипто-трейдинга и алготрейдинга",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str = Field(..., description="Запрос пользователя")
    max_steps: int = Field(default=2, ge=1, le=8, description="Максимум шагов ReAct-цикла")
    use_ensemble: bool = Field(default=False, description="Запустить полный ансамбль")


class HypothesisRequest(BaseModel):
    query: str = Field(..., description="Запрос на гипотезу (например, 'стратегия на RSI для боковика')")
    indicators: Optional[List[str]] = Field(default=None, description="Список индикаторов")
    regime_hint: str = Field(default="", description="Рыночный режим (trending/sideways/volatile)")


class SkillRequest(BaseModel):
    params: Dict[str, Any] = Field(..., description="Параметры скилла")


class SiteRequest(BaseModel):
    name: str = Field(..., description="Название источника")
    url: str = Field(..., description="URL RSS-ленты или сайта")
    feed_type: str = Field(default="rss", description="Тип: rss или html")
    tags: Optional[List[str]] = Field(default=None, description="Теги источника")


class SiteDeleteRequest(BaseModel):
    url: str = Field(..., description="URL источника для удаления")


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _require_hermes() -> HermesContext:
    if _hermes is None:
        raise HTTPException(status_code=503, detail="Hermes оркестратор не инициализирован")
    return _hermes


def _require_neo4j() -> Neo4jClient:
    if _neo4j is None:
        raise HTTPException(status_code=503, detail="Neo4j недоступен")
    return _neo4j


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/status", summary="Статус системы")
async def get_status():
    """Возвращает статус всех компонентов системы."""
    neo4j_ok = False
    if _neo4j:
        try:
            _neo4j.run("RETURN 1")
            neo4j_ok = True
        except Exception:
            pass

    return {
        "status": "ok",
        "components": {
            "hermes": _hermes is not None,
            "neo4j": neo4j_ok,
            "scheduler": _scheduler.get_status() if _scheduler else {"is_running": False},
        },
    }


@app.post("/query", summary="Запрос к Hermes-оркестратору")
async def query(request: QueryRequest):
    """Отправить произвольный запрос к Hermes.

    Hermes анализирует запрос, при необходимости вызывает скиллы/ансамбль,
    и возвращает развёрнутый ответ.
    """
    ctx = _require_hermes()
    try:
        if request.use_ensemble:
            result = synthesize_with_ensemble(ctx, request.query)
        else:
            result = hermes_run(ctx, request.query, max_steps=request.max_steps)
        return result
    except Exception as e:
        logger.exception(f"Ошибка /query: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/hypothesis", summary="Генерация торговых гипотез")
async def generate_hypothesis(request: HypothesisRequest):
    """Hermes генерирует торговые гипотезы на основе графа знаний и свежих статей."""
    ctx = _require_hermes()
    try:
        result = hermes_generate_hypothesis(
            ctx,
            query=request.query,
            indicators=request.indicators,
            regime_hint=request.regime_hint,
        )
        return result
    except Exception as e:
        logger.exception(f"Ошибка /hypothesis: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ensemble", summary="Ансамблевый анализ")
async def ensemble_query(request: QueryRequest):
    """Запустить полный ансамбль: Hermes координирует несколько моделей."""
    ctx = _require_hermes()
    try:
        result = synthesize_with_ensemble(ctx, request.query)
        return result
    except Exception as e:
        logger.exception(f"Ошибка /ensemble: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/skills/{skill_name}", summary="Прямой вызов скилла")
async def run_skill(skill_name: str, request: SkillRequest):
    """Вызвать конкретный скилл напрямую, минуя Hermes.

    Доступные скиллы: hypothesizer, regime_classifier, analyst,
    backtester, ensemble_designer, coder, risk_manager
    """
    valid_skills = {s["name"] for s in SKILL_SPECS}
    if skill_name not in valid_skills:
        raise HTTPException(
            status_code=404,
            detail=f"Скилл '{skill_name}' не найден. Доступные: {sorted(valid_skills)}",
        )
    try:
        result = execute_skill(skill_name, request.params, neo4j=_neo4j)
        return {"skill": skill_name, "result": result}
    except Exception as e:
        logger.exception(f"Ошибка /skills/{skill_name}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/skills", summary="Список доступных скиллов")
async def list_skills():
    """Вернуть список всех доступных скиллов с описанием."""
    return {
        "skills": [
            {
                "name": s["name"],
                "description": s["description"],
                "params": s.get("params", {}),
            }
            for s in SKILL_SPECS
        ]
    }


# ---------------------------------------------------------------------------
# Articles
# ---------------------------------------------------------------------------

@app.get("/articles", summary="Список статей из базы знаний")
async def get_articles(limit: int = 20, source: Optional[str] = None, search: Optional[str] = None):
    """Получить список статей, сохранённых парсером."""
    neo4j = _require_neo4j()
    try:
        if search:
            rows = neo4j.run(
                "MATCH (a:Article) WHERE toLower(a.title) CONTAINS toLower($search) "
                "OR toLower(a.summary) CONTAINS toLower($search) "
                "RETURN a.title as title, a.url as url, a.summary as summary, "
                "a.source as source, a.published as published, a.tags as tags "
                "ORDER BY a.created DESC LIMIT $limit",
                {"search": search, "limit": min(limit, 100)},
            )
        elif source:
            rows = neo4j.run(
                "MATCH (a:Article) WHERE a.source = $source "
                "RETURN a.title as title, a.url as url, a.summary as summary, "
                "a.source as source, a.published as published, a.tags as tags "
                "ORDER BY a.created DESC LIMIT $limit",
                {"source": source, "limit": min(limit, 100)},
            )
        else:
            rows = neo4j.run(
                "MATCH (a:Article) RETURN a.title as title, a.url as url, "
                "a.summary as summary, a.source as source, "
                "a.published as published, a.tags as tags "
                "ORDER BY a.created DESC LIMIT $limit",
                {"limit": min(limit, 100)},
            )
        return {"articles": rows, "count": len(rows)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# Parser management
# ---------------------------------------------------------------------------

@app.post("/parse", summary="Запустить парсер вручную")
async def trigger_parse(background_tasks: BackgroundTasks):
    """Запустить парсер всех источников в фоне. Возвращает немедленно."""
    if _scheduler is None:
        raise HTTPException(status_code=503, detail="Планировщик не инициализирован")
    background_tasks.add_task(_scheduler.run_now)
    return {"status": "started", "message": "Парсинг запущен в фоне"}


@app.get("/sites", summary="Список источников для парсинга")
async def list_sites():
    """Получить все настроенные источники."""
    if _feed_manager is None:
        raise HTTPException(status_code=503, detail="FeedManager не инициализирован")
    return {"sites": _feed_manager.list_all()}


@app.post("/sites", summary="Добавить источник для парсинга", status_code=201)
async def add_site(request: SiteRequest):
    """Добавить новый сайт/RSS-ленту для парсинга."""
    if _feed_manager is None:
        raise HTTPException(status_code=503, detail="FeedManager не инициализирован")
    feed = _feed_manager.add(
        name=request.name,
        url=request.url,
        feed_type=request.feed_type,
        tags=request.tags,
    )
    return {"status": "added", "feed": feed}


@app.delete("/sites", summary="Удалить источник")
async def delete_site(request: SiteDeleteRequest):
    """Удалить источник по URL."""
    if _feed_manager is None:
        raise HTTPException(status_code=503, detail="FeedManager не инициализирован")
    removed = _feed_manager.remove(request.url)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Источник не найден: {request.url}")
    return {"status": "removed", "url": request.url}


# ---------------------------------------------------------------------------
# Entry point (для запуска напрямую)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)
