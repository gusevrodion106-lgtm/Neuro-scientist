"""Планировщик фоновых задач для парсинга статей.

Использует APScheduler для периодического запуска парсера.
Парсер сохраняет статьи в books/articles/, запись в Neo4j делает ingest.py.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional

try:
    from apscheduler.schedulers.background import BackgroundScheduler
    from apscheduler.triggers.interval import IntervalTrigger
    APSCHEDULER_OK = True
except ImportError:
    APSCHEDULER_OK = False

from librarian.parser.feed_manager import FeedManager
from librarian.parser.article_parser import ArticleParser

logger = logging.getLogger(__name__)


class ParserScheduler:
    """Управляет фоновым запуском парсера статей."""

    def __init__(
        self,
        interval_hours: float = 2.0,
        use_llm_summary: bool = True,
        on_complete: Optional[Callable[[Dict[str, int]], None]] = None,
    ):
        """
        Args:
            interval_hours: Интервал запуска парсера в часах.
            use_llm_summary: Использовать LLM для суммаризации статей.
            on_complete: Коллбэк после каждого прогона. Получает dict {source: count}.
        """
        self.interval_hours = interval_hours
        self.use_llm_summary = use_llm_summary
        self.on_complete = on_complete
        self._scheduler: Any = None
        self.is_running = False
        self.last_stats: Dict[str, int] = {}

    def start(self) -> bool:
        """Запустить планировщик. Возвращает True при успехе."""
        if not APSCHEDULER_OK:
            logger.warning("APScheduler не установлен. Фоновый парсер недоступен.")
            return False

        if self.is_running:
            logger.info("Планировщик уже запущен.")
            return True

        self._scheduler = BackgroundScheduler(timezone="UTC")
        self._scheduler.add_job(
            func=self._run_parse,
            trigger=IntervalTrigger(hours=self.interval_hours),
            id="article_parser",
            name="Article Parser",
            replace_existing=True,
            max_instances=1,
        )
        self._scheduler.start()
        self.is_running = True
        logger.info(f"Планировщик запущен. Интервал: каждые {self.interval_hours} часов.")

        # Запустим первый прогон сразу в фоне
        self._scheduler.add_job(
            func=self._run_parse,
            id="article_parser_initial",
            name="Initial Parse",
            replace_existing=True,
            max_instances=1,
        )
        return True

    def stop(self) -> None:
        """Остановить планировщик."""
        if self._scheduler and self.is_running:
            self._scheduler.shutdown(wait=False)
            self.is_running = False
            logger.info("Планировщик остановлен.")

    def run_now(self) -> Dict[str, int]:
        """Запустить парсер немедленно (синхронно)."""
        return self._run_parse()

    def _run_parse(self) -> Dict[str, int]:
        """Выполнить полный цикл парсинга."""
        logger.info("Запуск парсера статей...")
        print("🔄 Запуск парсера статей...")

        feed_manager = FeedManager()
        feeds = feed_manager.get_enabled()

        stats: Dict[str, int] = {}
        try:
            parser = ArticleParser(use_llm_summary=self.use_llm_summary)
            stats = parser.parse_all(feeds)
            total = sum(stats.values())
            print(f"✅ Парсинг завершён. Новых статей: {total}")
            logger.info(f"Парсинг завершён. Новых статей: {total}. Статистика: {stats}")
        except Exception as e:
            logger.exception(f"Ошибка парсера: {e}")
            print(f"❌ Ошибка парсера: {e}")

        self.last_stats = stats
        if self.on_complete:
            try:
                self.on_complete(stats)
            except Exception:
                pass
        return stats

    def get_status(self) -> Dict[str, Any]:
        """Вернуть статус планировщика."""
        return {
            "is_running": self.is_running,
            "interval_hours": self.interval_hours,
            "last_stats": self.last_stats,
            "apscheduler_available": APSCHEDULER_OK,
        }
