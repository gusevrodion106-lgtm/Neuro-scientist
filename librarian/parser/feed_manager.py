"""Менеджер источников (сайтов/RSS) для парсинга статей.

Хранит список источников в JSON-файле и в Neo4j.
Поддерживает RSS-ленты и прямые HTML-страницы.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

from core.config import FEEDS_FILE as _CONFIG_FEEDS_FILE

FEEDS_FILE = _CONFIG_FEEDS_FILE

# Источники по умолчанию — крипто и алготрейдинг
DEFAULT_FEEDS: List[Dict[str, Any]] = [
    # RSS-ленты
    {
        "name": "CoinDesk",
        "url": "https://www.coindesk.com/arc/outboundfeeds/rss/",
        "type": "rss",
        "tags": ["crypto", "news"],
        "enabled": True,
    },
    {
        "name": "CoinTelegraph",
        "url": "https://cointelegraph.com/rss",
        "type": "rss",
        "tags": ["crypto", "news"],
        "enabled": True,
    },
    {
        "name": "Decrypt",
        "url": "https://decrypt.co/feed",
        "type": "rss",
        "tags": ["crypto", "news"],
        "enabled": True,
    },
    {
        "name": "The Block",
        "url": "https://www.theblock.co/rss.xml",
        "type": "rss",
        "tags": ["crypto", "research"],
        "enabled": True,
    },
    {
        "name": "Blockonomi",
        "url": "https://blockonomi.com/feed/",
        "type": "rss",
        "tags": ["crypto", "education"],
        "enabled": True,
    },
    {
        "name": "CryptoQuant Blog",
        "url": "https://cryptoquant.com/feed",
        "type": "rss",
        "tags": ["crypto", "on-chain", "analytics"],
        "enabled": True,
    },
    {
        "name": "Glassnode Insights",
        "url": "https://insights.glassnode.com/rss/",
        "type": "rss",
        "tags": ["crypto", "on-chain", "analytics"],
        "enabled": True,
    },
    # Алготрейдинг
    {
        "name": "QuantInsti Blog",
        "url": "https://blog.quantinsti.com/feed/",
        "type": "rss",
        "tags": ["algotrading", "education"],
        "enabled": True,
    },
    {
        "name": "Towards Data Science (Trading)",
        "url": "https://towardsdatascience.com/feed/tagged/algorithmic-trading",
        "type": "rss",
        "tags": ["algotrading", "ml"],
        "enabled": True,
    },
    {
        "name": "QuantConnect Blog",
        "url": "https://www.quantconnect.com/blog/rss",
        "type": "rss",
        "tags": ["algotrading", "backtesting"],
        "enabled": False,  # Может не иметь публичного RSS
    },
]


class FeedManager:
    """Управляет списком источников для парсинга."""

    def __init__(self, feeds_file: str = FEEDS_FILE):
        self.feeds_file = feeds_file
        self._ensure_file()

    def _ensure_file(self) -> None:
        """Создаёт файл с дефолтными источниками, если его нет."""
        if not os.path.exists(self.feeds_file):
            self.save(DEFAULT_FEEDS)

    def load(self) -> List[Dict[str, Any]]:
        """Загружает список источников из файла."""
        try:
            with open(self.feeds_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            return list(DEFAULT_FEEDS)

    def save(self, feeds: List[Dict[str, Any]]) -> None:
        """Сохраняет список источников в файл."""
        with open(self.feeds_file, "w", encoding="utf-8") as f:
            json.dump(feeds, f, indent=2, ensure_ascii=False)

    def get_enabled(self) -> List[Dict[str, Any]]:
        """Возвращает только активные источники."""
        return [f for f in self.load() if f.get("enabled", True)]

    def add(self, name: str, url: str, feed_type: str = "rss", tags: Optional[List[str]] = None) -> Dict[str, Any]:
        """Добавить новый источник."""
        feeds = self.load()
        new_feed = {
            "name": name,
            "url": url,
            "type": feed_type,
            "tags": tags or [],
            "enabled": True,
            "added_at": datetime.utcnow().isoformat(),
        }
        feeds.append(new_feed)
        self.save(feeds)
        return new_feed

    def remove(self, url: str) -> bool:
        """Удалить источник по URL."""
        feeds = self.load()
        before = len(feeds)
        feeds = [f for f in feeds if f.get("url") != url]
        if len(feeds) < before:
            self.save(feeds)
            return True
        return False

    def toggle(self, url: str, enabled: bool) -> bool:
        """Включить/выключить источник."""
        feeds = self.load()
        for f in feeds:
            if f.get("url") == url:
                f["enabled"] = enabled
                self.save(feeds)
                return True
        return False

    def list_all(self) -> List[Dict[str, Any]]:
        """Вернуть все источники."""
        return self.load()
