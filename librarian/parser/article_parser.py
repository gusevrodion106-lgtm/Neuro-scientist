"""Парсер статей — загружает, парсит и сохраняет статьи в папку books/articles/.

Поддерживает:
- RSS/Atom ленты (feedparser)
- HTML-страницы (BeautifulSoup)
- Извлечение краткого содержания через LLM

Сохраняет статьи как JSON-файлы в books/articles/.
Запись в Neo4j выполняет только ingest.py (библиотекарь).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from core.config import (
    BOOKS_DIR,
    HERMES_API_KEY,
    HERMES_BASE_URL,
    HERMES_MODEL,
    REQUEST_TIMEOUT,
)

try:
    import feedparser  # type: ignore
    FEEDPARSER_OK = True
except ImportError:
    FEEDPARSER_OK = False

try:
    import requests  # type: ignore
    from bs4 import BeautifulSoup  # type: ignore
    REQUESTS_OK = True
except ImportError:
    REQUESTS_OK = False

try:
    from openai import OpenAI
    OPENAI_OK = True
except ImportError:
    OPENAI_OK = False


_HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; neuro-trainee-bot/1.0; +https://github.com/neuro-trainee)"
}

_ARTICLE_LIMIT_PER_FEED = 20  # Максимум статей за один проход
_SUMMARY_MAX_CHARS = 8000     # Максимум символов текста для суммаризации

ARTICLES_DIR = os.path.join(BOOKS_DIR, "articles")


def _article_id(url: str) -> str:
    """Стабильный ID статьи на основе URL."""
    return hashlib.sha256(url.encode()).hexdigest()[:16]


def _clean_text(text: str) -> str:
    """Базовая очистка текста от HTML-артефактов."""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&[a-z]+;", " ", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def _parse_date(date_str: Optional[str]) -> str:
    """Нормализует дату в строку ISO-8601."""
    if not date_str:
        return datetime.now(timezone.utc).isoformat()
    try:
        import email.utils
        parsed = email.utils.parsedate_to_datetime(date_str)
        return parsed.isoformat()
    except Exception:
        pass
    # Пробуем feedparser struct_time
    try:
        import time as _time
        t = _time.strptime(date_str, "%Y-%m-%dT%H:%M:%SZ")
        return datetime(*t[:6], tzinfo=timezone.utc).isoformat()
    except Exception:
        return date_str


class ArticleParser:
    """Парсит статьи из RSS и HTML-страниц, сохраняет в books/articles/."""

    def __init__(self, use_llm_summary: bool = True):
        self.use_llm_summary = use_llm_summary and OPENAI_OK
        self._llm_client: Optional[Any] = None
        if self.use_llm_summary:
            self._llm_client = OpenAI(base_url=HERMES_BASE_URL, api_key=HERMES_API_KEY)
        os.makedirs(ARTICLES_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse_feed(self, feed_config: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Парсит один источник (RSS или HTML).

        Returns:
            Список словарей с полями: title, url, summary, content, published, source, tags
        """
        feed_type = feed_config.get("type", "rss")
        url = feed_config["url"]
        source = feed_config.get("name", url)
        tags = feed_config.get("tags", [])

        if feed_type == "rss":
            articles = self._parse_rss(url, source, tags)
        elif feed_type == "html":
            articles = self._parse_html(url, source, tags)
        else:
            print(f"⚠️ Неизвестный тип источника: {feed_type}")
            articles = []

        return articles

    def parse_and_store(self, feed_config: Dict[str, Any]) -> int:
        """Парсит источник и сохраняет новые статьи в books/articles/.

        Returns:
            Количество сохранённых новых статей.
        """
        articles = self.parse_feed(feed_config)
        count = 0
        for article in articles:
            if self._save_article(article):
                count += 1
        return count

    def parse_all(self, feeds: List[Dict[str, Any]], delay: float = 1.5) -> Dict[str, int]:
        """Парсит все источники последовательно.

        Returns:
            dict {source_name: new_articles_count}
        """
        stats: Dict[str, int] = {}
        for feed in feeds:
            if not feed.get("enabled", True):
                continue
            source = feed.get("name", feed["url"])
            try:
                count = self.parse_and_store(feed)
                stats[source] = count
                print(f"  ✅ {source}: +{count} новых статей")
            except Exception as e:
                print(f"  ❌ {source}: ошибка — {e}")
                stats[source] = 0
            time.sleep(delay)
        return stats

    # ------------------------------------------------------------------
    # RSS parsing
    # ------------------------------------------------------------------

    def _parse_rss(self, url: str, source: str, tags: List[str]) -> List[Dict[str, Any]]:
        if not FEEDPARSER_OK:
            print("⚠️ feedparser не установлен. Пропускаем RSS.")
            return []
        try:
            feed = feedparser.parse(url, request_headers=_HTTP_HEADERS)
            articles = []
            for entry in feed.entries[:_ARTICLE_LIMIT_PER_FEED]:
                title = getattr(entry, "title", "")
                link = getattr(entry, "link", "")
                if not link:
                    continue
                # Контент
                content = ""
                if hasattr(entry, "content") and entry.content:
                    content = _clean_text(entry.content[0].get("value", ""))
                elif hasattr(entry, "summary"):
                    content = _clean_text(getattr(entry, "summary", ""))
                elif hasattr(entry, "description"):
                    content = _clean_text(getattr(entry, "description", ""))

                published = _parse_date(
                    getattr(entry, "published", None) or getattr(entry, "updated", None)
                )
                articles.append({
                    "title": _clean_text(title),
                    "url": link,
                    "content": content[:_SUMMARY_MAX_CHARS],
                    "published": published,
                    "source": source,
                    "tags": tags,
                })
            return articles
        except Exception as e:
            print(f"  ⚠️ RSS ошибка ({url}): {e}")
            return []

    # ------------------------------------------------------------------
    # HTML parsing
    # ------------------------------------------------------------------

    def _parse_html(self, url: str, source: str, tags: List[str]) -> List[Dict[str, Any]]:
        if not REQUESTS_OK:
            print("⚠️ requests/beautifulsoup4 не установлен.")
            return []
        try:
            resp = requests.get(url, headers=_HTTP_HEADERS, timeout=15)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "lxml")

            # Ищем статьи/новости на странице
            articles = []
            for a_tag in soup.find_all("a", href=True)[:50]:
                href = a_tag["href"]
                if not href.startswith("http"):
                    from urllib.parse import urljoin
                    href = urljoin(url, href)
                text = a_tag.get_text(strip=True)
                if len(text) > 20:
                    articles.append({
                        "title": text[:200],
                        "url": href,
                        "content": "",
                        "published": datetime.now(timezone.utc).isoformat(),
                        "source": source,
                        "tags": tags,
                    })
            return articles[:_ARTICLE_LIMIT_PER_FEED]
        except Exception as e:
            print(f"  ⚠️ HTML ошибка ({url}): {e}")
            return []

    # ------------------------------------------------------------------
    # LLM summarization
    # ------------------------------------------------------------------

    def _summarize(self, title: str, content: str) -> str:
        """Создаёт краткое резюме статьи через Hermes."""
        if not self.use_llm_summary or not self._llm_client:
            return content[:500]
        if not content or len(content) < 100:
            return content

        prompt = f"""Кратко (2-3 предложения) опиши суть этой статьи на русском языке.
Сфокусируйся на торговых идеях, трендах, рисках и стратегиях.

Заголовок: {title}
Текст: {content[:3000]}

Ответ (только текст, без вступлений):"""
        try:
            resp = self._llm_client.chat.completions.create(
                model=HERMES_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=300,
                timeout=REQUEST_TIMEOUT,
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            print(f"    ⚠️ Суммаризация ошибка: {e}")
            return content[:500]

    # ------------------------------------------------------------------
    # File storage
    # ------------------------------------------------------------------

    def _save_article(self, article: Dict[str, Any]) -> bool:
        """Сохраняет статью в books/articles/{art_id}.json.

        Returns True если статья новая и была сохранена.
        """
        art_id = _article_id(article["url"])
        filepath = os.path.join(ARTICLES_DIR, f"{art_id}.json")

        # Проверяем, существует ли уже
        if os.path.exists(filepath):
            return False

        # Суммаризируем
        summary = self._summarize(article["title"], article.get("content", ""))

        # Формируем payload
        payload = {
            "art_id": art_id,
            "title": article.get("title", ""),
            "url": article.get("url", ""),
            "content": article.get("content", ""),
            "summary": summary,
            "source": article.get("source", ""),
            "tags": article.get("tags", []),
            "published": article.get("published", ""),
            "scraped_at": datetime.now(timezone.utc).isoformat(),
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        return True
