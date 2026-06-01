"""Конвертер PDF в JSON-чанки для библиотекаря (ingest.py).

Берёт PDF из books/, извлекает текст (включая OCR для сканов),
разбивает на чанки и сохраняет каждый чанк как JSON в books/articles/.

Только ingest.py имеет право записывать в Neo4j.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from typing import List, Dict, Any

from core.config import BOOKS_DIR, CHUNK_SIZE, CHUNK_OVERLAP

try:
    import pdfplumber
    PDFPLUMBER_OK = True
except ImportError:
    PDFPLUMBER_OK = False

try:
    from pdf2image import convert_from_path
    from PIL import Image
    PDF2IMAGE_OK = True
except ImportError:
    PDF2IMAGE_OK = False

try:
    import pytesseract
    PYTESSERACT_OK = True
except ImportError:
    PYTESSERACT_OK = False


def _clean_text(text: str) -> str:
    """Базовая очистка текста."""
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def _chunk_id(pdf_name: str, idx: int) -> str:
    base = hashlib.sha256(f"{pdf_name}:{idx}".encode()).hexdigest()[:16]
    return base


def extract_text_from_pdf(path: str) -> str:
    """Извлекает текст из PDF. При необходимости использует OCR."""
    if not PDFPLUMBER_OK:
        raise RuntimeError("pdfplumber не установлен. Установите: pip install pdfplumber")

    text = ""
    with pdfplumber.open(path) as pdf:
        total = len(pdf.pages)
        print(f"PDF страниц: {total}")
        for i, page in enumerate(pdf.pages):
            t = page.extract_text()
            if t:
                text += t + "\n"
                print(f"  Стр.{i+1}/{total}: {len(t)} симв.")
            else:
                print(f"  Стр.{i+1}/{total}: нет цифрового текста → OCR")

    if not text.strip():
        if not PDF2IMAGE_OK or not PYTESSERACT_OK:
            raise RuntimeError(
                "PDF — скан, но OCR недоступен. "
                "Установите: pip install pdf2image pytesseract, и системный Tesseract"
            )
        print("Весь PDF — скан. Запускаем OCR для всех страниц...")
        images = convert_from_path(path, dpi=200)
        for i, img in enumerate(images):
            ocr = pytesseract.image_to_string(img, lang='eng+rus')
            text += ocr + "\n"
            print(f"  OCR стр.{i+1}/{len(images)}: {len(ocr)} симв.")

    return _clean_text(text)


def split_into_chunks(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Разбивает текст на чанки с перекрытием."""
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunks.append(text[start:end])
        if end == text_len:
            break
        start = end - overlap
    return chunks


def convert_pdf(pdf_path: str, articles_dir: str) -> List[str]:
    """Конвертирует один PDF в JSON-чанки. Возвращает список созданных файлов."""
    pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
    print(f"\n📄 Конвертация PDF: {pdf_name}")

    full_text = extract_text_from_pdf(pdf_path)
    print(f"Всего извлечено: {len(full_text)} символов")

    if len(full_text) < 200:
        print("Слишком мало текста. Пропускаем.")
        return []

    chunks = split_into_chunks(full_text, CHUNK_SIZE, CHUNK_OVERLAP)
    print(f"Разбито на {len(chunks)} чанков")

    created_files = []
    for i, chunk_text in enumerate(chunks, 1):
        art_id = _chunk_id(pdf_name, i)
        payload: Dict[str, Any] = {
            "art_id": art_id,
            "title": f"{pdf_name} (часть {i}/{len(chunks)})",
            "url": f"file://{os.path.abspath(pdf_path)}#chunk={i}",
            "content": chunk_text,
            "summary": chunk_text[:500],
            "source": f"pdf:{pdf_name}",
            "tags": ["pdf", "book"],
            "published": "",
            "scraped_at": datetime.now(timezone.utc).isoformat(),
        }

        filepath = os.path.join(articles_dir, f"{art_id}.json")
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        created_files.append(filepath)
        print(f"  💾 Чанк {i}/{len(chunks)} → {filepath}")

    return created_files


def convert_all_pdfs(books_dir: str = BOOKS_DIR) -> Dict[str, List[str]]:
    """Сканирует books/, конвертирует все PDF в JSON-чанки.

    Returns:
        dict {pdf_name: [list_of_json_files]}
    """
    articles_dir = os.path.join(books_dir, "articles")
    os.makedirs(articles_dir, exist_ok=True)

    pdf_files = [
        os.path.join(books_dir, f)
        for f in sorted(os.listdir(books_dir))
        if f.lower().endswith(".pdf")
    ]

    if not pdf_files:
        print("PDF не найдены в books/")
        return {}

    results: Dict[str, List[str]] = {}
    for pdf_path in pdf_files:
        pdf_name = os.path.basename(pdf_path)
        try:
            files = convert_pdf(pdf_path, articles_dir)
            results[pdf_name] = files
        except Exception as e:
            print(f"❌ Ошибка конвертации {pdf_name}: {e}")
            results[pdf_name] = []

    return results
