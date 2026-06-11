"""Конвертер видео в текстовые JSON-чанки для библиотекаря (ingest.py).

Берёт видео из books/, извлекает текст,
разбивает на чанки и сохраняет каждый чанк как JSON в books/articles/.

Только ingest.py имеет право записывать в Neo4j.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile

from datetime import datetime, timezone
from typing import List, Dict, Any

from core.config import BOOKS_DIR, CHUNK_SIZE, CHUNK_OVERLAP

try:
    import whisper
    WHISPER_OK = True
except ImportError:
    WHISPER_OK = False


def _chunk_id(video_name: str, idx: int) -> str:
    base = hashlib.sha256(f"{video_name}:{idx}".encode()).hexdigest()[:16]
    return base


def _extract_audio(video_path: str) -> str:
    """извлекает аудиодорожку из видео"""

    tmp = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
    tmp.close()
    audio_path = tmp.name
    print("Извлекаю аудио из видео")

    cmd_list = ["ffmpeg", 
                "-i", 
                video_path, 
                "-vn", 
                "-acodec", 
                "libmp3lame",    
                "-ab", 
                "64k", 
                "-y", 
                audio_path]
    subprocess.run(cmd_list, check=True, capture_output=True)

    return audio_path


def transcribe_audio(audio_path: str) -> str:
    """транскрибирует аудио в текст через whisper"""
    
    if not WHISPER_OK:
        raise RuntimeError("whisper не установлен")
    
    model = whisper.load_model("medium")
    print("начало транскрипции")

    result = model.transcribe(audio_path, language="ru", fp16=False)
    result_text = result["text"].strip()

    return result_text


def split_into_chunks(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Разбивает текст на чанки с перекрытием"""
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


def convert_video(video_path: str, articles_dir: str) -> List[str]:
    """Конвертирует одно видео в JSON-чанки. Возвращает список созданных файлов."""

    video_name = os.path.splitext(os.path.basename(video_path))[0]

    print(f"\n🎬 Конвертация видео: {video_name}")
    audio_path = _extract_audio(video_path)
    full_text = transcribe_audio(audio_path)
    print(f"Транскрипция готова: {len(full_text)} символов")

    if len(full_text) < 200:
        print("Слишком мало текста. Пропускаем")
        return []
    
    chunks = split_into_chunks(full_text, CHUNK_SIZE, CHUNK_OVERLAP)
    print(f"Разбито на {len(chunks)} чанков")

    created_files = []
    for i, chunk_text in enumerate(chunks, 1):
        art_id = _chunk_id(video_name, i)
        payload: Dict[str, Any] = {
            "art_id": art_id,
            "title": f"{video_name} (часть {i}/{len(chunks)})",
            "url": f"file://{os.path.abspath(video_path)}#chunk={i}",
            "content": chunk_text,
            "summary": chunk_text[:500],
            "source": f"video:{video_name}",
            "tags": ["video", "transcription"],
            "published": "", 
            "scraped_at": datetime.now(timezone.utc).isoformat(), 
        }

        filepath = os.path.join(articles_dir, f"{art_id}.json")
        with open(filepath, 'w', encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        created_files.append(filepath)
        print(f"  💾 Чанк {i}/{len(chunks)} → {filepath}")
    
    return created_files


def convert_all_videos(books_dir: str = BOOKS_DIR) -> Dict[str, List[str]]:
    """Сканирует books/, конвертирует все видео в JSON-чанки.
    Returns:
        dict {video_name: [list_of_json_files]}
    """
    articles_dir = os.path.join(books_dir, "articles")
    os.makedirs(articles_dir, exist_ok=True)

    video_exts = (".mp4", ".mkv", ".webm", ".avi", ".mov")
    video_files = [
        os.path.join(books_dir, f)
        for f in sorted(os.listdir(books_dir))
        if f.lower().endswith(video_exts)
    ]

    if not video_files:
        print("Видео не найдены в books")
        return {}
    
    results: Dict[str, List[str]] = {}
    for video_path in video_files:
        video_name = os.path.basename(video_path)

        try:
            files = convert_video(video_path, articles_dir)
            results[video_name] = files
        except Exception as e:
            print(f"❌ Ошибка конвертации {video_name}: {e}")
            results[video_name] = []

    return results

