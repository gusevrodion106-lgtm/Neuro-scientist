# Neuro-Trainee

Система алгоритмической торговли на основе графа знаний (Neo4j) и ансамбля LLM.

## Архитектура

```
neuro-trainee/
├── core/               # Общие модули
│   ├── config.py       # Конфигурация
│   ├── neo4j_client.py # Клиент Neo4j
│   ├── llm_ensemble.py # Ансамбль LLM (OpenRouter)
│   └── ontology.py     # Управление онтологией связей
├── skills/             # Скиллы (чистые функции run(neo4j, …))
│   ├── common.py       # Общие помощники скиллов
│   ├── hypothesizer.py # Гипотезёр
│   ├── regime_classifier.py # Режимщик
│   ├── analyst.py      # Аналитик
│   ├── ensemble_designer.py # Ансамблер
│   ├── coder.py        # Кодер
│   └── risk_manager.py # Рисколог
├── librarian/          # Библиотекарь (загрузка знаний в граф)
│   ├── ingest.py       # Извлечение сущностей из JSON → Neo4j
│   ├── parser/         # Парсер статей с сайтов + конвертер PDF 
│                         + конвертер видео
├── main.py             # CLI-оркестратор
├── tests/              # Тесты
└── examples/           # Примеры данных
```

## Скиллы

| Скилл | Автономность | Описание |
|-------|-------------|----------|
| **Гипотезёр** | Активный | Генерация торговых гипотез на основе графа |
| **Режимщик** | Автономный | Классификация рыночного режима |
| **Аналитик** | Пассивный | Поиск корреляций, feature engineering |
| **Ансамблер** | Активный | Построение ансамблей моделей |
| **Кодер** | Пассивный | Генерация кода торгового бота |
| **Рисколог** | Автономный | Оценка и контроль рисков портфеля |

## Запуск

### Требования
- Python 3.11+
- Neo4j (локально или удалённо)
- OpenRouter API ключ
- ffmpeg (для convert-video)

### Установка
```bash
pip install -r requirements.txt  # или используйте .venv
```

### Переменные окружения (.env)
```
OPENROUTER_API_KEY=sk-or-v1-...
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASS=password123
```

### CLI

```bash
# Мульти-агент (3 LLM + контроллер)
python main.py agent --query "стратегия на RSI и объём для боковика" -o result.json

# Гипотезёр
python main.py hypothesizer --query "стратегия на RSI и объём для боковика" -o result.json

# Режимщик
python main.py regime --asset BTC/USDT --data-file examples/ohlcv.json

# Аналитик
python main.py analyst --asset BTC/USDT --data-file examples/ohlcv.json

# Ансамблер
python main.py ensemble --strategies-file examples/strategies.json

# Кодер
python main.py coder --hypothesis-file examples/hypothesis.json

# Рисколог
python main.py risk --portfolio-file examples/portfolio.json
```

### Загрузка знаний (Библиотекарь)
```bash
python main.py convert-pdf   # PDF → JSON-чанки в books/articles/
python main.py convert-video   # Видео → JSON-чанки в books/articles/ (требует ffmpeg)
python main.py parse --run   # Статьи с сайтов → JSON в books/articles/
python librarian/ingest.py   # JSON → сущности/связи в Neo4j
```

### Дополнительно для видео
Для конвертации видео в текст нужен ffmpeg:
- Windows: `winget install "FFmpeg (Essentials Build)"`
- Linux: `sudo apt install ffmpeg`
- macOS: `brew install ffmpeg`


## Тесты

```bash
python tests/test_skills.py
python test_ensemble.py
```

## Принципы работы

1. **Ансамбль LLM** — каждый скилл отправляет запрос в 3 модели (Llama 3.1, Gemini, DeepSeek) через OpenRouter.
2. **Majority voting** — результаты сравниваются, принимаются только согласованные ответы (≥2/3).
3. **Граф знаний** — Neo4j хранит сущности, связи, кейсы, метрики. Каждый скилл читает и пишет в граф.
4. **Онтология связей** — `relation_ontology.json` контролирует канонические типы связей.
