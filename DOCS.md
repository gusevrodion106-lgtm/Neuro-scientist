# Neuro-Trainee — Полная документация

Система алгоритмической торговли на основе **графа знаний (Neo4j)** и **ансамбля LLM**,
с главным оркестратором **Hermes**. Код написан в функциональном стиле: бизнес-логика —
чистые функции, ресурсы (подключение к графу, LLM-клиенты) — управляемые объекты-записи.

> Главный сценарий: запрос про трейдинг проходит через оркестратор Hermes, который
> при необходимости обращается к графу знаний и вызывает скиллы, и возвращает связный ответ.

---

## Содержание

1. [Быстрый старт](#быстрый-старт)
2. [Архитектура](#архитектура)
3. [Поток данных](#поток-данных)
4. [Модули ядра (`core/`)](#модули-ядра-core)
5. [Скиллы (`skills/`)](#скиллы-skills)
6. [Инструменты базы знаний](#инструменты-базы-знаний)
7. [Точки входа](#точки-входа)
8. [Интеграция с Hermes Agent](#интеграция-с-hermes-agent)
9. [Библиотекарь: загрузка знаний](#библиотекарь-загрузка-знаний)
10. [Конфигурация](#конфигурация)
11. [Граф знаний: схема](#граф-знаний-схема)
12. [Тестирование и разработка](#тестирование-и-разработка)
13. [Как добавить новый скилл](#как-добавить-новый-скилл)
14. [Диагностика](#диагностика)

---

## Быстрый старт

### Требования
- Python ≥ 3.11
- Neo4j (локально или удалённо) — опционально, система работает и без графа
- Ключ API: OpenRouter и/или MiniMax

### Установка

```bash
cd <PROJECT_DIR>
python -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Переменные окружения (`.env`)

```ini
# LLM (одно из двух или оба)
OPENROUTER_API_KEY=sk-or-v1-...
MINIMAX_API_KEY=...
MINIMAX_BASE_URL=https://api.minimax.io/v1
MINIMAX_MODEL=MiniMax-M2.7

# Ансамбль (JSON-список моделей). Одна модель — тоже валидно.
USE_ENSEMBLE=false
ENSEMBLE_MODELS=["MiniMax-M2.7"]

# Hermes (по умолчанию наследует настройки MiniMax)
HERMES_MODEL=MiniMax-M2.7

# Neo4j (опционально)
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASS=password123

# Язык графа знаний (ru | en) — влияет на онтологию связей
KG_LANGUAGE=ru
```

### Первый запрос

```bash
python hermes_bridge.py --query "стратегия на RSI и объём для боковика"
# или напрямую через оркестратор
python main.py hermes --query "стратегия на RSI для боковика"
```

---

## Архитектура

```
┌──────────────────────────────────────────────────────────────────┐
│                      Точки входа                                   │
│  hermes_bridge.py · main.py · api/main.py · chat.py                │
└───────────────┬──────────────────────────────────────────────────┘
                │
        ┌───────▼─────────┐        ┌──────────────────────────────┐
        │  core/hermes.py │◄──────►│  core/agent.py (run_agent)   │
        │  оркестратор    │        │  ReAct-цикл одной модели     │
        └───┬──────┬──────┘        └──────────────────────────────┘
            │      │
   ┌────────▼──┐ ┌─▼───────────────┐ ┌──────────────────────────┐
   │ core/kb.py│ │ skills_registry │ │ core/controller.py       │
   │ контекст  │ │ скиллы + KB-инс.│ │ синтез ответов агентов   │
   └────┬──────┘ └─┬───────────────┘ └──────────────────────────┘
        │          │
   ┌────▼──────────▼──────┐   ┌─────────────────────────────────┐
   │ core/neo4j_client.py │   │ core/llm.py — единый LLM-слой   │
   │ граф знаний (ресурс) │   │ клиенты · вызовы · ансамбль ·   │
   └──────────────────────┘   │ разбор JSON                     │
                              └─────────────────────────────────┘
        ┌──────────────────────────────────────────────┐
        │ skills/ — чистые функции run(neo4j, …)        │
        │ hypothesizer · regime_classifier · analyst ·  │
        │ ensemble_designer · coder · risk_manager      │
        └──────────────────────────────────────────────┘
```

### Принципы

1. **Функциональное ядро.** Скиллы, оркестратор, агент, контроллер — функции без
   внутреннего изменяемого состояния. Состояние (история ReAct-цикла, trace)
   создаётся и живёт внутри одного вызова.
2. **Ресурсы — явно.** Подключение к Neo4j и LLM-клиент передаются аргументами,
   а не прячутся в глобалах. У оркестратора это запись `HermesContext`.
3. **Один вызов ансамбля → один разбор.** Каждый скилл делает ровно один заход в
   ансамбль ([`ensemble_structured`](core/llm.py)) и один разбор JSON.
4. **Деградация без падений.** Нет графа — Hermes отвечает через LLM. Нет
   структурированного ответа — отдаётся текстовый fallback. Сбой одной модели не
   роняет ансамбль.

---

## Поток данных

Запрос пользователя через оркестратор (`core/hermes.py:run`):

```
1. fetch_kb_context(neo4j, query)         → текстовый контекст из графа
2. SYSTEM_PROMPT(skills, kb_context)      → системный промпт со списком инструментов
3. ReAct-цикл (до max_steps):
   ├─ call_hermes(ctx, messages)          → ответ модели (строго JSON)
   ├─ extract_json(raw)                   → {thought, tool_calls, final_answer}
   ├─ если есть final_answer и нет tool_calls → ВОЗВРАТ
   └─ иначе _execute_tools(ctx, tool_calls):
        ├─ kb_* / article_search → execute_kb_tool(...)
        ├─ ensemble_think        → _run_ensemble_agents(...)
        └─ скилл                 → execute_skill(name, params, neo4j)
      результаты добавляются в follow-up сообщение, цикл продолжается
4. _build_result(answer, trace, history, status)
```

Ансамблевый режим (`synthesize_with_ensemble`): параллельно запускает агентов
(по модели на агента, общее подключение к графу), затем Hermes синтезирует консенсус.

---

## Модули ядра (`core/`)

| Файл | Назначение | Ключевое API |
|------|-----------|--------------|
| [`config.py`](core/config.py) | Загрузка `.env`, константы, пути | переменные модуля |
| [`llm.py`](core/llm.py) | Единый LLM-слой | `client_for`, `chat`, `complete`, `ensemble_complete`, `consensus_text`, `extract_json`, `ensemble_structured` |
| [`kb.py`](core/kb.py) | Контекст из графа для промптов | `fetch_kb_context(neo4j, query, limit)` |
| [`neo4j_client.py`](core/neo4j_client.py) | Обёртка над драйвером Neo4j (ресурс) | `Neo4jClient.run`, `get_*` запросы |
| [`skills_registry.py`](core/skills_registry.py) | Описания инструментов + их вызов | `get_skills_prompt`, `execute_skill`, `execute_kb_tool` |
| [`agent.py`](core/agent.py) | ReAct-агент одной модели | `run_agent(model_id, query, neo4j, max_steps)` |
| [`controller.py`](core/controller.py) | Синтез ответов нескольких агентов | `run_controller(query, agent_results, model_id)` |
| [`hermes.py`](core/hermes.py) | Главный оркестратор | `hermes_session`, `create_context`, `run`, `synthesize_with_ensemble`, `generate_hypothesis`, `call_hermes` |
| [`llm_ensemble.py`](core/llm_ensemble.py) | Majority-voting для ingestion (граф) | `call_ensemble`, `parse_json`, `ensemble_vote` |
| [`ontology.py`](core/ontology.py) | Онтология типов связей | `load_relation_ontology`, `normalize_relation` |

### `core/llm.py` — единый LLM-слой

Вся работа с моделями централизована здесь. Маршрутизация клиента по имени модели:
`hermes` → Hermes-эндпоинт, `minimax` → MiniMax, иначе OpenRouter.

```python
from core.llm import ensemble_structured

result = ensemble_structured(prompt, required_key="hypotheses",
                             temperature=0.3, max_tokens=4000)
# result = {"data": {...}, "best_answer": "...", "agreement_level": 0.67, "models_used": 2}
```

`extract_json` устойчив к reasoning-блокам (`<think>…</think>`), markdown-ограждениям
(```` ```json ````) и висячим запятым; при `required_key` ищет объект с нужным ключом.

### `core/hermes.py` — оркестратор

`HermesContext` — запись с ресурсами (`neo4j`, `client`, `ensemble_models`).
Создавайте через контекст-менеджер, чтобы подключение к графу закрылось гарантированно:

```python
from core.hermes import hermes_session, run, synthesize_with_ensemble, generate_hypothesis

with hermes_session() as ctx:
    answer   = run(ctx, "стратегия на RSI для боковика", max_steps=2)
    ensemble = synthesize_with_ensemble(ctx, "сравни momentum и mean-reversion")
    hypos    = generate_hypothesis(ctx, "BTC боковик", indicators=["RSI", "OBV"])
```

Формат результата `run` / `synthesize_with_ensemble`:

```jsonc
{
  "final_answer": "…",
  "confidence": 0.85,
  "status": "ok",              // ok | partial | fallback | max_steps | error
  "trace": [ … ],              // пошаговый журнал рассуждений
  "tool_calls_history": [ … ], // какие инструменты вызваны, с какими параметрами
  "orchestrator": "hermes"
}
```

---

## Скиллы (`skills/`)

Каждый скилл — модуль с чистой функцией `run(neo4j, **params) -> dict`. Реестр
[`skills.SKILLS`](skills/__init__.py) сопоставляет имя → функцию.

| Скилл | Автономность | Функция | Назначение |
|-------|--------------|---------|------------|
| **hypothesizer** | active | `run(neo4j, query, indicators, regime_hint)` | Генерация 3–5 торговых гипотез на основе графа |
| **regime_classifier** | autonomous | `run(neo4j, market_data, current_strategy, asset)` | Классификация рыночного режима, подбор стратегий |
| **analyst** | passive | `run(neo4j, asset, data)` | Статистика, корреляции, feature engineering |
| **ensemble_designer** | active | `run(neo4j, strategies, regime_hint)` | Схема ансамбля стратегий под режим |
| **coder** | passive | `run(neo4j, hypothesis, backtest, exchange)` | Генерация кода торгового бота |
| **risk_manager** | autonomous | `run(neo4j, portfolio, market_data)` | VaR, корреляции ботов, рекомендации по риску |

### Чистые функции (без сети — тестируемы напрямую)

| Модуль | Чистые функции |
|--------|----------------|
| `skills/analyst.py` | `basic_stats(ohlcv)`, `pearson(a, b)` |
| `skills/risk_manager.py` | `historical_var(returns, confidence)`, `portfolio_correlations(bots)` |
| `skills/coder.py` | `generate_stub_files(hypothesis, backtest, exchange)` |
| `skills/common.py` | `extract_indicators(query)`, `graph_context_text(rows)`, `unique_by(rows, key)` |

### Вызов скилла

```python
from core.skills_registry import execute_skill

# Откроет своё подключение к Neo4j и закроет его:
result = execute_skill("hypothesizer", {"query": "RSI боковик", "regime_hint": "sideways"})

# Или с переиспользованием существующего подключения:
result = execute_skill("analyst", {"asset": "BTC/USDT", "data": data}, neo4j=client)
```

---

## Инструменты базы знаний

Вызываются оркестратором/агентами через `execute_kb_tool(name, params, neo4j)`:

| Инструмент | Параметры | Что делает |
|-----------|-----------|------------|
| `kb_lookup` | `keywords`, `limit` | Поиск сущностей по ключевым словам |
| `kb_related` | `entity_name`, `entity_type?`, `limit` | Соседи ноды в графе и типы связей |
| `kb_cypher` | `query` | **Read-only** Cypher (запрещены CREATE/DELETE/SET/MERGE/REMOVE/DROP/CALL) |
| `article_search` | `keywords`, `limit` | Поиск статей, загруженных парсером |

> Безопасность: в `kb_related` метка (`entity_type`) санитизируется до `[A-Za-z0-9_]`,
> что исключает Cypher-инъекцию через имя типа; `kb_cypher` блокирует операции записи.

---

## Точки входа

### CLI — `main.py`

```bash
python main.py agent        --query "…" [--models m1,m2] [-o out.json]
python main.py hypothesizer --query "…" [--indicators RSI,OBV] [--regime sideways]
python main.py regime       --asset BTC/USDT --data-file market.json
python main.py analyst      --asset BTC/USDT --data-file ohlcv.json
python main.py ensemble     --strategies-file s.json
python main.py coder        --hypothesis-file h.json [--backtest-file b.json]
python main.py risk         --portfolio-file p.json
python main.py hermes       --query "…" [--ensemble | --hypothesis]
python main.py parse        --run | --list-sites | --add-site NAME --url URL
python main.py convert-pdf
python main.py chat
```

- `agent` — несколько моделей-агентов параллельно + контроллер-синтезатор.
- `hermes` — главный оркестратор (по умолчанию ReAct; `--ensemble` или `--hypothesis`).

### HTTP API — `api/main.py`

```bash
python api/main.py    # uvicorn на http://localhost:8000
```

| Метод | Путь | Тело / параметры |
|-------|------|------------------|
| GET | `/status` | — |
| POST | `/query` | `{query, max_steps?, use_ensemble?}` |
| POST | `/hypothesis` | `{query, indicators?, regime_hint?}` |
| POST | `/ensemble` | `{query}` |
| POST | `/skills/{name}` | `{params: {...}}` |
| GET | `/skills` | — |
| GET | `/articles` | `?limit&source&search` |
| POST | `/parse` | — (фоновый парсинг) |
| GET/POST/DELETE | `/sites` | управление источниками парсера |

### CLI-мост — `hermes_bridge.py`

Адаптер для Hermes Agent: красивый текстовый вывод (или `--json`).

```bash
python hermes_bridge.py --query "…" [--ensemble] [--max-steps N] [--json]
```

### Интерактивный чат — `chat.py`

TUI-чат с оркестратором: команды `/help`, `/status`, `/compress`, `/clear`, `/exit`.

---

## Интеграция с Hermes Agent

Подробности — в [HERMES_INTEGRATION.md](HERMES_INTEGRATION.md). Кратко:

1. Установить skill:
   ```bash
   mkdir -p ~/.hermes/skills/trading/neuro-trainee
   cp hermes_skill/neuro-trainee/SKILL.md ~/.hermes/skills/trading/neuro-trainee/
   hermes skills reload
   ```
   либо добавить `hermes_skill/` как `external_dirs` в `~/.hermes/config.yaml`.
2. Hermes Agent читает [`SKILL.md`](hermes_skill/neuro-trainee/SKILL.md) и для запросов про
   трейдинг вызывает через terminal-tool:
   ```bash
   cd <PROJECT_DIR> && source .venv/bin/activate && python hermes_bridge.py --query "ЗАПРОС"
   ```
3. `hermes_bridge.py` открывает `hermes_session()` и возвращает ответ в stdout.

Замените `<PROJECT_DIR>` на абсолютный путь к проекту (в `SKILL.md` он вынесен в плейсхолдер).

---

## Библиотекарь: загрузка знаний

`librarian/` наполняет граф знаний (единственная часть, пишущая в Neo4j).

```bash
python main.py convert-pdf      # PDF из books/ → JSON-чанки в books/articles/
python main.py parse --run      # статьи с сайтов (RSS/HTML) → JSON-чанки
python librarian/ingest.py      # JSON-чанки → сущности и связи в Neo4j
```

- `librarian/ingest.py` — извлекает сущности/связи ансамблем LLM с **majority voting**
  ([`core/llm_ensemble.py`](core/llm_ensemble.py)) и пишет консенсус в граф.
- `librarian/parser/` — `feed_manager` (источники), `article_parser` (сбор + суммаризация),
  `pdf_converter` (PDF→чанки), `scheduler` (фоновый парсинг через APScheduler).
- Онтология связей: `relation_ontology_ru.json` / `relation_ontology_en.json`
  (выбор по `KG_LANGUAGE`).

---

## Конфигурация

Всё читается из `.env` в [`core/config.py`](core/config.py).

| Переменная | По умолчанию | Назначение |
|-----------|--------------|-----------|
| `OPENROUTER_API_KEY` | `""` | Ключ OpenRouter |
| `MINIMAX_API_KEY` / `MINIMAX_BASE_URL` / `MINIMAX_MODEL` | — / `api.minimax.io/v1` / `MiniMax-M2.7` | MiniMax |
| `HERMES_API_KEY` / `HERMES_BASE_URL` / `HERMES_MODEL` | наследуют MiniMax | Модель оркестратора |
| `USE_ENSEMBLE` | `true` | Режим ансамбля |
| `ENSEMBLE_MODELS` | `["MiniMax-M2.7"]` | JSON-список моделей (одна — тоже ок) |
| `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASS` | `bolt://localhost:7687` / `neo4j` / `password123` | Граф |
| `KG_LANGUAGE` | `ru` | Язык онтологии связей |
| `PARSER_INTERVAL_HOURS` | `2` | Период автопарсинга |

Константы (в коде): `REQUEST_TIMEOUT=30`, `REQUEST_DELAY=1.5`, `CHUNK_SIZE=3000`.

---

## Граф знаний: схема

Типичные метки нод: `Strategy`, `Indicator`, `Regime`, `Case`, `Asset`, `Exchange`,
`Fee`, `Library`, `Limit`, `Model`, `BlackSwan`, `Article`, `Concept`, `Portfolio`.
Связи могут быть на русском (онтология `ru`): `ХАРАКТЕРИЗУЕТ`, `ИСПОЛЬЗУЕТСЯ_В`,
`ВЛИЯЕТ_НА`, `РАБОТАЕТ_В` и т.д.

Готовые запросы в [`Neo4jClient`](core/neo4j_client.py): `get_related_strategies`,
`get_strategies_by_regime`, `get_regime_features`, `get_historical_cases`,
`get_exchange_fees`, `get_correlation`, `get_black_swan_events`, `add_hypothesis`,
`add_backtest_result`, `add_case`.

> Если граф пуст или метки не совпадают — это не ошибка: оркестратор продолжает работу
> через LLM, используя граф по мере наличия данных.

---

## Тестирование и разработка

```bash
python tests/test_skills.py     # чистые функции скиллов (без сети)
python test_ensemble.py         # majority voting (ingestion)
```

`tests/test_skills.py` проверяет именно чистые функции (`basic_stats`, `pearson`,
`historical_var`, `portfolio_correlations`, `generate_stub_files`,
helpers `ensemble_designer`) — сеть и Neo4j не требуются.

Полезно при разработке:
```bash
python -m py_compile core/*.py skills/*.py main.py    # быстрая проверка синтаксиса
```

> На Windows-консоли при печати юникода используйте `PYTHONUTF8=1`.

---

## Как добавить новый скилл

1. Создайте `skills/<name>.py` с `NAME = "<name>"` и функцией:
   ```python
   from core.llm import ensemble_structured
   from core.neo4j_client import Neo4jClient

   NAME = "my_skill"

   def run(neo4j: Neo4jClient, **params) -> dict:
       prompt = _build_prompt(neo4j, **params)
       result = ensemble_structured(prompt, required_key="result")
       return {"status": "ok", **result["data"], "models_used": result["models_used"]}
   ```
2. Зарегистрируйте в [`skills/__init__.py`](skills/__init__.py): `my_skill.NAME: my_skill.run`.
3. Добавьте описание в `SKILL_SPECS` в [`core/skills_registry.py`](core/skills_registry.py),
   чтобы оркестратор знал об инструменте.
4. (Опц.) команда в `main.py` и/или эндпоинт в `api/main.py`.

Чистые вычисления держите отдельными функциями модуля — их легко покрыть тестами.

---

## Диагностика

| Симптом | Причина | Решение |
|---------|---------|---------|
| `402 Insufficient Credits` | Кончились кредиты LLM | Пополнить OpenRouter/MiniMax или снизить `max_tokens` |
| `UNRECOGNIZED: missing label/property` | В графе нет ожидаемых меток | Не критично — LLM работает без графа; наполнить через `ingest.py` |
| Зависание `hermes_bridge.py` | Недоступен оркестратор/таймаут | `--max-steps 1` (быстрый fallback) |
| `partial` / `fallback` в ответе | Модель не вернула валидный JSON | Сырой текст в `final_answer`/`raw_text`; проверить промпт/модель |
| Пустой ансамбль | `ENSEMBLE_MODELS` пуст или одна модель | Указать модели в `.env` (одна модель тоже работает) |

---

*Архитектурный стиль: функциональное ядро + явные ресурсы. Точки входа стабильны;
внутренняя логика — чистые функции, один вызов ансамбля на скилл, единый LLM-слой.*
