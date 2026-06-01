# Интеграция с Hermes Agent

Проект **neuro-trainee** теперь может работать как skill внутри [Hermes Agent](https://hermes-agent.nousresearch.com/).

## Что получится

Ты открываешь Hermes Agent (тот самый CLI/TUI на скрине), пишешь запрос про трейдинг — например:

```
Сгенерируй гипотезу для BTC/USDT на боковике с RSI и объёмом
```

Hermes Agent автоматически загружает skill `neuro-trainee`, вызывает оркестратора `Hermes` (из `core/hermes.py`), тот запускает нужные скиллы (hypothesizer, analyst и др.) и возвращает итоговый ответ прямо в интерфейс Hermes Agent.

## Быстрый старт

### 1. Установи skill в Hermes Agent

```bash
# Создай директорию skill
mkdir -p ~/.hermes/skills/trading/neuro-trainee

# Скопируй SKILL.md
cp hermes_skill/neuro-trainee/SKILL.md ~/.hermes/skills/trading/neuro-trainee/

# Перезагрузи skills
hermes skills reload
```

Или добавь проект как external directory в `~/.hermes/config.yaml`:

```yaml
skills:
  external_dirs:
    - /полный/путь/к/neuro-trainee/hermes_skill
```

### 2. Проверь зависимости проекта

```bash
cd /полный/путь/к/neuro-trainee
source .venv/bin/activate
pip install -r requirements.txt
```

Убедись, что `.env` заполнен (API-ключи OpenRouter, Neo4j и т.д.).

### 3. Запусти Hermes Agent и тестируй

```bash
hermes
```

В чате набери:

```
/neuro-trainee сгенерируй торговую гипотезу для ETH
```

Или просто задай вопрос — Hermes подгрузит skill автоматически.

## Как это работает под капотом

1. **Hermes Agent** получает запрос пользователя.
2. **SKILL.md** (`hermes_skill/neuro-trainee/SKILL.md`) загружается в контекст LLM.
3. LLM видит инструкцию: для запросов про трейдинг/крипто нужно вызвать `hermes_bridge.py`.
4. **Hermes Agent** через `terminal` tool выполняет:
   ```bash
   cd neuro-trainee && python hermes_bridge.py --query "ЗАПРОС"
   ```
5. **`hermes_bridge.py`** открывает `hermes_session()` и вызывает `run()` или `synthesize_with_ensemble()` из `core/hermes.py`.
6. **Оркестратор Hermes** (функции над `HermesContext`) решает, какие скиллы вызвать (hypothesizer, analyst, kb_lookup и т.д.), выполняет ReAct-цикл.
7. Результат возвращается в stdout, Hermes Agent показывает его пользователю.

## Альтернатива: через API

Если хочешь использовать HTTP вместо CLI-bridge:

```bash
# Запусти сервер neuro-trainee
python api/main.py
```

В `SKILL.md` уже описаны endpoints. Hermes Agent может делать `curl` к `http://localhost:8000/query`.

## Доступные команды внутри neuro-trainee

| Команда bridge | Что делает |
|----------------|------------|
| `python hermes_bridge.py -q "..."` | Обычный запрос к оркестратору |
| `python hermes_bridge.py -q "..." --ensemble` | Ансамблевый анализ |
| `python hermes_bridge.py -q "..." --json` | Сырой JSON для скриптов |
| `python main.py hermes -q "..."` | Нативный вызов без форматирования |

## Структура интеграции

```
neuro-trainee/
├── core/hermes.py              ← оркестратор Hermes (функции + HermesContext)
├── core/skills_registry.py     ← Реестр скиллов
├── api/main.py                 ← FastAPI (альтернативный вход)
├── hermes_bridge.py            ← CLI-адаптер для Hermes Agent
├── hermes_skill/
│   ├── neuro-trainee/SKILL.md  ← Skill для Hermes Agent LLM
│   └── README.md               ← Инструкция по установке skill
└── HERMES_INTEGRATION.md       ← Этот файл
```

## Требования

- Hermes Agent >= 2026.3
- Python >= 3.11
- Зависимости из `requirements.txt`
- `.env` с `OPENROUTER_API_KEY` (или `HERMES_API_KEY`)
- Neo4j (опционально, для базы знаний)
