# Hermes Agent × Neuro-Trainee Integration

Этот каталог содержит **skill** для [Hermes Agent](https://hermes-agent.nousresearch.com/), позволяющий управлять системой neuro-trainee прямо из интерфейса Hermes.

## Что умеет

- Генерация торговых гипотез через LLM-оркестратор
- Бэктест стратегий
- Классификация рыночных режимов
- Анализ активов и рисков
- Поиск по базе знаний (Neo4j) и свежим статьям

## Установка

### 1. Скопируй skill

```bash
mkdir -p ~/.hermes/skills/trading/neuro-trainee
cp hermes_skill/neuro-trainee/SKILL.md ~/.hermes/skills/trading/neuro-trainee/
```

Или добавь весь проект как external directory в `~/.hermes/config.yaml`:

```yaml
skills:
  external_dirs:
    - /полный/путь/к/neuro-trainee/hermes_skill
```

### 2. Перезагрузи skills

```bash
hermes skills reload
```

### 3. Проверь

В интерфейсе Hermes Agent набери:

```
/neuro-trainee помоги сгенерировать гипотезу для BTC на боковике
```

Или просто задай вопрос про трейдинг — Hermes автоматически подгрузит skill и вызовет neuro-trainee.

## Запуск API (опционально)

Если хочешь использовать HTTP-интерфейс вместо CLI:

```bash
cd /полный/путь/к/neuro-trainee
source .venv/bin/activate
python api/main.py
```

Сервер поднимется на `http://localhost:8000`.

## Структура

```
hermes_skill/
├── neuro-trainee/
│   └── SKILL.md          # Инструкции для Hermes Agent LLM
└── README.md             # Этот файл
```

## Требования

- Hermes Agent >= 2026.3
- Python >= 3.11
- Активированное виртуальное окружение neuro-trainee с установленными зависимостями (`pip install -r requirements.txt`)
- Запущенный Neo4j (опционально, для базы знаний)
- Прописанные API-ключи в `.env`
