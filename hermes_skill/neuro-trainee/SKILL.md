---
name: neuro-trainee
description: "Algorithmic trading via LLM ensemble and knowledge graph."
version: 1.1.0
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [trading, crypto, ai]
    related_skills: []
---

# Neuro-Trainee

## Overview

Neuro-trainee — система алгоритмической торговли с оркестратором Hermes:
граф знаний (Neo4j) + ансамбль LLM. Для запросов про трейдинг/крипто вызови
CLI-мост `hermes_bridge.py`.

## Usage

Замени `<PROJECT_DIR>` на абсолютный путь к проекту neuro-trainee.

Linux / macOS:

```bash
cd <PROJECT_DIR> && source .venv/bin/activate && python hermes_bridge.py --query "YOUR QUERY"
```

Windows (PowerShell):

```powershell
cd <PROJECT_DIR>; .\.venv\Scripts\Activate.ps1; python hermes_bridge.py --query "YOUR QUERY"
```

Полезные флаги: `--ensemble` (ансамблевый анализ), `--json` (сырой JSON),
`--max-steps N` (ограничить шаги ReAct-цикла; меньше = быстрее/дешевле).

## Skills

- hypothesizer — генерация торговых гипотез
- regime_classifier — классификация рыночного режима
- analyst — анализ актива, корреляции, признаки
- ensemble_designer — построение ансамбля стратегий
- coder — генерация кода торгового бота
- risk_manager — оценка рисков портфеля

## Troubleshooting

### 402 — Insufficient Credits (основная причина)

```
Error code: 402 — This request requires more credits, or fewer max_tokens.
```

Закончились кредиты на OpenRouter/MiniMax. Пополнить:
https://openrouter.ai/settings/credits — либо уменьшить `MAX_TOKENS` в `.env`.

### Neo4j schema warnings (не критично)

Предупреждения `UNRECOGNIZED: missing label/property` означают лишь, что в графе
нет ожидаемых меток. Это не ошибка: Hermes продолжает работу через LLM, используя
граф по мере наличия данных.

### Зависание / таймаут

`hermes_bridge.py` может зависать при 120+ секундах даже с `--max-steps 1`
из-за медленного старта Hermes-оркестратора или 402/low-token ошибок на MiniMax.

**Три эскалации (в порядке приоритета):**

1. **Быстрый режим** — ограничить ReAct-шаги:
   ```bash
   python hermes_bridge.py --query "YOUR QUERY" --max-steps 1
   ```
   Работает если LLM-вызов быстрый, но Neo4j или оркестратор тупят.

2. **Прямой вызов скилла** — если bridge всё ещё висит, вызвать навык
   напрямую из Python (минуя Hermes-оркестратор):
   ```bash
   cd <PROJECT_DIR> && source .venv/bin/activate && python -c "
   from skills.hypothesizer import run
   from core.neo4j_client import Neo4jClient
   neo4j = Neo4jClient()
   result = run(neo4j, 'BTC/USDT RSI объем', indicators=['RSI', 'volume'])
   import json; print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
   "
   ```
   Аналогично для других навыков: `from skills.<name> import run`.

3. **Минимальный timeout** — жёсткий лимит 30с + pipe output:
   ```bash
   timeout 30 python hermes_bridge.py --query "YOUR QUERY" --max-steps 1 --json 2>&1 | tail -30
   ```

**Известные причины зависаний:**
- MiniMax 402 / max_tokens слишком большой → reduce `MAX_TOKENS` in `.env`
- Neo4j запрошены отсутствующие метки → UNRECOGNIZED warnings, не критично
- ReAct-цикл с >1 шага требует несколько LLM-вызовов → растёт latency

Стек: Hermes orchestrator → Neo4j knowledge graph → LLM ensemble.
Любой компонент недоступен — система переходит на fallback.
