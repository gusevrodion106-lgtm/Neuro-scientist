#!/usr/bin/env python3
"""Hermes Bridge — CLI-адаптер для интеграции neuro-trainee с Hermes Agent.

Запуск из Hermes Agent (terminal tool):
    python /path/to/neuro-trainee/hermes_bridge.py --query "стратегия на RSI для боковика"

Вывод: чистый текст (не JSON), который Hermes Agent покажет пользователю.
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

# Убедимся, что корень проекта в PYTHONPATH
PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.hermes import hermes_session, run, synthesize_with_ensemble


def run_query(query: str, use_ensemble: bool = False, max_steps: int = 2) -> str:
    """Выполняет запрос через оркестратор Hermes и форматирует результат."""
    try:
        with hermes_session() as ctx:
            result = (
                synthesize_with_ensemble(ctx, query)
                if use_ensemble
                else run(ctx, query, max_steps=max_steps)
            )
    except Exception as e:
        return f"❌ Ошибка оркестратора: {e}"

    lines: list[str] = []

    # Заголовок
    lines.append("═" * 60)
    lines.append("🧠 Neuro-Trainee — Ответ Hermes-оркестратора")
    lines.append("═" * 60)
    lines.append("")

    # Инструменты
    tool_history = result.get("tool_calls_history", [])
    if tool_history:
        lines.append("🔧 Вызванные инструменты:")
        for th in tool_history:
            name = th.get("tool", "unknown")
            params = th.get("params", {})
            err = th.get("error")
            params_str = json.dumps(params, ensure_ascii=False, default=str)
            if len(params_str) > 120:
                params_str = params_str[:117] + "..."
            lines.append(f"   • {name}({params_str})")
            if err:
                lines.append(f"     ⚠️  Ошибка: {err}")
        lines.append("")

    # Ответ
    final = result.get("final_answer", "(пустой ответ)")
    lines.append("📋 Итоговый ответ:")
    lines.append("─" * 60)
    for paragraph in str(final).splitlines():
        lines.extend(textwrap.wrap(paragraph, width=78) or [""])
    lines.append("─" * 60)

    # Метрики
    status = result.get("status", "ok")
    confidence = result.get("confidence")
    if confidence is not None:
        lines.append(f"\n📊 Статус: {status} | Уверенность: {confidence:.2f}")
    else:
        lines.append(f"\n📊 Статус: {status}")

    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Hermes Bridge для neuro-trainee")
    parser.add_argument("--query", "-q", required=True, help="Запрос пользователя")
    parser.add_argument("--ensemble", "-e", action="store_true", help="Режим ансамбля")
    parser.add_argument("--max-steps", type=int, default=2, help="Макс. шагов ReAct")
    parser.add_argument("--json", action="store_true", help="Вывести сырой JSON")
    args = parser.parse_args()

    if args.json:
        # Режим машинного вывода (для скриптов)
        try:
            with hermes_session() as ctx:
                result = (
                    synthesize_with_ensemble(ctx, args.query)
                    if args.ensemble
                    else run(ctx, args.query, max_steps=args.max_steps)
                )
            print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        except Exception as e:
            print(json.dumps({"error": str(e)}, ensure_ascii=False))
        return

    # Человекочитаемый вывод для Hermes Agent
    print(run_query(args.query, use_ensemble=args.ensemble, max_steps=args.max_steps))


if __name__ == "__main__":
    main()
