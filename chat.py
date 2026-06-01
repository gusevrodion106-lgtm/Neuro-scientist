"""Интерактивный CLI-чат для Hermes Agent.

Запуск:
    python chat.py
    python -m chat
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from typing import Any, Dict, List, Optional

from core.config import HERMES_MODEL
from core.hermes import (
    HermesContext,
    create_context,
    close_context,
    run as hermes_run,
    synthesize_with_ensemble,
    call_hermes,
)


# ---------------------------------------------------------------------------
# Styling helpers
# ---------------------------------------------------------------------------

class _Style:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    YELLOW = "\033[33m"
    CYAN = "\033[36m"
    GREEN = "\033[32m"
    RED = "\033[31m"
    MAGENTA = "\033[35m"
    WHITE = "\033[37m"
    GRAY = "\033[90m"
    BG_YELLOW = "\033[43m"
    BG_BLACK = "\033[40m"


def _clear():
    print("\033[2J\033[H", end="")


def _term_width() -> int:
    return shutil.get_terminal_size().columns or 80


def _banner():
    w = _term_width()
    line = "─" * w
    print(f"{_Style.GRAY}{line}{_Style.RESET}")
    print(
        f"{_Style.YELLOW}{_Style.BOLD}⚠  Nous Research Hermes 3 & 4 models are NOT agentic and are not designed for use with Hermes Agent.{_Style.RESET}"
    )
    print(
        f"{_Style.GRAY}   They lack tool-calling capabilities required for agent workflows. Consider using an agentic model (Claude, GPT, Gemini, DeepSeek, etc.).{_Style.RESET}"
    )
    print(
        f"{_Style.GRAY}   Switch with: {_Style.CYAN}/model sonnet{_Style.GRAY} or {_Style.CYAN}/model gpt5{_Style.RESET}"
    )
    print()
    print(f"{_Style.GREEN}{_Style.BOLD}Welcome to Hermes Agent!{_Style.RESET} Type your message or {_Style.CYAN}/help{_Style.RESET} for commands.")
    print(
        f"{_Style.YELLOW}✦ Tip:{_Style.RESET} {_Style.CYAN}/compress{_Style.RESET} manually compresses conversation context when things get long."
    )
    print(f"{_Style.GRAY}{line}{_Style.RESET}")


def _status_line(model: str, ctx_tokens: int, elapsed_ms: int, tool_ms: int):
    w = _term_width()
    bar_len = min(20, max(10, w // 4))
    filled = int(bar_len * 0.4)  # визуальный placeholder
    bar = "█" * filled + "░" * (bar_len - filled)
    ctx = f"{ctx_tokens}tok" if ctx_tokens else "--"
    left = f" $ {model} | ctx {ctx} | [{bar}] -- | {elapsed_ms}s | ⚙ {tool_ms}s "
    pad = w - len(left) - 1
    if pad < 0:
        pad = 0
    print(f"{_Style.YELLOW}{left}{' ' * pad}{_Style.RESET}")


def _print_response(text: str):
    print()
    for line in text.splitlines():
        print(f"  {_Style.WHITE}{line}{_Style.RESET}")
    print()


def _print_error(text: str):
    print(f"\n  {_Style.RED}{text}{_Style.RESET}\n")


def _print_info(text: str):
    print(f"  {_Style.GRAY}{text}{_Style.RESET}")


def _print_tool_call(name: str, params: Dict[str, Any]):
    print(
        f"  {_Style.DIM}► {_Style.CYAN}{name}{_Style.RESET} {_Style.DIM}{json.dumps(params, ensure_ascii=False, default=str)}{_Style.RESET}"
    )


# ---------------------------------------------------------------------------
# Context compression
# ---------------------------------------------------------------------------

def compress_history(ctx: HermesContext, history: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Сжимает историю до summary, сохраняя system и последний user."""
    if len(history) <= 3:
        return history

    # Берём всё кроме system и последнего user сообщения
    summary_text = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in history[1:-1])

    try:
        prompt = (
            "Сожми следующую историю диалога в 3–5 предложений, сохраняя ключевые факты, решения и контекст:\n\n"
            f"{summary_text}"
        )
        raw = call_hermes(ctx, [{"role": "user", "content": prompt}], temperature=0.2, max_tokens=800)
        summary = raw.strip() or "(контекст сжат)"
    except Exception as e:
        summary = f"(ошибка сжатия: {e})"

    compressed = [
        history[0],  # system
        {"role": "user", "content": f"[Сжатый контекст предыдущих сообщений]\n{summary}"},
        history[-1],  # последний user
    ]
    return compressed


# ---------------------------------------------------------------------------
# Chat loop
# ---------------------------------------------------------------------------

def run_chat():
    _clear()
    _banner()

    ctx = create_context()
    model = HERMES_MODEL
    history: List[Dict[str, str]] = []
    total_tool_ms = 0

    # system prompt в истории (опционально, для /compress)
    system_msg = (
        "Ты — Hermes, главный ИИ-оркестратор системы neuro-trainee. "
        "Отвечай кратко, по существу, на русском языке."
    )
    history.append({"role": "system", "content": system_msg})

    while True:
        try:
            print()
            _status_line(model, sum(len(m["content"]) for m in history) // 4, 0, total_tool_ms)
            print(f"{_Style.GREEN}> {_Style.RESET}", end="", flush=True)
            user_input = input()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        cmd = user_input.strip()
        if not cmd:
            continue

        # --- commands ------------------------------------------------------
        if cmd in ("/exit", "/quit", ":q"):
            break

        if cmd == "/help":
            print()
            print(f"  {_Style.BOLD}Доступные команды:{_Style.RESET}")
            print(f"    {_Style.CYAN}/help{_Style.RESET}           Показать это сообщение")
            print(f"    {_Style.CYAN}/model <name>{_Style.RESET}   Сменить модель (визуально)")
            print(f"    {_Style.CYAN}/compress{_Style.RESET}       Сжать историю диалога")
            print(f"    {_Style.CYAN}/clear{_Style.RESET}          Очистить экран")
            print(f"    {_Style.CYAN}/status{_Style.RESET}         Статус системы")
            print(f"    {_Style.CYAN}/ensemble{_Style.RESET}       Запустить ансамблевый анализ для следующего запроса")
            print(f"    {_Style.CYAN}/exit{_Style.RESET}           Выйти")
            print()
            continue

        if cmd == "/clear":
            _clear()
            _banner()
            continue

        if cmd.startswith("/model "):
            model = cmd[7:].strip()
            print(f"  {_Style.GRAY}Модель переключена на: {model}{_Style.RESET}")
            continue

        if cmd == "/compress":
            history = compress_history(ctx, history)
            print(f"  {_Style.GRAY}Контекст сжат. Сообщений в истории: {len(history)}{_Style.RESET}")
            continue

        if cmd == "/status":
            neo4j_ok = False
            try:
                ctx.neo4j.run("RETURN 1")
                neo4j_ok = True
            except Exception:
                pass
            print()
            print(f"  {_Style.BOLD}Статус системы:{_Style.RESET}")
            print(f"    Hermes:    {_Style.GREEN}OK{_Style.RESET}")
            print(f"    Neo4j:     {_Style.GREEN if neo4j_ok else _Style.RED}{'OK' if neo4j_ok else 'ERROR'}{_Style.RESET}")
            print(f"    Модель:    {model}")
            print(f"    История:   {len(history)} сообщ.")
            print()
            continue

        use_ensemble = False
        if cmd == "/ensemble":
            use_ensemble = True
            print(f"  {_Style.GRAY}Следующий запрос будет обработан в ансамблевом режиме.{_Style.RESET}")
            continue

        if cmd.startswith("/"):
            _print_error(f"Неизвестная команда: {cmd}. Наберите /help для списка команд.")
            continue

        # --- Hermes query --------------------------------------------------
        history.append({"role": "user", "content": cmd})
        t0 = time.time()
        total_tool_ms = 0

        try:
            if use_ensemble:
                result = synthesize_with_ensemble(ctx, cmd)
            else:
                result = hermes_run(ctx, cmd, max_steps=2)

            elapsed = int(time.time() - t0)

            # Показываем вызванные инструменты
            tool_history = result.get("tool_calls_history", [])
            if tool_history:
                print(f"\n  {_Style.DIM}Использованные инструменты:{_Style.RESET}")
                for th in tool_history:
                    name = th.get("tool", "unknown")
                    params = th.get("params", {})
                    err = th.get("error")
                    _print_tool_call(name, params)
                    if err:
                        _print_error(f"   Ошибка: {err}")

            final = result.get("final_answer", "(пустой ответ)")
            status = result.get("status", "ok")

            if status != "ok":
                _print_error(f"Статус: {status}")

            _print_response(final)

            # Оценочные метрики
            conf = result.get("confidence")
            if conf is not None:
                _print_info(f"confidence: {conf}")

            history.append({"role": "assistant", "content": str(final)})
            total_tool_ms = elapsed  # упрощённо

        except Exception as e:
            elapsed = int(time.time() - t0)
            _print_error(f"Ошибка оркестратора: {e}")

    close_context(ctx)
    print(f"\n{_Style.GREEN}До свидания!{_Style.RESET}\n")
    sys.exit(0)


if __name__ == "__main__":
    run_chat()
