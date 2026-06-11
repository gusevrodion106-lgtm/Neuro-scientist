"""CLI-оркестратор скиллов neuro-trainee.

Примеры:
    python main.py agent --query "стратегия на RSI и объём для боковика"
    python main.py hypothesizer --query "стратегия на RSI для боковика"
    python main.py regime --asset BTC/USDT --data-file market_data.json
    python main.py analyst --asset BTC/USDT --data-file ohlcv.json
    python main.py ensemble --strategies-file strategies.json
    python main.py coder --hypothesis-file hypothesis.json --backtest-file backtest.json
    python main.py risk --portfolio-file portfolio.json
    python main.py hermes --query "..." [--ensemble | --hypothesis]
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from core.agent import run_agent
from core.config import ENSEMBLE_MODELS
from core.controller import run_controller
from core.hermes import hermes_session, run, synthesize_with_ensemble, generate_hypothesis
from core.neo4j_client import Neo4jClient
from core.skills_registry import execute_skill


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, data) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _emit(result, output: str = None) -> None:
    """Печатает результат и (опционально) сохраняет в файл."""
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    if output:
        save_json(output, result)


def cmd_agent(args):
    models = args.models.split(",") if args.models else ENSEMBLE_MODELS
    print(f"🚀 Запуск агентов ({len(models)} моделей): {args.query}")

    neo4j = Neo4jClient()
    agent_results = []
    try:
        with ThreadPoolExecutor(max_workers=max(1, len(models))) as pool:
            futures = {pool.submit(run_agent, m, args.query, neo4j): m for m in models}
            for future in as_completed(futures):
                model_id = futures[future]
                try:
                    res = future.result(timeout=300)
                    agent_results.append(res)
                    print(f"  ✅ Агент {res.get('model_id', model_id)} завершён")
                except Exception as exc:
                    print(f"  ❌ Агент {model_id} ошибка: {exc}")
                    agent_results.append({
                        "model_id": model_id, "final_answer": f"Ошибка: {exc}",
                        "trace": [], "tool_calls_history": [], "status": "error",
                    })
    finally:
        neo4j.close()

    print("🧠 Запуск контроллера...")
    final = run_controller(args.query, agent_results, model_id=args.controller_model)
    _emit(final, args.output)
    if args.output:
        clean_path = args.output.replace(".json", ".final.json")
        if clean_path == args.output:
            clean_path += ".final"
        save_json(clean_path, {
            k: final.get(k) for k in
            ("query", "final_answer", "confidence", "consensus_level", "recommended_tools", "next_steps", "status")
        })
        print(f"💾 Итоговый ответ сохранён отдельно: {clean_path}")


def cmd_hypothesizer(args):
    indicators = args.indicators.split(",") if args.indicators else None
    _emit(execute_skill("hypothesizer", {
        "query": args.query, "indicators": indicators, "regime_hint": args.regime or "",
    }), args.output)


def cmd_regime(args):
    data = load_json(args.data_file) if args.data_file else {"ohlcv": [], "indicators": {}}
    _emit(execute_skill("regime_classifier", {
        "market_data": data, "current_strategy": args.strategy or "", "asset": args.asset,
    }), args.output)


def cmd_analyst(args):
    data = load_json(args.data_file) if args.data_file else {}
    _emit(execute_skill("analyst", {"asset": args.asset, "data": data}), args.output)


def cmd_ensemble(args):
    strategies = load_json(args.strategies_file) if args.strategies_file else []
    _emit(execute_skill("ensemble_designer", {
        "strategies": strategies, "regime_hint": args.regime or "",
    }), args.output)


def cmd_coder(args):
    _emit(execute_skill("coder", {
        "hypothesis": load_json(args.hypothesis_file) if args.hypothesis_file else {},
        "backtest": load_json(args.backtest_file) if args.backtest_file else {},
        "exchange": args.exchange,
    }), args.output)


def cmd_risk(args):
    _emit(execute_skill("risk_manager", {
        "portfolio": load_json(args.portfolio_file) if args.portfolio_file else {"bots": []},
        "market_data": load_json(args.data_file) if args.data_file else {},
    }), args.output)


def cmd_hermes(args):
    """Запуск Hermes-оркестратора напрямую."""
    print(f"🪄 Hermes оркестратор — запрос: {args.query}")
    with hermes_session() as ctx:
        if args.ensemble:
            print("🤝 Режим: ансамбль (Hermes + подчинённые агенты)")
            result = synthesize_with_ensemble(ctx, args.query)
        elif args.hypothesis:
            print("💡 Режим: генерация гипотез")
            indicators = args.indicators.split(",") if args.indicators else None
            result = generate_hypothesis(ctx, args.query, indicators=indicators, regime_hint=args.regime or "")
        else:
            result = run(ctx, args.query, max_steps=args.max_steps)
    _emit(result, args.output)


def cmd_parse(args):
    """Запустить парсер статей вручную."""
    from librarian.parser.feed_manager import FeedManager
    from librarian.parser.article_parser import ArticleParser

    feed_manager = FeedManager()
    if args.add_site:
        feed_manager.add(name=args.add_site, url=args.url, feed_type=args.feed_type or "rss")
        print(f"✅ Источник добавлен: {args.add_site} ({args.url})")
        return
    if args.list_sites:
        for f in feed_manager.list_all():
            status = "✅" if f.get("enabled") else "⏸"
            print(f"{status} {f['name']} [{f['type']}] — {f['url']}")
        return

    print("🔄 Запуск парсера статей...")
    stats = ArticleParser(use_llm_summary=not args.no_llm).parse_all(feed_manager.get_enabled())
    print(f"\n✅ Готово. Новых статей: {sum(stats.values())}")
    for source, count in stats.items():
        print(f"  {source}: +{count}")


def cmd_convert_pdf(args):
    """Конвертировать PDF из books/ в JSON-чанки."""
    from librarian.parser.pdf_converter import convert_all_pdfs

    total = sum(len(v) for v in convert_all_pdfs().values())
    print(f"\n📚 Итого сконвертировано чанков: {total}")
    if total:
        print("Теперь запустите: python librarian/ingest.py")


def cmd_convert_video(args):
    """Конвертировать видео из books/ в JSON-чанки."""
    from librarian.parser.video_converter import convert_all_videos

    total = sum(len(v) for v in convert_all_videos().values())
    print(f"\n📚 Итого сконвертировано чанков: {total}")
    if total:
        print("Теперь запустите: python librarian/ingest.py")


def cmd_chat(args):
    from chat import run_chat
    run_chat()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Оркестратор скиллов neuro-trainee")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("agent", help="Мульти-агент с контроллером")
    p.add_argument("--query", required=True)
    p.add_argument("--models", help="Список моделей через запятую")
    p.add_argument("--controller-model", default=None)
    p.add_argument("--output", "-o")
    p.set_defaults(func=cmd_agent)

    p = sub.add_parser("hypothesizer", help="Гипотезёр")
    p.add_argument("--query", required=True)
    p.add_argument("--indicators")
    p.add_argument("--regime")
    p.add_argument("--output", "-o")
    p.set_defaults(func=cmd_hypothesizer)

    p = sub.add_parser("regime", help="Режимщик")
    p.add_argument("--asset", default="BTC/USDT")
    p.add_argument("--data-file")
    p.add_argument("--strategy")
    p.add_argument("--output", "-o")
    p.set_defaults(func=cmd_regime)

    p = sub.add_parser("analyst", help="Аналитик")
    p.add_argument("--asset", default="BTC/USDT")
    p.add_argument("--data-file")
    p.add_argument("--output", "-o")
    p.set_defaults(func=cmd_analyst)

    p = sub.add_parser("ensemble", help="Ансамблер")
    p.add_argument("--strategies-file", required=True)
    p.add_argument("--regime")
    p.add_argument("--output", "-o")
    p.set_defaults(func=cmd_ensemble)

    p = sub.add_parser("coder", help="Кодер")
    p.add_argument("--hypothesis-file", required=True)
    p.add_argument("--backtest-file")
    p.add_argument("--exchange", default="Binance")
    p.add_argument("--output", "-o")
    p.set_defaults(func=cmd_coder)

    p = sub.add_parser("risk", help="Рисколог")
    p.add_argument("--portfolio-file", required=True)
    p.add_argument("--data-file")
    p.add_argument("--output", "-o")
    p.set_defaults(func=cmd_risk)

    p = sub.add_parser("hermes", help="Hermes — главный оркестратор ансамбля")
    p.add_argument("--query", required=True)
    p.add_argument("--ensemble", action="store_true")
    p.add_argument("--hypothesis", action="store_true")
    p.add_argument("--indicators")
    p.add_argument("--regime")
    p.add_argument("--max-steps", type=int, default=4)
    p.add_argument("--output", "-o")
    p.set_defaults(func=cmd_hermes)

    p = sub.add_parser("parse", help="Парсер статей с сайтов")
    p.add_argument("--run", action="store_true")
    p.add_argument("--list-sites", action="store_true")
    p.add_argument("--add-site", metavar="NAME")
    p.add_argument("--url")
    p.add_argument("--feed-type", default="rss", choices=["rss", "html"])
    p.add_argument("--no-llm", action="store_true")
    p.set_defaults(func=cmd_parse)

    p = sub.add_parser("convert-pdf", help="Конвертировать PDF из books/ в JSON-чанки")
    p.set_defaults(func=cmd_convert_pdf)

    p = sub.add_parser("convert-video", help="Конвертировать видео из books/ в JSON-чанки")
    p.set_defaults(func=cmd_convert_video)   

    p = sub.add_parser("chat", help="Интерактивный чат с Hermes Agent")
    p.set_defaults(func=cmd_chat)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
