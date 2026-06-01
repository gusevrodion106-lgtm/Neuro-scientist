"""Тесты для скиллов neuro-trainee (функциональный стиль — чистые функции)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from skills.analyst import basic_stats, pearson
from skills.risk_manager import historical_var, portfolio_correlations
from skills.coder import generate_stub_files
from skills.ensemble_designer import _model_correlations, _regime_performance


class _MockNeo4j:
    """Заглушка Neo4j: любой запрос возвращает пустой результат."""

    def run(self, *args, **kwargs):
        return []


def test_analyst_basic_stats():
    """Базовая статистика рассчитывается корректно."""
    ohlcv = [
        {"close": 100 + i, "high": 100 + i + 1, "low": 100 + i - 1, "volume": 1000 + i * 10}
        for i in range(50)
    ]
    stats = basic_stats(ohlcv)
    assert stats["count"] == 50
    assert stats["mean_close"] == 124.5
    assert stats["last_close"] == 149.0
    assert stats["min_close"] == 100.0
    assert stats["max_close"] == 149.0
    print("✓ Analyst basic stats correct")


def test_analyst_correlation():
    """Корреляция идентичных рядов = 1.0, обратных = -1.0."""
    a = [1.0, 2.0, 3.0, 4.0, 5.0]
    b = [5.0, 4.0, 3.0, 2.0, 1.0]
    assert abs(pearson(a, a) - 1.0) < 1e-9
    assert abs(pearson(a, b) - (-1.0)) < 1e-9
    print("✓ Analyst correlation correct")


def test_risk_var():
    """VaR 95% корректен для известного распределения."""
    returns = [-0.05, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04, 0.05]
    assert abs(historical_var(returns, confidence=0.95) - 0.05) < 1e-9
    print("✓ RiskManager VaR correct")


def test_risk_correlation():
    """Корреляция портфеля корректна."""
    bots = [
        {"name": "bot_a", "returns": [0.01, 0.02, 0.01, -0.01, 0.0]},
        {"name": "bot_b", "returns": [0.01, 0.02, 0.01, -0.01, 0.0]},
    ]
    corrs = portfolio_correlations(bots)
    assert len(corrs) == 1
    assert abs(corrs[0]["correlation"] - 1.0) < 1e-9
    print("✓ RiskManager portfolio correlation correct")


def test_coder_stub_generation():
    """Coder генерирует заглушки при отсутствии ответа LLM."""
    hypothesis = {
        "name": "RSI Mean Reversion", "indicators": ["RSI"],
        "entry_condition": "RSI < 30", "exit_condition": "RSI > 70",
        "description": "Простая RSI стратегия",
    }
    files = generate_stub_files(hypothesis, {}, "Binance")
    for fname in ("strategy.py", "risk_manager.py", "exchange_connector.py",
                  "config.json", "main.py", "README.md"):
        assert fname in files
    assert "class RSI_Mean_Reversion" in files["strategy.py"]
    print("✓ Coder stub generation correct")


def test_ensemble_designer_empty_strategies():
    """EnsembleDesigner корректно обрабатывает пустой список стратегий."""
    mock = _MockNeo4j()
    assert _model_correlations(mock, []) == []
    assert _regime_performance(mock, ["nonexistent"]) == {}
    print("✓ EnsembleDesigner empty strategies ok")


def test_analyst_empty_data():
    """Analyst корректно обрабатывает пустые данные."""
    assert basic_stats([]) == {}
    assert pearson([], [1, 2, 3]) == 0.0
    print("✓ Analyst empty data handling correct")


if __name__ == "__main__":
    test_analyst_basic_stats()
    test_analyst_correlation()
    test_risk_var()
    test_risk_correlation()
    test_coder_stub_generation()
    test_ensemble_designer_empty_strategies()
    test_analyst_empty_data()
    print("\n🎉 Все тесты скиллов пройдены!")
