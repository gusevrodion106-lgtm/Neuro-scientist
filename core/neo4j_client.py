"""Клиент Neo4j с повторным использованием подключения."""
from neo4j import GraphDatabase
from .config import NEO4J_URI, NEO4J_USER, NEO4J_PASS


class Neo4jClient:
    """Обертка над neo4j driver с контекстным менеджером."""

    def __init__(self, uri=NEO4J_URI, user=NEO4J_USER, password=NEO4J_PASS):
        self._driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self._driver.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def run(self, query, parameters=None):
        """Выполнить запрос и вернуть список записей."""
        with self._driver.session() as session:
            result = session.run(query, parameters or {})
            return [r.data() for r in result]

    def execute_write(self, query, parameters=None):
        """Выполнить write-запрос."""
        with self._driver.session() as session:
            return session.execute_write(lambda tx: tx.run(query, parameters or {}).consume())

    def get_existing_entities(self, limit=200):
        """Вернуть существующие сущности из графа."""
        query = "MATCH (n) RETURN labels(n)[0] as type, n.name as name LIMIT $limit"
        return self.run(query, {"limit": limit})

    def get_related_strategies(self, indicator_name):
        """Найти стратегии, связанные с индикатором."""
        query = """
            MATCH (i {name: $name})-[r]-(s:Strategy)
            RETURN s.name as strategy, type(r) as relation, r.confidence as confidence
        """
        return self.run(query, {"name": indicator_name})

    def get_strategies_by_regime(self, regime_name):
        """Найти стратегии, работающие в заданном режиме."""
        query = """
            MATCH (regime:Regime {name: $name})-[r:WORKS_IN|PERFORMS_IN]-(s:Strategy)
            RETURN s.name as strategy, r.confidence as confidence, r.win_rate as win_rate
            ORDER BY r.confidence DESC
        """
        return self.run(query, {"name": regime_name})

    def get_regime_features(self, regime_name):
        """Получить характерные признаки режима."""
        query = """
            MATCH (regime:Regime {name: $name})-[r:CHARACTERIZED_BY]-(f:Indicator)
            RETURN f.name as feature, r.value as value, r.confidence as confidence
        """
        return self.run(query, {"name": regime_name})

    def get_historical_cases(self, strategy_name, regime_name=None):
        """Получить исторические кейсы стратегии."""
        if regime_name:
            query = """
                MATCH (s:Strategy {name: $strategy})-[r:TESTED_ON]-(c:Case)
                WHERE c.regime = $regime
                RETURN c.asset as asset, c.period as period, c.sharpe as sharpe,
                       c.max_dd as max_dd, c.win_rate as win_rate
            """
            return self.run(query, {"strategy": strategy_name, "regime": regime_name})
        query = """
            MATCH (s:Strategy {name: $strategy})-[r:TESTED_ON]-(c:Case)
            RETURN c.asset as asset, c.period as period, c.sharpe as sharpe,
                   c.max_dd as max_dd, c.win_rate as win_rate
        """
        return self.run(query, {"strategy": strategy_name})

    def get_exchange_fees(self, exchange_name="Binance"):
        """Получить комиссии биржи из графа."""
        query = """
            MATCH (e:Exchange {name: $name})-[r:HAS_FEE]-(f:Fee)
            RETURN f.type as type, f.value as value
        """
        return self.run(query, {"name": exchange_name})

    def get_risk_history(self, portfolio_id="default"):
        """Получить исторические данные по рискам."""
        query = """
            MATCH (p:Portfolio {id: $id})-[r:HAS_RISK]-(risk:Risk)
            RETURN risk.metric as metric, risk.value as value, risk.date as date
            ORDER BY risk.date DESC LIMIT 50
        """
        return self.run(query, {"id": portfolio_id})

    def add_hypothesis(self, hypothesis_data):
        """Сохранить гипотезу в граф."""
        query = """
            CREATE (h:Hypothesis {
                id: randomUUID(),
                name: $name,
                description: $description,
                indicators: $indicators,
                regime: $regime,
                confidence: $confidence,
                status: $status,
                created: datetime()
            })
            RETURN h.id as id
        """
        return self.run(query, hypothesis_data)

    def add_backtest_result(self, result_data):
        """Сохранить результат бэктеста в граф."""
        query = """
            CREATE (b:Backtest {
                id: randomUUID(),
                hypothesis_id: $hypothesis_id,
                asset: $asset,
                period: $period,
                win_rate: $win_rate,
                sharpe: $sharpe,
                max_dd: $max_dd,
                profit_factor: $profit_factor,
                trades: $trades,
                created: datetime()
            })
            RETURN b.id as id
        """
        return self.run(query, result_data)

    def add_case(self, case_data):
        """Добавить кейс в граф."""
        query = """
            CREATE (c:Case {
                id: randomUUID(),
                asset: $asset,
                period: $period,
                sharpe: $sharpe,
                max_dd: $max_dd,
                win_rate: $win_rate,
                strategy_name: $strategy_name,
                created: datetime()
            })
            RETURN c.id as id
        """
        return self.run(query, case_data)

    def get_correlation(self, asset_a, asset_b, window_days=90):
        """Получить корреляцию между активами из графа (если есть)."""
        query = """
            MATCH (a:Asset {name: $asset_a})-[r:CORRELATES_WITH]-(b:Asset {name: $asset_b})
            RETURN r.coefficient as coeff, r.window as window, r.date as date
            ORDER BY r.date DESC LIMIT 1
        """
        return self.run(query, {"asset_a": asset_a, "asset_b": asset_b})

    def get_black_swan_events(self):
        """Получить черных лебедей из графа."""
        query = """
            MATCH (e:BlackSwan)-[r:AFFECTED]-(a:Asset)
            RETURN e.name as event, e.date as date, a.name as asset, r.impact as impact
            ORDER BY e.date DESC LIMIT 20
        """
        return self.run(query)
