"""Скиллы проекта neuro-trainee (функциональный стиль).

Каждый скилл — модуль с чистой функцией `run(neo4j, **params) -> dict`.
`SKILLS` сопоставляет имя скилла его функции; реестр в `core.skills_registry`
использует это отображение для вызова скиллов по имени.
"""
from __future__ import annotations

from typing import Any, Callable, Dict

from skills import (
    analyst,
    coder,
    ensemble_designer,
    hypothesizer,
    regime_classifier,
    risk_manager,
)

# name -> run(neo4j, **params)
SKILLS: Dict[str, Callable[..., Dict[str, Any]]] = {
    hypothesizer.NAME: hypothesizer.run,
    regime_classifier.NAME: regime_classifier.run,
    analyst.NAME: analyst.run,
    ensemble_designer.NAME: ensemble_designer.run,
    coder.NAME: coder.run,
    risk_manager.NAME: risk_manager.run,
}

__all__ = ["SKILLS"]
