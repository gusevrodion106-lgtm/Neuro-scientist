"""Core модули проекта neuro-trainee."""
from .neo4j_client import Neo4jClient
from .llm_ensemble import call_ensemble, parse_json, ensemble_vote, ensemble_consensus_text
from .ontology import (
    load_relation_ontology,
    save_relation_ontology,
    sync_relation_ontology_with_neo4j,
    get_existing_relation_types_text,
    normalize_relation,
)

__all__ = [
    "Neo4jClient",
    "call_ensemble",
    "parse_json",
    "ensemble_vote",
    "ensemble_consensus_text",
    "load_relation_ontology",
    "save_relation_ontology",
    "sync_relation_ontology_with_neo4j",
    "get_existing_relation_types_text",
    "normalize_relation",
]
