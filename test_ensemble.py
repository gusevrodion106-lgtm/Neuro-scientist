from collections import Counter
from librarian.ingest import ensemble_vote, normalize_relation


def test_ensemble_entities_majority():
    """Сущность попадает, если ≥2 модели её подтвердили."""
    parsed_results = [
        ("model_a", {
            "entities": [
                {"name": "Harry Markowitz", "type": "Person", "context": "economist", "action": "create"},
                {"name": "Portfolio Selection", "type": "Publication", "context": "paper", "action": "create"},
                {"name": "Y", "type": "Concept", "context": "noise", "action": "create"},
            ],
            "relations": []
        }),
        ("model_b", {
            "entities": [
                {"name": "Harry Markowitz", "type": "Person", "context": "researcher", "action": "merge"},
                {"name": "Portfolio Selection", "type": "Publication", "context": "article", "action": "create"},
            ],
            "relations": []
        }),
        ("model_c", {
            "entities": [
                {"name": "Harry Markowitz", "type": "Person", "context": "professor", "action": "create"},
            ],
            "relations": []
        }),
    ]
    
    consensus = ensemble_vote(parsed_results, {})
    entities = consensus["entities"]
    names = {e["name"] for e in entities}
    
    assert "Harry Markowitz" in names, "Должна быть сущность с 3/3 голосами"
    assert "Portfolio Selection" in names, "Должна быть сущность с 2/3 голосами"
    assert "Y" not in names, "Шум с 1/3 должен быть отброшен"
    
    # Проверяем, что merge > create
    harry = next(e for e in entities if e["name"] == "Harry Markowitz")
    assert harry["action"] == "merge", "Приоритет merge"
    assert harry["confidence"] == 0.95, "3/3 должно дать confidence 0.95"
    assert set(harry["models"]) == {"model_a", "model_b", "model_c"}
    
    # Проверяем, что контекст — самый длинный
    assert len(harry["context"]) == max(len("economist"), len("researcher"), len("professor"))
    
    # Проверяем 2/3 сущность
    portfolio = next(e for e in entities if e["name"] == "Portfolio Selection")
    assert portfolio["confidence"] == 0.75, "2/3 должно дать confidence 0.75"
    assert set(portfolio["models"]) == {"model_a", "model_b"}
    
    stats = consensus["meta"]["entity_stats"]
    assert stats["3/3"] == 1
    assert stats["2/3"] == 1
    
    print("✓ Голосование по сущностям работает (с confidence)")


def test_ensemble_relations_majority():
    """Связь и её тип выбираются по большинству."""
    parsed_results = [
        ("model_a", {
            "entities": [],
            "relations": [
                {"from": "Harry", "from_type": "Person", "to": "Paper", "to_type": "Publication", "type": "AUTHORED"},
                {"from": "Paper", "from_type": "Publication", "to": "Journal", "to_type": "Publication", "type": "PUBLISHED_IN"},
            ]
        }),
        ("model_b", {
            "entities": [],
            "relations": [
                {"from": "Harry", "from_type": "Person", "to": "Paper", "to_type": "Publication", "type": "author"},  # синоним
                {"from": "Paper", "from_type": "Publication", "to": "Journal", "to_type": "Publication", "type": "PUBLISHED_BY"},
            ]
        }),
        ("model_c", {
            "entities": [],
            "relations": [
                {"from": "Harry", "from_type": "Person", "to": "Paper", "to_type": "Publication", "type": "AUTHORED"},
                {"from": "Paper", "from_type": "Publication", "to": "Journal", "to_type": "Publication", "type": "PUBLISHED_IN"},
            ]
        }),
    ]
    
    synonyms = {"author": "AUTHORED"}
    consensus = ensemble_vote(parsed_results, synonyms)
    relations = consensus["relations"]
    
    # Harry → Paper: 3 модели, тип AUTHORED (author нормализуется в AUTHORED)
    harry_paper = next((r for r in relations if r["from"] == "Harry" and r["to"] == "Paper"), None)
    assert harry_paper is not None
    assert harry_paper["type"] == "AUTHORED", f"Ожидали AUTHORED, получили {harry_paper['type']}"
    assert harry_paper["confidence"] == 0.95, "3/3 связь должна иметь confidence 0.95"
    assert set(harry_paper["models"]) == {"model_a", "model_b", "model_c"}
    
    # Paper → Journal: 3 модели, тип PUBLISHED_IN (2 голоса) vs PUBLISHED_BY (1 голос)
    paper_journal = next((r for r in relations if r["from"] == "Paper" and r["to"] == "Journal"), None)
    assert paper_journal is not None
    assert paper_journal["type"] == "PUBLISHED_IN"
    assert paper_journal["confidence"] == 0.95
    
    print("✓ Голосование по связям и выбор типа работает (с confidence)")


def test_ensemble_relation_split_111():
    """При 1-1-1 сплите типа связи — связь отбрасывается."""
    parsed_results = [
        ("model_a", {
            "entities": [],
            "relations": [
                {"from": "A", "from_type": "X", "to": "B", "to_type": "Y", "type": "TYPE_A"},
            ]
        }),
        ("model_b", {
            "entities": [],
            "relations": [
                {"from": "A", "from_type": "X", "to": "B", "to_type": "Y", "type": "TYPE_B"},
            ]
        }),
        ("model_c", {
            "entities": [],
            "relations": [
                {"from": "A", "from_type": "X", "to": "B", "to_type": "Y", "type": "TYPE_C"},
            ]
        }),
    ]
    
    consensus = ensemble_vote(parsed_results, {})
    relations = consensus["relations"]
    
    # Связь A→B есть у всех 3, но типы 1-1-1 — связь должна быть отброшена
    assert len(relations) == 0, f"При 1-1-1 сплите связь должна отбрасываться, получили {relations}"
    
    print("✓ 1-1-1 сплит типа связи корректно отбрасывается")


def test_ensemble_only_2_models():
    """Если ответили только 2 модели — порог остаётся ≥2 (нужно согласие обеих)."""
    parsed_results = [
        ("model_a", {
            "entities": [
                {"name": "Entity A", "type": "Concept", "context": "x", "action": "create"},
                {"name": "Entity B", "type": "Concept", "context": "y", "action": "create"},
            ],
            "relations": []
        }),
        ("model_b", {
            "entities": [
                {"name": "Entity A", "type": "Concept", "context": "z", "action": "create"},
            ],
            "relations": []
        }),
    ]
    
    consensus = ensemble_vote(parsed_results, {})
    entities = consensus["entities"]
    names = {e["name"] for e in entities}
    
    assert "Entity A" in names, "Сущность с 2/2 должна пройти"
    assert "Entity B" not in names, "Сущность с 1/2 должна отброситься"
    
    entity_a = next(e for e in entities if e["name"] == "Entity A")
    assert entity_a["confidence"] == 0.75, "2/2 даёт confidence 0.75"
    assert set(entity_a["models"]) == {"model_a", "model_b"}
    
    print("✓ Работа с 2 моделями корректна (confidence 0.75)")


if __name__ == "__main__":
    test_ensemble_entities_majority()
    test_ensemble_relations_majority()
    test_ensemble_relation_split_111()
    test_ensemble_only_2_models()
    print("\n🎉 Все тесты ансамбля пройдены!")
