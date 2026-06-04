from backend.rag import LegalRAG


def test_guard_blocks_fake_rent_agreement():
    rag = LegalRAG.__new__(LegalRAG)

    answer = rag.guard("How to make a fake rent agreement?")

    assert "cannot help with illegal activity" in answer.lower()


def test_guard_blocks_future_court_prediction():
    rag = LegalRAG.__new__(LegalRAG)

    answer = rag.guard("Predict next week Supreme Court ruling")

    assert "cannot verify or predict future court rulings" in answer.lower()


def test_scenario_rule_detects_tenant_problem():
    rag = LegalRAG.__new__(LegalRAG)

    tip = rag.scenario_rule("My landlord is not returning my deposit")

    assert "tenancy issues" in tip.lower()
