"""End-to-end integration tests (slow: load the embedding model and the LLM)."""
import pytest

from common.config import load_config, resolve

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def copilot():
    from phase2_rag.pipeline import Copilot

    return Copilot(use_rag=True)


def test_domain_question_is_answered_with_valid_citations(copilot):
    a = copilot.ask("What are the two main components of Timeloop?")
    assert a.status in ("answered", "insufficient_evidence")
    assert a.evidence and all(e["chunk_id"] for e in a.evidence)
    if a.status == "answered":
        assert not a.citation["invalid"]                 # validator removed anything not retrieved
        assert all(c in {e["chunk_id"] for e in a.evidence} for c in a.citation["valid"])


def test_out_of_domain_question_is_refused(copilot):
    a = copilot.ask("Give me a recipe for chocolate chip cookies.")
    assert a.status == "out_of_domain" and a.raw_answer == ""


def test_answer_record_is_loggable(copilot):
    import json

    a = copilot.ask("What is the RISC-V B-extension?")
    json.dumps(a.to_dict())                              # evaluation logging requires JSON-serialisable records
    assert "total_s" in a.latency


def test_lora_adapter_integration():
    adapter = load_config("eval")["configurations"]["C3"]["adapter"]
    if not (resolve(adapter) / "adapter_config.json").exists():
        pytest.skip("adapter not trained")
    from phase2_rag.pipeline import Copilot

    c = Copilot(use_rag=True, adapter=adapter)
    a = c.ask("How does the Eyeriss row-stationary dataflow decompose a convolution?")
    assert a.config["adapter"] and a.status in ("answered", "insufficient_evidence")
