from modellens.providers.base import LLMClient, LLMResponse
from modellens.recommender.summaries import extractive_summary, llm_summary

ITEMS = [
    {"evidence_id": "E1-0", "text": "Model A resolved 60% of tasks. More detail.", "label": "support", "confidence": 0.9, "source_url": "u1"},
    {"evidence_id": "E2-0", "text": "Model A failed on long files.", "label": "contradiction", "confidence": 0.8, "source_url": "u2"},
    {"evidence_id": "E3-0", "text": "Unrelated.", "label": "insufficient", "confidence": 0.5, "source_url": "u3"},
]


def test_extractive_counts_disagreement_and_citations():
    s = extractive_summary("expert", ITEMS)
    assert (s.n_support, s.n_contradiction, s.n_insufficient) == (1, 1, 1)
    assert "[E1-0]" in s.text and "[E2-0]" in s.text and "disagrees" in s.text
    assert s.evidence_ids == ["E1-0", "E2-0"]


def test_public_summary_is_labelled_as_reports_and_missing_is_not_negative():
    assert "reported experiences" in extractive_summary("public", ITEMS).text
    empty = extractive_summary("public", [])
    assert empty.n_passages == 0 and "not evidence of poor performance" in empty.text


class FakeLLM(LLMClient):
    provider = "fake"

    def __init__(self, text):
        super().__init__("m")
        self.text = text

    def _generate(self, prompt, system, max_new_tokens):
        return LLMResponse(text=self.text, model="m", provider="fake")


def test_llm_summary_rejects_ungrounded_output():
    s = llm_summary("expert", ITEMS, FakeLLM("It is excellent [E99-0] see https://evil.example"), "{evidence_block}", "A", "coding")
    assert s.method == "extractive"  # no valid citation -> fallback


def test_llm_summary_keeps_valid_citations_only():
    s = llm_summary("expert", ITEMS, FakeLLM("Good on tasks [E1-0] but see [E77-1]."), "{evidence_block}", "A", "coding")
    assert s.method.startswith("llm:") and s.evidence_ids == ["E1-0"] and "E77-1" in s.removed_citations
