"""Test that the local shim returns only the answer from a thinking model."""

from models import LocalBedrockRuntime, _strip_thinking


def test_a_think_block_is_removed():
    """A full <think> block before the answer is dropped."""
    text = "<think>\nThe policy says six months.\n</think>\n\nSix months of statements. [POL-DTI]"
    assert _strip_thinking(text) == "Six months of statements. [POL-DTI]"


def test_reasoning_closed_by_a_bare_tag_is_removed():
    """Reasoning with no opening tag, closed by </think>, is dropped too."""
    text = "But here it is.\n\nSo, I'll go with that.\n</think>\n\nDTI uses the weakest three months. [POL-DTI]"
    assert _strip_thinking(text) == "DTI uses the weakest three months. [POL-DTI]"


def test_a_plain_answer_is_unchanged():
    """An answer without reasoning passes through."""
    assert _strip_thinking("  The ratio is 0.31.\n") == "The ratio is 0.31."


class _Client:
    """Stand in for ollama.Client, returning a reply that leaks reasoning."""

    def chat(self, **kwargs):
        return {
            "message": {"content": "Let me think.\n</think>\n\nThe answer."},
            "done_reason": "stop",
        }


def test_converse_returns_only_the_answer():
    """The shim's Converse response carries the answer, not the reasoning."""
    runtime = LocalBedrockRuntime.__new__(LocalBedrockRuntime)
    runtime._client = _Client()
    resp = runtime.converse(
        modelId="m", messages=[{"role": "user", "content": [{"text": "q"}]}]
    )
    assert resp["output"]["message"]["content"][0]["text"] == "The answer."
