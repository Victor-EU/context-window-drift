"""Tests for src/prompt.py — PromptParts assembly, L0 handling, filler_block consistency."""

from src.prompt import ANSWER_FORMATS, PromptBuilder
from src.types import Problem

SYSTEM = "You are a helpful assistant."
TEMPLATE = """Below is background reference material.

---BEGIN REFERENCE---
{filler}
---END REFERENCE---

Now solve the following problem. Think step by step, then provide your
final answer on its own line in the exact format shown.

{problem}

Answer format: ANSWER: {answer_format}"""


def _make_problem(category: str = "math", text: str = "What is 2+2?") -> Problem:
    return Problem(
        id="M1", category=category, problem=text,
        answer="4", answer_variants=["4"], scoring="exact_integer",
    )


def _builder() -> PromptBuilder:
    return PromptBuilder(system=SYSTEM, template=TEMPLATE)


# ---------------------------------------------------------------------------
# Basic assembly
# ---------------------------------------------------------------------------


def test_build_returns_prompt_parts():
    pb = _builder()
    parts = pb.build("some filler text", _make_problem())
    assert parts.system == SYSTEM
    assert "some filler text" in parts.filler_block
    assert "What is 2+2?" in parts.problem_block


def test_system_message_passthrough():
    pb = _builder()
    parts = pb.build("", _make_problem())
    assert parts.system == SYSTEM


# ---------------------------------------------------------------------------
# L0: empty filler keeps delimiters
# ---------------------------------------------------------------------------


def test_l0_filler_block_has_delimiters():
    """At L0 (no filler), filler_block contains empty delimiters, not empty string."""
    pb = _builder()
    parts = pb.build("", _make_problem())
    assert "---BEGIN REFERENCE---" in parts.filler_block
    assert "---END REFERENCE---" in parts.filler_block
    # Filler block is NOT empty
    assert len(parts.filler_block) > 0


def test_l0_filler_block_structure():
    """L0 filler_block should have delimiters with nothing between them."""
    pb = _builder()
    block = pb.build_filler_block("")
    # Between BEGIN and END delimiters, there should be just a newline (empty filler)
    begin_idx = block.index("---BEGIN REFERENCE---")
    end_idx = block.index("---END REFERENCE---")
    between = block[begin_idx + len("---BEGIN REFERENCE---"):end_idx]
    assert between.strip() == ""


# ---------------------------------------------------------------------------
# Filler block with content
# ---------------------------------------------------------------------------


def test_filler_block_contains_text():
    pb = _builder()
    filler = "The history of cartography is fascinating."
    block = pb.build_filler_block(filler)
    assert filler in block
    assert "---BEGIN REFERENCE---" in block
    assert "---END REFERENCE---" in block


def test_filler_block_consistency():
    """Same filler text always produces the same filler_block (caching correctness)."""
    pb = _builder()
    filler = "Some reference material about geography."
    block1 = pb.build_filler_block(filler)
    block2 = pb.build_filler_block(filler)
    assert block1 == block2


def test_filler_block_matches_prompt_parts():
    """build_filler_block() output matches what build() puts in PromptParts."""
    pb = _builder()
    filler = "Reference text here."
    block = pb.build_filler_block(filler)
    parts = pb.build(filler, _make_problem())
    assert parts.filler_block == block


# ---------------------------------------------------------------------------
# Problem block
# ---------------------------------------------------------------------------


def test_problem_text_in_problem_block():
    pb = _builder()
    problem = _make_problem(text="Find the value of x when 3x + 5 = 20.")
    parts = pb.build("", problem)
    assert "Find the value of x when 3x + 5 = 20." in parts.problem_block


def test_answer_format_math():
    pb = _builder()
    parts = pb.build("", _make_problem(category="math"))
    assert ANSWER_FORMATS["math"] in parts.problem_block


def test_answer_format_logic():
    pb = _builder()
    parts = pb.build("", _make_problem(category="logic"))
    assert ANSWER_FORMATS["logic"] in parts.problem_block


def test_answer_format_code():
    pb = _builder()
    parts = pb.build("", _make_problem(category="code"))
    assert ANSWER_FORMATS["code"] in parts.problem_block


def test_answer_format_unknown_category():
    pb = _builder()
    parts = pb.build("", _make_problem(category="spatial"))
    assert "<answer>" in parts.problem_block


# ---------------------------------------------------------------------------
# Problem block does NOT contain filler
# ---------------------------------------------------------------------------


def test_problem_block_no_filler():
    pb = _builder()
    filler = "UNIQUE_FILLER_MARKER_12345"
    parts = pb.build(filler, _make_problem())
    assert filler not in parts.problem_block
    assert filler in parts.filler_block
