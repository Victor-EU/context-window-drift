"""Tests for src/scoring/ — all three scorers, extraction, registry, build_scorer_map.

This is P0 risk: scorer bugs create false negatives indistinguishable from real degradation.
Heavy test coverage for format variations from DESIGN.md Sections 4.4, 6.2.
"""

import pytest

from src.scoring import SCORER_REGISTRY, build_scorer_map
from src.scoring.base import BaseScorer
from src.scoring.exact import ExactScorer
from src.scoring.numeric import NumericScorer
from src.scoring.structured import StructuredScorer
from src.types import Problem, ScoredResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _problem(
    category: str = "math",
    answer: str = "4",
    variants: list[str] | None = None,
) -> Problem:
    return Problem(
        id="T1",
        category=category,
        problem="test",
        answer=answer,
        answer_variants=variants or [],
        scoring="exact",
    )


# ---------------------------------------------------------------------------
# Base extract()
# ---------------------------------------------------------------------------


class TestExtract:
    def test_basic(self):
        scorer = NumericScorer()
        assert scorer.extract("Let me think...\nANSWER: 42\n") == "42"

    def test_no_answer_line(self):
        scorer = NumericScorer()
        assert scorer.extract("The result is 42.") is None

    def test_empty_response(self):
        scorer = NumericScorer()
        assert scorer.extract("") is None

    def test_answer_at_end(self):
        scorer = NumericScorer()
        assert scorer.extract("Thinking...\nANSWER: 7") == "7"

    def test_strips_whitespace(self):
        scorer = NumericScorer()
        assert scorer.extract("ANSWER:   42  \n") == "42"

    def test_first_match_used(self):
        """If multiple ANSWER: lines, first is used (per design)."""
        scorer = NumericScorer()
        assert scorer.extract("ANSWER: 5\nANSWER: 7\n") == "5"

    def test_answer_only(self):
        scorer = NumericScorer()
        assert scorer.extract("ANSWER: 99") == "99"


# ---------------------------------------------------------------------------
# NumericScorer
# ---------------------------------------------------------------------------


class TestNumericScorer:
    def test_integer(self):
        s = NumericScorer()
        r = s.score("ANSWER: 4", _problem(answer="4"))
        assert r.correct is True

    def test_float(self):
        s = NumericScorer()
        r = s.score("ANSWER: 2.0", _problem(answer="2"))
        assert r.correct is True

    def test_fraction(self):
        s = NumericScorer()
        r = s.score("ANSWER: 2/1", _problem(answer="2"))
        assert r.correct is True

    def test_negative_fraction(self):
        s = NumericScorer()
        r = s.score("ANSWER: -3/2", _problem(answer="-1.5"))
        assert r.correct is True

    def test_decimal_to_fraction(self):
        s = NumericScorer()
        r = s.score("ANSWER: 1.5", _problem(answer="3/2"))
        assert r.correct is True

    def test_wrong_answer(self):
        s = NumericScorer()
        r = s.score("ANSWER: 5", _problem(answer="4"))
        assert r.correct is False

    def test_non_numeric_extracted(self):
        s = NumericScorer()
        r = s.score("ANSWER: abc", _problem(answer="4"))
        assert r.correct is False
        assert "could not parse" in r.notes

    def test_no_answer_line(self):
        s = NumericScorer()
        r = s.score("The answer is 4.", _problem(answer="4"))
        assert r.correct is False
        assert r.extracted_answer is None
        assert "no ANSWER: line found" in r.notes

    def test_variant_match(self):
        s = NumericScorer()
        r = s.score("ANSWER: 0.5", _problem(answer="1/2", variants=["0.5"]))
        assert r.correct is True

    def test_zero(self):
        s = NumericScorer()
        r = s.score("ANSWER: 0", _problem(answer="0"))
        assert r.correct is True

    def test_negative_integer(self):
        s = NumericScorer()
        r = s.score("ANSWER: -7", _problem(answer="-7"))
        assert r.correct is True

    def test_method_field(self):
        s = NumericScorer()
        r = s.score("ANSWER: 4", _problem(answer="4"))
        assert r.method == "numeric"


# ---------------------------------------------------------------------------
# ExactScorer
# ---------------------------------------------------------------------------


class TestExactScorer:
    def test_exact_match(self):
        s = ExactScorer()
        r = s.score("ANSWER: hello", _problem(category="code", answer="hello"))
        assert r.correct is True

    def test_whitespace_normalization(self):
        """[[1, 2, 3], [7, 8]] matches [[1,2,3],[7,8]]."""
        s = ExactScorer()
        r = s.score(
            "ANSWER: [[1, 2, 3], [7, 8]]",
            _problem(category="code", answer="[[1,2,3],[7,8]]"),
        )
        assert r.correct is True

    def test_bracket_spacing(self):
        s = ExactScorer()
        r = s.score(
            "ANSWER: [ 1, 2, 3 ]",
            _problem(category="code", answer="[1,2,3]"),
        )
        assert r.correct is True

    def test_strip_double_quotes(self):
        s = ExactScorer()
        r = s.score(
            'ANSWER: "a3b1c0d2"',
            _problem(category="code", answer="a3b1c0d2"),
        )
        assert r.correct is True

    def test_strip_single_quotes(self):
        s = ExactScorer()
        r = s.score(
            "ANSWER: 'hello'",
            _problem(category="code", answer="hello"),
        )
        assert r.correct is True

    def test_structural_comparison_list(self):
        """ast.literal_eval fallback for list comparison."""
        s = ExactScorer()
        r = s.score(
            "ANSWER: [1, 2, 3]",
            _problem(category="code", answer="[1,2,3]"),
        )
        assert r.correct is True

    def test_structural_comparison_dict(self):
        s = ExactScorer()
        r = s.score(
            "ANSWER: {'a': 1, 'b': 2}",
            _problem(category="code", answer="{'a': 1, 'b': 2}"),
        )
        assert r.correct is True

    def test_nested_lists(self):
        s = ExactScorer()
        r = s.score(
            "ANSWER: [[1, 2, 3], [7, 8]]",
            _problem(category="code", answer="[[1,2,3],[7,8]]"),
        )
        assert r.correct is True

    def test_wrong_answer(self):
        s = ExactScorer()
        r = s.score(
            "ANSWER: [1, 2, 4]",
            _problem(category="code", answer="[1, 2, 3]"),
        )
        assert r.correct is False

    def test_no_answer_line(self):
        s = ExactScorer()
        r = s.score(
            "The output is [1, 2, 3]",
            _problem(category="code", answer="[1, 2, 3]"),
        )
        assert r.correct is False

    def test_method_field(self):
        s = ExactScorer()
        r = s.score("ANSWER: x", _problem(category="code", answer="x"))
        assert r.method == "exact"

    def test_variant_match(self):
        s = ExactScorer()
        r = s.score(
            "ANSWER: True",
            _problem(category="code", answer="true", variants=["True"]),
        )
        assert r.correct is True

    def test_tuple_structural(self):
        s = ExactScorer()
        r = s.score(
            "ANSWER: (1, 2, 3)",
            _problem(category="code", answer="(1,2,3)"),
        )
        assert r.correct is True

    def test_paren_spacing(self):
        s = ExactScorer()
        r = s.score(
            "ANSWER: ( 1, 2 )",
            _problem(category="code", answer="(1,2)"),
        )
        assert r.correct is True


# ---------------------------------------------------------------------------
# StructuredScorer
# ---------------------------------------------------------------------------


class TestStructuredScorer:
    def test_equals_format(self):
        """W=Truth-teller,X=Liar,Y=Truth-teller,Z=Truth-teller."""
        s = StructuredScorer()
        r = s.score(
            "ANSWER: W=Truth-teller,X=Liar,Y=Truth-teller,Z=Truth-teller",
            _problem(
                category="logic",
                answer="W=Truth-teller,X=Liar,Y=Truth-teller,Z=Truth-teller",
            ),
        )
        assert r.correct is True

    def test_abbreviations(self):
        """W=T,X=L matches W=Truth-teller,X=Liar."""
        s = StructuredScorer()
        r = s.score(
            "ANSWER: W=T,X=L,Y=T,Z=T",
            _problem(
                category="logic",
                answer="W=Truth-teller,X=Liar,Y=Truth-teller,Z=Truth-teller",
            ),
        )
        assert r.correct is True

    def test_colon_separator(self):
        """W: Truth-teller; X: Liar format."""
        s = StructuredScorer()
        r = s.score(
            "ANSWER: W: Truth-teller; X: Liar; Y: Truth-teller; Z: Truth-teller",
            _problem(
                category="logic",
                answer="W=Truth-teller,X=Liar,Y=Truth-teller,Z=Truth-teller",
            ),
        )
        assert r.correct is True

    def test_is_format(self):
        """W is Truth-teller, X is Liar format."""
        s = StructuredScorer()
        r = s.score(
            "ANSWER: W is Truth-teller, X is Liar, Y is Truth-teller, Z is Truth-teller",
            _problem(
                category="logic",
                answer="W=Truth-teller,X=Liar,Y=Truth-teller,Z=Truth-teller",
            ),
        )
        assert r.correct is True

    def test_parenthetical_format(self):
        """W(T) format."""
        s = StructuredScorer()
        r = s.score(
            "ANSWER: W(T),X(L),Y(T),Z(T)",
            _problem(
                category="logic",
                answer="W=Truth-teller,X=Liar,Y=Truth-teller,Z=Truth-teller",
            ),
        )
        assert r.correct is True

    def test_order_independence(self):
        """Reversed order still matches."""
        s = StructuredScorer()
        r = s.score(
            "ANSWER: Z=Truth-teller,W=Truth-teller,X=Liar,Y=Truth-teller",
            _problem(
                category="logic",
                answer="W=Truth-teller,X=Liar,Y=Truth-teller,Z=Truth-teller",
            ),
        )
        assert r.correct is True

    def test_case_insensitivity(self):
        s = StructuredScorer()
        r = s.score(
            "ANSWER: w=TRUTH-TELLER,x=LIAR",
            _problem(category="logic", answer="W=Truth-teller,X=Liar"),
        )
        assert r.correct is True

    def test_spacing_tolerance(self):
        """Spaces around = and after ,."""
        s = StructuredScorer()
        r = s.score(
            "ANSWER: W = T, X = L, Y = T, Z = T",
            _problem(
                category="logic",
                answer="W=Truth-teller,X=Liar,Y=Truth-teller,Z=Truth-teller",
            ),
        )
        assert r.correct is True

    def test_floor_assignment(self):
        """Floor N=Name(Pet) pattern."""
        s = StructuredScorer()
        r = s.score(
            "ANSWER: Floor 3=Ben(fish), Floor 5=Elena(hamster)",
            _problem(
                category="logic",
                answer="Floor 3=Ben(fish),Floor 5=Elena(hamster)",
            ),
        )
        assert r.correct is True

    def test_floor_colon_semicolon(self):
        """Floor N: Name(Pet) with semicolons."""
        s = StructuredScorer()
        r = s.score(
            "ANSWER: Floor 3: Ben(fish); Floor 5: Elena(hamster)",
            _problem(
                category="logic",
                answer="Floor 3=Ben(fish),Floor 5=Elena(hamster)",
            ),
        )
        assert r.correct is True

    def test_floor_spacing(self):
        """Floor with spaces around parens."""
        s = StructuredScorer()
        r = s.score(
            "ANSWER: Floor 3 = Ben (fish), Floor 5 = Elena (hamster)",
            _problem(
                category="logic",
                answer="Floor 3=Ben(fish),Floor 5=Elena(hamster)",
            ),
        )
        assert r.correct is True

    def test_wrong_assignment(self):
        s = StructuredScorer()
        r = s.score(
            "ANSWER: W=Liar,X=Liar",
            _problem(category="logic", answer="W=Truth-teller,X=Liar"),
        )
        assert r.correct is False

    def test_missing_assignment(self):
        """Fewer assignments than expected -> incorrect."""
        s = StructuredScorer()
        r = s.score(
            "ANSWER: W=T",
            _problem(category="logic", answer="W=Truth-teller,X=Liar"),
        )
        assert r.correct is False

    def test_extra_assignment(self):
        """More assignments than expected -> incorrect."""
        s = StructuredScorer()
        r = s.score(
            "ANSWER: W=T,X=L,Y=T",
            _problem(category="logic", answer="W=Truth-teller,X=Liar"),
        )
        assert r.correct is False

    def test_no_answer_line(self):
        s = StructuredScorer()
        r = s.score(
            "The answer is W=T, X=L",
            _problem(category="logic", answer="W=Truth-teller,X=Liar"),
        )
        assert r.correct is False
        assert "no ANSWER: line found" in r.notes

    def test_unparseable(self):
        s = StructuredScorer()
        r = s.score(
            "ANSWER: I don't know",
            _problem(category="logic", answer="W=Truth-teller,X=Liar"),
        )
        assert r.correct is False

    def test_method_field(self):
        s = StructuredScorer()
        r = s.score(
            "ANSWER: W=T,X=L",
            _problem(category="logic", answer="W=Truth-teller,X=Liar"),
        )
        assert r.method == "structured"

    def test_truthteller_no_hyphen(self):
        """'truthteller' (no hyphen, no space) expanded."""
        s = StructuredScorer()
        r = s.score(
            "ANSWER: W=truthteller,X=liar",
            _problem(category="logic", answer="W=Truth-teller,X=Liar"),
        )
        assert r.correct is True

    def test_truth_teller_two_words(self):
        """'truth teller' (space, no hyphen) expanded."""
        s = StructuredScorer()
        r = s.score(
            "ANSWER: W=truth teller,X=liar",
            _problem(category="logic", answer="W=Truth-teller,X=Liar"),
        )
        assert r.correct is True

    def test_article_stripping(self):
        """'a truth-teller' -> 'truth-teller' via article stripping."""
        s = StructuredScorer()
        r = s.score(
            "ANSWER: W=a Truth-teller,X=a Liar",
            _problem(category="logic", answer="W=Truth-teller,X=Liar"),
        )
        assert r.correct is True

    def test_variant_match(self):
        s = StructuredScorer()
        r = s.score(
            "ANSWER: A=1,B=2",
            _problem(category="logic", answer="A=1,B=2,C=3", variants=["A=1,B=2"]),
        )
        assert r.correct is True

    def test_mixed_separators(self):
        """Mix of comma and semicolon separators."""
        s = StructuredScorer()
        r = s.score(
            "ANSWER: W=T; X=L, Y=T",
            _problem(
                category="logic",
                answer="W=Truth-teller,X=Liar,Y=Truth-teller",
            ),
        )
        assert r.correct is True


# ---------------------------------------------------------------------------
# build_scorer_map
# ---------------------------------------------------------------------------


class TestBuildScorerMap:
    def test_default_wiring(self):
        scorers = build_scorer_map("exact", {})
        assert isinstance(scorers["anything"], ExactScorer)

    def test_override_wiring(self):
        scorers = build_scorer_map(
            "exact", {"math": "numeric", "logic": "structured"}
        )
        assert isinstance(scorers["math"], NumericScorer)
        assert isinstance(scorers["logic"], StructuredScorer)
        assert isinstance(scorers["code"], ExactScorer)  # Falls back to default

    def test_full_experiment_config(self):
        """Matches experiment.yaml: default=exact, math->numeric, logic->structured."""
        scorers = build_scorer_map(
            "exact",
            {"math": "numeric", "logic": "structured", "code": "exact"},
        )
        assert isinstance(scorers["math"], NumericScorer)
        assert isinstance(scorers["logic"], StructuredScorer)
        assert isinstance(scorers["code"], ExactScorer)
        assert isinstance(scorers["unknown_category"], ExactScorer)

    def test_unknown_default_scorer(self):
        with pytest.raises(KeyError, match="not registered"):
            build_scorer_map("nonexistent", {})

    def test_unknown_override_scorer(self):
        with pytest.raises(KeyError, match="not registered"):
            build_scorer_map("exact", {"math": "nonexistent"})

    def test_registry_populated(self):
        build_scorer_map("exact", {})
        assert "numeric" in SCORER_REGISTRY
        assert "exact" in SCORER_REGISTRY
        assert "structured" in SCORER_REGISTRY
