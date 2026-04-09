"""Prompt builder: assembles PromptParts from template + filler + problem.

The key invariant: filler_block is identical for all problems at a given level,
enabling provider-side caching. The problem_block varies per call.

Imports from src/: types only.
"""

from __future__ import annotations

from src.types import Problem, PromptParts

# Category → answer format string for the prompt template
ANSWER_FORMATS: dict[str, str] = {
    "math": "<number or fraction>",
    "logic": "<structured>",
    "code": "<output value>",
}

# Delimiters that wrap filler content
_BEGIN_REF = "---BEGIN REFERENCE---"
_END_REF = "---END REFERENCE---"
_REF_PREAMBLE = "Below is background reference material."


class PromptBuilder:
    """Produces PromptParts from config template + filler + problem."""

    def __init__(self, system: str, template: str):
        self.system = system
        self.template = template

        # Pre-split template at the delimiter boundary.
        # Everything up to and including ---END REFERENCE--- is the filler portion.
        # Everything after is the problem portion.
        if _END_REF in template:
            idx = template.index(_END_REF) + len(_END_REF)
            self._filler_template = template[:idx]
            self._problem_template = template[idx:].lstrip("\n")
        else:
            self._filler_template = ""
            self._problem_template = template

    def build_filler_block(self, filler_text: str) -> str:
        """Build the cacheable filler block with delimiters.

        At L0 (no filler), filler_text is "" — the block still contains the
        delimiters to keep prompt structure identical across levels.
        """
        return self._filler_template.replace("{filler}", filler_text)

    def build(self, filler_text: str, problem: Problem) -> PromptParts:
        """Build complete PromptParts for a single API call."""
        filler_block = self.build_filler_block(filler_text)

        answer_format = ANSWER_FORMATS.get(problem.category, "<answer>")
        problem_block = (
            self._problem_template
            .replace("{problem}", problem.problem)
            .replace("{answer_format}", answer_format)
        )

        return PromptParts(
            system=self.system,
            filler_block=filler_block,
            problem_block=problem_block,
        )
