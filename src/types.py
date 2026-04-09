"""Shared data types for the context window drift experiment.

This is the LEAF of the dependency graph — it imports NOTHING from src/.
Every other module in src/ may import from here.
Do not add imports from src/ modules. Ever.
"""

from __future__ import annotations

from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Problem — loaded from problems/*.json
# ---------------------------------------------------------------------------

@dataclass
class Problem:
    """A single test problem with ground truth and scoring metadata."""
    id: str                            # "M1", "L3", "C7"
    category: str                      # "math", "logic", "code"
    problem: str                       # Full problem text
    answer: str                        # Canonical ground truth answer
    answer_variants: list[str]         # Acceptable alternative representations
    scoring: str                       # Scorer hint: "exact_integer", "exact_match", etc.
    difficulty: str = ""               # "medium-hard" — informational only
    verification: dict | None = None   # Three-method verification artifacts


# ---------------------------------------------------------------------------
# PromptParts — prompt builder output, provider input
# ---------------------------------------------------------------------------

@dataclass
class PromptParts:
    """Structured prompt that preserves the filler/problem boundary.

    This separation is critical for caching: the filler block is cacheable
    (identical across all 30 problems at a given level), while the problem
    block varies per call. Each provider uses this boundary differently:
    - Anthropic: filler_block → content block with cache_control, problem_block → separate block
    - Google: filler_block was cached via prepare_cache(), problem_block is the user message
    - Non-caching: concatenate filler_block + problem_block into a single string
    """
    system: str                        # System message
    filler_block: str                  # Reference material with delimiters (cacheable)
    problem_block: str                 # Question + instructions (varies per call)


# ---------------------------------------------------------------------------
# ProviderResponse — returned by BaseProvider.send()
# ---------------------------------------------------------------------------

@dataclass
class ProviderResponse:
    """Raw response from a model provider API call."""
    text: str                          # Full model output (chain-of-thought + answer)
    input_tokens: int                  # Actual input tokens billed
    output_tokens: int                 # Actual output tokens billed
    cached_tokens: int                 # How many input tokens were cache hits
    ttft_ms: float                     # Time to first token
    total_ms: float                    # Total generation time
    cost_usd: float                    # Self-reported cost for budget tracking
    stop_reason: str                   # 'end_turn'/'stop' (normal) or 'max_tokens' (truncated)
    raw: dict                          # Full API response for debugging


# ---------------------------------------------------------------------------
# BatchResult / BatchFailure — returned by run_batch()
# ---------------------------------------------------------------------------

@dataclass
class BatchResult:
    """A successful API call result, pairing the problem with its response."""
    problem: Problem
    response: ProviderResponse
    position: int                      # Position in shuffled order (for position analysis)


@dataclass
class BatchFailure:
    """Returned by run_batch() for API calls that failed after all retries."""
    problem: Problem
    exception: Exception
    retries: int                       # Number of retries attempted before giving up


# ---------------------------------------------------------------------------
# ScoredResult — returned by BaseScorer.score()
# ---------------------------------------------------------------------------

@dataclass
class ScoredResult:
    """Result of scoring a model response against ground truth."""
    correct: bool                      # Primary dependent variable
    extracted_answer: str | None       # What was parsed from the response
    expected_answer: str               # Ground truth
    method: str                        # 'exact', 'numeric', 'structured', 'llm_judge'
    notes: str | None                  # e.g., "no ANSWER: line found"


# ---------------------------------------------------------------------------
# ResultRecord — flat record for persistence (one per experimental cell)
# ---------------------------------------------------------------------------

@dataclass
class ResultRecord:
    """Flat record with all context needed for analysis.

    Stored as JSON in results/raw/{run_id}/{model}/{level}/{problem_id}_rep{n}.json.
    Exported to CSV in results/scored/ (excluding raw_response).
    """
    # --- Identifiers ---
    experiment_name: str               # "context-drift-v1"
    run_id: str                        # Short hex, unique per execution
    timestamp: str                     # ISO 8601

    # --- Experiment dimensions ---
    model_name: str                    # "Claude Opus 4.6"
    provider: str                      # "anthropic"
    model_id: str                      # "claude-opus-4-6"
    level: int                         # 500000 (target filler tokens)
    filler_strategy: str               # "wikipedia"
    filler_tokens_actual: int          # Actual filler tokens (may differ by up to 1%)
    repetition: int                    # 1 (>1 for non-determinism diagnostic)

    # --- Problem ---
    problem_id: str                    # "M1"
    problem_category: str              # "math"
    problem_position: int              # Shuffled position within this level

    # --- Response ---
    raw_response: str                  # Full model output (chain-of-thought + answer)
    stop_reason: str                   # 'end_turn'/'stop' or 'max_tokens'
    extracted_answer: str | None       # Parsed from ANSWER: line
    correct: bool                      # Scorer verdict
    scorer_method: str                 # "numeric"
    scorer_notes: str | None           # e.g., "parsed '2' from response"

    # --- Telemetry ---
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    ttft_ms: float
    total_ms: float
    cost_usd: float

    # --- File reference ---
    raw_file_path: str                 # Path to raw JSON file


# ---------------------------------------------------------------------------
# CSV export columns — which fields go into the scored CSV
# ---------------------------------------------------------------------------

# raw_response is excluded (too large). The CSV includes raw_file_path
# so any row can be traced back to the full JSON.
CSV_EXPORT_FIELDS: list[str] = [
    f.name for f in ResultRecord.__dataclass_fields__.values()
    if f.name != "raw_response"
]
