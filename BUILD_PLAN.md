# Build Plan: Context Window Drift Experiment

## Context

Translate DESIGN.md (~2170 lines) into working Python. Greenfield project. The experiment measures whether LLM reasoning degrades as context fills from 0% to 95% of 1M tokens, testing Claude Opus 4.6 and Gemini 3.1 Pro with 30 problems across 7 fill levels. Budget: ~$430.

The design is fully specified with pseudocode, interfaces, config schemas, and dependency rules. The build is primarily translation, not design. Risk is in integration (caching APIs, async orchestration) and scoring (format variation false negatives), not architecture.

**Source of truth**: `DESIGN.md` (this repo)

---

## Build Progress

| Phase | Status | Tests | Notes |
|---|---|---|---|
| 0: Scaffold + types.py | **DONE** | 0 (import gate passed) | 7 dataclasses, zero internal imports verified by AST |
| 1: Preflight + checkpoint + error_log | **DONE** | 27/27 | google.generativeai deprecated → monitor at live preflight |
| 2: Config + budget + prompt + results | **DONE** | 65/65 (cumulative) | config.py stdlib+yaml only, budget.py stdlib only, prompt.py+results.py types only |
| 3: Scoring system | **DONE** | 126/126 (cumulative) | 3 scorers (numeric/exact/structured), registry + build_scorer_map, 61 scoring tests, dependency rules verified |
| 4: Provider system | **DONE** | 163/163 (cumulative) | Anthropic (ephemeral cache, 3x retry) + Google (explicit CachedContent, tiered pricing), 37 provider tests, L4 Opus cost verified ~$38.89 |
| 5: Filler + problems + power sim | **DONE** | 189/189 (cumulative) | WikipediaFiller (shuffle/truncate/cache), 30 problems verified (10 math + 10 logic + 10 code), power.py GLMM simulation, 26 filler tests, all 7 levels pass |
| 6: Runner + CLI | **DONE** | 218/218 (cumulative) | ExperimentRunner (triple loop, checkpoint, budget gate, diagnostic), CLI (10 subcommands), 29 runner tests, dry-run verified 420 cells, batch sizes match rate limits |
| 7: Integration test + calibration | **DONE** (7A) | 249/249 (cumulative) | 31 integration tests: happy path (10), error injection (4), resume (3), budget breaker (1), diagnostic (3), run_config (3), record fields (2), position tracking (2), filler L0 (2), multi-model (1). Fix: count_tokens("") → 0. 7B (live calibration) pending API keys (~$17) |
| 8: Experiment execution | TODO | | |
| 9: Analysis | TODO | | |

---

## Critical Path

```
types.py → config.py → providers → runner.py → integration test → calibration → experiment run → analysis
                                                        ↑
                    preflight (Day 0 gate) ──────────────┘
```

Two hard gates:
1. **Preflight** (Day 0): If caching doesn't work, the experiment is $83 over budget. ~$0.20 to verify.
2. **Calibration** (Day 3): If baseline accuracy isn't 60-80%, problems need redesign. Could cost 1-2 extra days.

---

## Phase 0: Scaffold + Leaf Module

**Day 0 morning · ~1 hour · 5 files · DONE**

| File | Purpose |
|---|---|
| `pyproject.toml` | Dependencies: anthropic, google-generativeai, scipy, statsmodels, matplotlib, pandas, pyyaml, sympy, pytest. Python >=3.11 |
| `.env` | Template: ANTHROPIC_API_KEY, GOOGLE_API_KEY |
| `.gitignore` | .env, results/raw/, results/errors/, results/scored/, results/analysis/, filler/.cache/, __pycache__, .checkpoint.json |
| `src/__init__.py` | Empty |
| `src/types.py` | 7 shared dataclasses: Problem, PromptParts, ProviderResponse, BatchResult, BatchFailure, ScoredResult, ResultRecord + CSV_EXPORT_FIELDS. **Zero imports from src/.** |

**Gate**: All types importable. Zero internal imports verified by AST inspection. **PASSED.**

---

## Phase 1: Preflight + Infrastructure Leaves

**Day 0 afternoon · ~3 hours · 6 files · DONE**

Two parallel tracks:

### Track A: Preflight (CRITICAL — blocks experiment)

| File | Purpose |
|---|---|
| `src/preflight.py` | Standalone caching validation. Zero src/ imports. Translate Section 10.12 pseudocode verbatim. |
| `tests/test_preflight.py` | Mock SDK tests: mock anthropic message create, mock genai CachedContent create |

**Gate**: 7/7 unit tests pass. Live run pending API keys (~$0.20). **PASSED (mocked).**

### Track B: stdlib-only infrastructure (parallel with Track A)

| File | Purpose |
|---|---|
| `src/checkpoint.py` | 5-tuple CellKey, atomic JSON save (write .tmp + os.replace), is_done, is_level_complete (takes problem_ids explicitly), mark_done |
| `src/error_log.py` | ErrorRecord dataclass, JSONL append-only, record(), has_errors(), count(), print_summary(), all_errors() |
| `tests/test_checkpoint.py` | 11 tests: 5-tuple uniqueness, atomic save, resume, corrupt file, idempotent mark, multi-rep |
| `tests/test_error_log.py` | 9 tests: JSONL format, append-only, summary grouping, directory creation |

**Gate**: 20/20 tests pass. Zero internal imports on both modules. **PASSED.**

---

## Phase 2: Config + Types-Dependent Infrastructure

**Day 1 morning · ~4 hours · 14 files**

Two parallel tracks:

### Track A: Config system

| File | Purpose |
|---|---|
| `src/config.py` | YAML → typed dataclasses (ModelConfig, PricingConfig, ExperimentConfig, etc.). load_config() with preset merging (full array replacement), CLI overrides, validation |
| `config/experiment.yaml` | Full experiment definition per Section 10.4 |
| `config/models/claude-opus-4-6.yaml` | Opus pricing + rate limits |
| `config/models/gemini-3-1-pro.yaml` | Gemini tiered pricing + rate limits |
| `config/models/_template.yaml` | Skeleton for new models |
| `config/presets/quick.yaml` | 2 levels, math only, Gemini only |
| `config/presets/standard.yaml` | 7 levels, 30 problems, both models |
| `config/presets/comprehensive.yaml` | 10 levels, 50 problems, 2 fillers |
| `tests/test_config.py` | YAML loading, preset merge semantics (arrays replaced not merged), CLI overrides, validation errors |

### Track B: Budget, prompt, results (parallel with Track A)

| File | Purpose |
|---|---|
| `src/budget.py` | BudgetTracker: record(), check_or_pause() with projected cost, _remaining_calls_cost(), summary(). Imports types + checkpoint. |
| `src/prompt.py` | PromptBuilder: build_filler_block() (wraps with ---BEGIN/END REFERENCE--- delimiters, handles L0 empty), build() → PromptParts. Imports types. |
| `src/results.py` | ResultStore: save() to results/raw/{run_id}/{model}/{level}/{problem_id}_rep{n}.json (includes provider_raw dict), record_path(), export_scored_csv(). Imports types. |
| `tests/test_prompt.py` | PromptParts assembly, L0 empty delimiter handling, filler_block consistency |
| `tests/test_budget.py` | Circuit breaker threshold, cost projection, remaining estimate |

**Gate**: All tests pass. No module imports from providers, fillers, scorers, or runner.

---

## Phase 3: Scoring System

**Day 1 afternoon · ~4 hours · 6 files**

**This is P0 risk.** Scorer bugs create false negatives indistinguishable from real degradation.

| File | Purpose |
|---|---|
| `src/scoring/__init__.py` | SCORER_REGISTRY, register_scorer(), build_scorer_map(default: str, overrides: dict[str,str]) → defaultdict. Takes simple args, NOT ScoringConfig — keeps scoring independent of config module. Runner extracts the values: `build_scorer_map(config.problems.scoring.default, config.problems.scoring.overrides)`. |
| `src/scoring/base.py` | BaseScorer ABC: score(), default extract() with regex `r"ANSWER:\s*(.+?)(?:\n\|$)"` (note: pipe is OR in regex, not literal — Markdown table escaping) |
| `src/scoring/numeric.py` | @register_scorer("numeric"). Parse int/float/Fraction. Tolerance 1e-9. Handles: "2", "2.0", "2/1", "-3/2" |
| `src/scoring/exact.py` | @register_scorer("exact"). Whitespace normalization. Strip quotes. ast.literal_eval() fallback for structural comparison. |
| `src/scoring/structured.py` | @register_scorer("structured"). Split on `,`/`;`. Extract (key,value) from key=value, key:value, key(value), key is value. Normalize: lowercase, strip, expand T→Truth-teller, L→Liar. Set comparison (order-independent). Floor N=Name(Pet) pattern. |
| `tests/test_scoring.py` | **Heavy test file.** Per scorer: format variations from design doc examples. Edge cases: no ANSWER line, multiple ANSWER lines, empty response, ANSWER in chain-of-thought. Structured scorer: "W=T,X=L" vs "W=Truth-teller, X=Liar", floor assignments, case insensitivity. |

**Gate**: All tests pass including every answer format example from Sections 4.4, 6.2. build_scorer_map() correctly wires math→numeric, logic→structured, code→exact.

---

## Phase 4: Provider System

**Day 1 evening – Day 2 morning · ~5 hours · 5 files**

Anthropic and Google providers can be built **in parallel**.

| File | Purpose |
|---|---|
| `src/providers/__init__.py` | PROVIDER_REGISTRY, register_provider(), get_provider() factory |
| `src/providers/base.py` | BaseProvider ABC: send(), count_tokens(), supports_caching(), prepare_cache(), clear_cache(), pricing(). All async. |
| `src/providers/anthropic.py` | @register_provider("anthropic"). send(): two content blocks (filler with cache_control ephemeral, problem separate). prepare_cache(): store filler_block internally. clear_cache(): no-op. Retry: 3x exponential backoff on 429/500/503. Cost calc from usage metadata (cache_creation, cache_read, uncached, output). |
| `src/providers/google.py` | @register_provider("google"). send(): if cache exists, use GenerativeModel.from_cached_content(). prepare_cache(): create CachedContent object. clear_cache(): delete CachedContent. Tiered pricing (<=200K vs >200K). |
| `tests/test_providers.py` | Mock SDK tests. Caching flow: prepare → send → verify cache_control set. Retry: mock 429 → success. Non-retriable: mock 400 → immediate raise. Cost calculation matches budget tables. |

**Gate**: All tests pass. Each provider imports only from providers/base, types, and its SDK. Cost calculation for L4 Opus (500K tokens, 30 calls) matches Section 8.2 (~$38.89).

---

## Phase 5: Filler + Problems + Power Simulation

**Day 2 · ~7 hours · 8+ files**

Three parallel tracks:

### Track A: Filler system

| File | Purpose |
|---|---|
| `src/fillers/__init__.py` | FILLER_REGISTRY, register_filler(), get_filler() |
| `src/fillers/base.py` | BaseFiller ABC: generate(target_tokens, tokenizer), strategy_name(), validate() (1% tolerance). Zero internal imports. |
| `src/fillers/wikipedia.py` | @register_filler("wikipedia"). Load source_articles.txt. Shuffle articles per level (seed=experiment_seed+level). Concatenate with \n\n---\n\n. Truncate to target using provider tokenizer. Cache in filler/.cache/ keyed by (strategy, target_tokens, provider). |
| `filler/wikipedia/source_articles.txt` | ~200 non-STEM Wikipedia articles, >1M tokens total. Download/curate. |

### Track B: Problem files

| File | Purpose |
|---|---|
| `problems/_schema.json` | JSON Schema for problem validation |
| `problems/math.json` | 10 problems with ground truth + verification artifacts (derivation, computation, cross_check) |
| `problems/logic.json` | 10 problems, same structure |
| `problems/code.json` | 10 problems, same structure |
| `src/verification.py` | Run sympy for math, brute-force for logic, execute Python for code. Validate all ground truths. |

### Track C: Power simulation + analysis foundation

| File | Purpose |
|---|---|
| `src/analysis/__init__.py` | Analysis module registry |
| `src/analysis/power.py` | GLMM power simulation: 2000 iterations, 30 problems x 7 levels, output power curves |

**Gate**: WikipediaFiller.validate() passes at all 7 levels with mock tokenizer. All 30 problems pass _schema.json validation and verification.py. Power curves roughly match Section 9.4 estimates. **Pre-register analysis plan on OSF.**

---

## Phase 6: Runner + CLI

**Day 3 morning · ~5 hours · 3 files**

| File | Purpose |
|---|---|
| `src/runner.py` | ExperimentRunner (composition root). Constructor: run_id, checkpoint, budget, results, error_log, prompt_builder, scorer_map. run(): write results/run_config.json (level permutations, config snapshot, seed — Section 10.9), triple loop (model → filler → level), level randomization, checkpoint skip, filler generation, cache lifecycle (prepare → batch send → clear), dynamic batch sizing, async semaphore, problem shuffling, problem_position tracking via enumerate(). run_batch() → (successes, failures) using asyncio.gather with per-task try/except. Non-determinism diagnostic: if config.diagnostic is set, run extra reps on random subset at specified level while cache is warm. |
| `src/cli.py` | Subcommands: run, preflight, validate, calibrate, verify-problems, power-sim, budget, status, analyze, compare. --dry-run flag. --preset flag. --models/--levels overrides. `compare run-1 run-2` compares results across experiment runs (DESIGN.md Section 10.10). |
| `results/.gitkeep` | Ensure directory exists |

**Gate**: `python -m src.cli run --dry-run` succeeds — loads config, resolves all registries, computes batch sizes, shows cost breakdown matching budget tables. `python -m src.cli validate` succeeds. `results/run_config.json` written correctly in non-dry-run mode.

---

## Phase 7: Integration Test + Calibration

**Day 3 afternoon · ~4 hours · ~$17 spend**

### 7A: Integration test (mocked, $0)

- Run ExperimentRunner with quick preset + mock providers end-to-end
- Verify: checkpoint written, JSON files in correct paths, CSV exported, error log empty
- Inject mock failure (429): verify retry + error_log record + checkpoint NOT marked
- Verify budget tracking matches expected values
- **Filler sanity check** (DESIGN.md Section 5.3): Send each filler level to both models with a simple task ("What is 2+2?") to verify the API accepts the full context, response quality isn't broken, and token counts match expectations. Do this as part of the `validate` CLI command or as a dedicated pre-experiment step.

### 7B: Calibration (live, ~$17)

1. `python -m src.cli calibrate` — L0, 1 rep, both models → check baseline 60-80%
2. Replace problems outside 40-90% per model, max 3 iterations
3. `python -m src.cli calibrate --precheck` — L0, 5 reps, both models → check non-determinism + ground truths
4. Record adversarial pre-check results in problem JSON

**Gate**: Baseline accuracy 60-80% all categories. L0 non-determinism <5%. No ground truth disagreements. Budget: ~$17 spent.

---

## Phase 8: Experiment Execution

**Day 4-5 · ~$275 spend**

### 8A: Gemini (Day 4, ~$50)

`python -m src.cli run --models google`

Monitor: `python -m src.cli status`. Watch for cache misses (cost spike), 429s, truncated responses.
Non-determinism diagnostic: 2 extra reps on 5 problems at L6.

### 8B: Opus (Day 5, ~$225)

`python -m src.cli run --models anthropic`

Same monitoring. **Critical**: all 30 problems at each level must complete within 5 minutes (Anthropic cache TTL). Dynamic batch sizing handles this.

**Gate**: All 420 core cells + 20 diagnostic cells complete. Total spend ~$295 (within $317 budget). L0 accuracy matches calibration.

---

## Phase 9: Analysis

**Day 6 · ~5 hours · 5 files**

All analysis files are independent — build in parallel.

| File | Purpose |
|---|---|
| `src/analysis/glmm.py` | Per-model: correct ~ context_tokens + (1\|problem_id). Joint: + model interaction. Quadratic term I(context_tokens^2). Extended sensitivity: add (1\|level) random effect (DESIGN.md Section 9.2). Report: ORs with 95% CIs, exact p-values, AIC/BIC, convergence status, random-effects variance. Both absolute and relative degradation per model (DESIGN.md Section 9.6). |
| `src/analysis/trend.py` | Cochran-Armitage, contrast weights [0,50,100,250,500,750,950], one-sided, alpha=0.025 |
| `src/analysis/pairwise.py` | McNemar's for each (L0 vs Ln), 6 comparisons, Bonferroni alpha=0.0083 |
| `src/analysis/plots.py` | 5 plots: accuracy curve, per-category facets, problem heatmap, latency curve, OR forest plot |
| `tests/test_analysis.py` | Synthetic data: no-effect → p>0.05, strong-effect → detected. Verify contrast weights. |

**Gate**: All modules run on real data. GLMM converges. Plots generated. Results internally consistent.

---

## File Count Summary

| Phase | New Files | Cumulative |
|---|---|---|
| 0: Scaffold | 5 | 5 |
| 1: Preflight + infra | 6 | 11 |
| 2: Config + infra | 14 | 25 |
| 3: Scoring | 6 | 31 |
| 4: Providers | 5 | 36 |
| 5: Filler + problems | 8+ | 44+ |
| 6: Runner + CLI | 3 | 47+ |
| 9: Analysis | 5 | 52+ |

---

## Verification: End-to-End Dry Run

Before any real API spend beyond preflight ($0.20), verify the full pipeline:

```bash
# 1. Preflight (live, $0.20)
python3 src/preflight.py

# 2. Validate everything
python3 -m src.cli validate

# 3. Dry run (no API calls)
python3 -m src.cli run --dry-run
python3 -m src.cli run --dry-run --preset quick

# 4. Mock integration test (run in test suite)
python3 -m pytest tests/ -v

# 5. Calibration (live, ~$17)
python3 -m src.cli calibrate
python3 -m src.cli calibrate --precheck
```

Only after all five pass → proceed to full experiment execution.

---

## Implementation Notes (cross-checked against DESIGN.md)

### Dependency rule: scoring must not import config

`build_scorer_map()` in `scoring/__init__.py` must take simple arguments `(default: str, overrides: dict[str, str])`, NOT a `ScoringConfig` object. The runner extracts the values from config and passes them as primitives. This keeps scoring independent of the config module per the dependency rules in Section 10.1b.

### Files in DESIGN.md not in core plan (future extensions, skip for now)

| File | Reason to skip |
|---|---|
| `src/providers/openai.py` | Future model extension |
| `src/fillers/conversation.py` | Extension 13.2 (budget-contingent) |
| `src/fillers/synthetic.py` | Control filler (future) |
| `src/scoring/llm_judge.py` | Excluded from primary experiment by design |
| `filler/conversation/` | Extension 13.2 |
| `filler/code/` | Future filler strategy |

### Minor file included in design doc, add during relevant phase

| File | Phase | Note |
|---|---|---|
| `filler/wikipedia/README.md` | 5A | Download/curation instructions |
| `results/run_config.json` | 6 (runtime) | Written by runner at start of run() — level permutations + config snapshot |

### Key implementation gotchas

1. **Anthropic cache TTL is 5 minutes**. All 30 problems at a level must complete within this window. At L6 (950K tokens), dynamic batch size should be 3-5 concurrent calls. If a batch takes >60 seconds, reduce concurrency.

2. **Google CachedContent minimum is 32,768 tokens**. At L1 (50K tokens), the cache will work. At L0 (0 tokens), there's no filler to cache — provider should skip prepare_cache() and send uncached.

3. **`problem_position` tracking**: The orchestrator must `enumerate(shuffled)` BEFORE batching to capture each problem's position in the shuffled order. Don't lose the global index when splitting into batches.

4. **L0 filler_block is NOT empty**: It contains the empty delimiters (`---BEGIN REFERENCE---\n---END REFERENCE---`) to keep prompt structure identical across levels. This avoids a format confound.

5. **Filler cache key includes provider name**: Different tokenizers produce different truncation points for the same target token count. Cache at `filler/.cache/{strategy}_{target}_{provider}.txt`.

6. **Checkpoint is shared across runs**: A new run with the same config skips completed cells from previous runs. The `run_id` only scopes the raw JSON output directory, NOT the checkpoint. This is correct — it enables resume-after-crash without re-spending.

7. **Non-determinism diagnostic**: Add to experiment config as optional:
   ```yaml
   diagnostic:
     enabled: true
     level: 950000        # L6
     extra_reps: 2
     problem_count: 5     # randomly selected
   ```
   The runner checks this after completing the normal L6 pass (while cache is still warm) and runs extra reps on the random subset. Results go into the same CSV with `repetition > 1`.

8. **Google genai SDK**: The design uses `google.generativeai`. Verify the import path matches the installed package (`google-generativeai` on PyPI). The newer `google-genai` package has a different API surface — use whichever the preflight validated against.
