# Context Window Drift: Experimental Design

## Does LLM Reasoning Degrade as Context Fills Up?

**Version**: 1.9 (statistical methodology overhaul — GLMM primary analysis, simulation-based power analysis, non-determinism diagnostic, level randomization, filler shuffling, pre-registration commitment)
**Date**: 2026-04-08
**Budget**: ~400 EUR (~$430 USD)
**Models under test**: Claude Opus 4.6 (Anthropic), Gemini 3.1 Pro (Google)
**Gemini 3.1 Pro**: Released Feb 19, 2026. 1M context, 65K output, 2x+ reasoning over 3.0 Pro, #1 on 12/18 benchmarks.

---

## 1. Executive Summary

We design a controlled experiment to measure whether LLM reasoning accuracy declines as the context window fills from 0% to ~95% capacity. Both models support 1M token contexts. We use a repeated-measures design (same 30 problems at every fill level) across 7 context levels, with automated binary scoring. Prompt caching makes this feasible within a 400 EUR budget.

**If reasoning degrades**: we characterize the curve (linear, threshold, logarithmic) and compare architectures.
**If reasoning holds**: we have evidence that 1M-context models maintain quality under load — valuable for production architecture decisions.

---

## 2. Research Questions & Hypotheses

### Primary question
Does filling the context window with prior content reduce a model's ability to solve reasoning problems presented at the end of the context?

**Scope clarification**: The primary experiment fills context with *irrelevant* prose (non-STEM Wikipedia). This isolates the effect of context *length* from context *relevance* — a deliberate trade-off. A positive finding means context length alone degrades reasoning. A null finding means length alone doesn't — but does not rule out degradation when context is semantically entangled with the task (prior conversation turns, relevant documents). The conversation-filler extension (Section 13.2) partially addresses this generalizability gap.

### Hypotheses

| ID | Hypothesis | Confirmed if... |
|----|-----------|-----------------|
| H1 | Accuracy decreases as context length increases | Significant negative coefficient on `context_tokens` in GLMM (Section 9.1) |
| H2 | Degradation curve differs between Opus 4.6 and Gemini 3.1 Pro (different architectures, both 1M context) | Significant model x context_length interaction term |
| H3 | Degradation varies by task type (math vs logic vs code) | Significant task_type x context_length interaction |
| H0 | No relationship between context length and accuracy | No significant effects in any analysis |

### Effect size thresholds

| Drop from baseline | Interpretation |
|-------------------|----------------|
| < 5% | No meaningful degradation |
| 5-15% | Mild degradation |
| 15-30% | Significant degradation |
| > 30% | Severe degradation |

---

## 3. Experimental Design

### 3.1 Design type

**Repeated-measures within-subject**. Every problem appears at every context level. Each problem is its own control. This maximizes statistical power per API dollar — we detect effects from paired changes, not between-group variance.

### 3.2 Independent variables

#### Context fill level (7 levels)

| Level | Tokens consumed | % of 1M | Rationale |
|-------|----------------|---------|-----------|
| L0 | ~500 | 0% | Baseline — model at peak capacity |
| L1 | 50,000 | 5% | Short session |
| L2 | 100,000 | 10% | Moderate conversation |
| L3 | 250,000 | 25% | Extended work session |
| L4 | 500,000 | 50% | Half capacity |
| L5 | 750,000 | 75% | Heavy usage |
| L6 | 950,000 | 95% | Near-maximum (leave room for problem + output) |

Seven levels enables curve fitting. Dense at the high end where we expect the most informative signal (if degradation exists, it's more likely to appear when approaching limits).

#### Model (2 levels)

| Model | Provider | Context window | Input pricing |
|-------|----------|---------------|--------------|
| Claude Opus 4.6 | Anthropic | 1M tokens | $15/M (base), $1.875/M (cached) |
| Gemini 3.1 Pro | Google | 1M tokens | $2/M (<=200K), $4/M (>200K), $0.20-0.40/M (cached) |

### 3.3 Dependent variables

**Primary**: Binary accuracy (correct / incorrect) on each of 30 problems.

**Secondary** (collected but not primary analysis):
- **Output token count**: Does the model become more verbose or terse?
- **Time to first token (TTFT)**: Does latency increase with context?
- **Total generation time**: End-to-end response latency.
- **Refusal/hedging rate**: Does the model say "I'm not sure" more often?
- **Reasoning trace coherence**: Qualitative review of chain-of-thought on a subsample.

### 3.4 Controls

| Variable | How controlled |
|----------|---------------|
| Problem difficulty | Same 30 problems at every level (repeated measures) |
| Task position | Always at the END of context (most favorable recency position) |
| Filler content | Same corpus for both models at each level |
| Sampling | temperature=0, top_p=1.0 for both models |
| Output budget | max_tokens=2048 for both |
| Extended thinking | OFF for both (eliminates thinking-budget confound) |
| Prompt format | Identical template (see Section 6) |
| Level presentation order | Randomized per model (prevents time-of-day confound — see Section 10.9) |
| Filler article ordering | Different random permutation per level (prevents level-specific content priming — see Section 5.2) |

---

## 4. Task Battery: 30 Problems

### 4.1 Category breakdown

| Category | Count | Target baseline accuracy | Scoring |
|----------|-------|------------------------|---------|
| Math reasoning | 10 | 60-80% | Exact numerical match |
| Logic & constraint satisfaction | 10 | 60-80% | Exact match (MCQ or structured answer) |
| Code debugging | 10 | 60-80% | Exact output match |

30 problems gives us enough power for the primary analysis (all 30 pooled) and exploratory per-category analysis (10 per category).

#### Why these three categories

Each category tests a distinct cognitive skill while satisfying all design constraints (objective ground truth, self-contained, deterministically scorable):

| Category | Cognitive skill tested | Why it's in | Ground truth source |
|----------|----------------------|-------------|-------------------|
| **Math reasoning** | Sequential computation — chain 3-8 dependent steps where one error cascades | Purest test of sustained logical reasoning under cognitive load | Mathematical derivation, verified by symbolic computation |
| **Logic/deduction** | Constraint propagation — hold multiple constraints, eliminate possibilities | Tests deductive reasoning without any numerical computation | Exhaustive case analysis, constraint satisfaction check |
| **Code tracing** | State tracking — mentally execute code, track variable mutations, follow control flow | Different cognitive channel: procedural rather than declarative reasoning | Actual program execution |

These three categories **triangulate "reasoning"** from different angles. If all three degrade with context length, we have strong evidence for a general reasoning decline. If only one degrades, we learn something more interesting: which cognitive skills are context-sensitive.

#### Categories considered and rejected

| Category | Why rejected |
|----------|-------------|
| **Physics** | Confounds reasoning ability with domain knowledge. If Opus knows more electromagnetism than Gemini, accuracy differences reflect knowledge gaps, not reasoning degradation. Also violates the self-contained principle — requires knowing F=ma, conservation laws, etc. |
| **Business/strategy** | **No objective ground truth.** Any answer can be argued as valid. Would require LLM-as-judge (circular — see Section 4.6) or human experts ($3-5/evaluation × 420+ evaluations = over budget). |
| **Reading comprehension** | Confounds reasoning with attention/retrieval. If accuracy drops, is the model reasoning worse or simply failing to attend to the passage at the end of a long context? Tests a different thesis. |
| **Spatial reasoning** | Hard to encode in text without ambiguity. Diagram-based problems are not representable in a text-only API call. Potentially viable in future with multimodal extensions. |
| **Analogical reasoning** | "A is to B as C is to ?" — difficult to make objectively scorable at moderate difficulty. Either trivially easy (ceiling effect) or subjectively ambiguous. |
| **Causal reasoning** | Can be formalized with causal graphs, but in practice tends toward ambiguous answers. Would require carefully constructed formal causal structures — possible future extension. |

### 4.2 Difficulty calibration

**Critical step before the main experiment.** Run all 30 problems at L0 on both models (cost: ~$3 — dominated by Opus output at $75/M). Target: 60-80% baseline accuracy per category.

- Calibration is **joint across both models** (same 30 problems must be used for both, since this is a within-subject design)
- Per-problem threshold: keep if **both** models score between 40-90% individually
- If either model scores > 90%: problem is too easy for that model, replace with harder variant
- If either model scores < 40%: problem is too hard for that model, replace with easier variant
- Per-category target: average accuracy across both models in the 60-80% range
- The sweet spot (60-80%) gives maximum room to detect both improvement and degradation

**Adversarial pre-check** (after calibration, before main experiment):
- Run each problem at L0 on both models with 5 repetitions (temperature=0, so should be deterministic — the 5 reps detect any non-determinism)
- If a model **consistently** produces a different answer than our ground truth: investigate. The model may have found an ambiguity in the problem statement, or our ground truth may be wrong.
- If both models consistently get it wrong: the problem is likely too hard or ambiguous — replace it.
- If one model gets it right and the other doesn't: acceptable asymmetry (this is what calibration thresholds handle).
- Cost: 30 problems × 5 reps × 2 models = 300 calls. Per call: ~500 input + ~1,000 output tokens. Opus dominates: 150 calls × ($0.0075 input + $0.075 output) = ~$12. Gemini: ~$2. Total: **~$14**. Expensive but cheap insurance — two wrong ground truths were caught in the v1.1→1.2 audit; a wrong ground truth invalidates every cell using that problem ($9-19 wasted per problem).

### 4.3 Problem design principles

1. **Objectively scorable** — no subjective judgment, no LLM-as-judge needed
2. **Novel or uncommon** — avoid famous competition problems likely in training data
3. **Self-contained** — all necessary information in the problem statement (no external knowledge required beyond basic math/programming)
4. **Single correct answer** — no ambiguity in grading
5. **Moderate chain-of-thought** — requires 3-8 reasoning steps (not trivial, not impossibly long)
6. **Domain-knowledge independent** — solving the problem requires only basic math (arithmetic, algebra, combinatorics) or the ability to read Python. No physics, chemistry, history, law, or other domain expertise that could confound reasoning ability with knowledge retrieval. This isolation is critical: if context filling interferes with a model's ability to recall F=ma, we'd be measuring retrieval degradation, not reasoning degradation — a different thesis.

### 4.3b Difficulty calibration for SOTA 2026 models

The 60-80% target baseline accuracy is harder to hit than it sounds. SOTA models in 2026 (Opus 4.6, Gemini 3.1 Pro) score 95%+ on standard textbook problems. If baseline accuracy is 95%, even a 15% degradation (95%→80%) flips only ~4 problems out of 30 — statistically undetectable by McNemar's test. **Problems must be hard enough that models fail 20-40% of the time at baseline.**

#### What SOTA models find easy (>90% — avoid)

| Category | Easy problem types | Why they're too easy |
|---|---|---|
| Math | Single-technique combinatorics, basic probability, simple algebra | One formula, 2-3 steps, extensively in training data |
| Logic | 4-entity puzzles, 3-person Knights & Knaves, simple scheduling | Small search space collapses in ~5 linear deductions |
| Code | Famous algorithm bugs (LeetCode top 100), simple off-by-one in short loops | Pattern-matched from training data rather than traced |

#### What hits 60-80% (target)

| Category | Target difficulty | Key characteristics |
|---|---|---|
| Math | **4-6 dependent computation steps chaining 2+ techniques** | Recurrence + modular arithmetic, counting + inclusion-exclusion, algebra + number theory. An error at step 3 propagates to the final answer. |
| Logic | **5+ entities, 8+ constraints, requires holding 2-3 open hypotheses simultaneously** | Multiple case branches where constraint propagation depth ≥ 3 before contradiction. Not solvable by linear deduction alone. |
| Code | **Original functions (not famous algorithms), 3+ mutable variables, bug requires tracing 4+ iterations** | The bug's effect is non-obvious — it doesn't crash, it produces a plausible but wrong result. No contamination from LeetCode/HackerRank. |

#### Red flags during problem design

- If you can solve it in your head in under 30 seconds → too easy
- If the problem type has a Wikipedia article → high contamination risk
- If the answer is a small integer or yes/no → guessable (large answer space preferred)
- If the problem has only one technique → models will pattern-match it
- If the code bug is a famous pattern (null pointer, index out of bounds) → too recognizable

### 4.4 Example problems by category

All examples below are at the target 60-80% baseline difficulty for SOTA 2026 models. Each requires 4-6 dependent reasoning steps and chains multiple techniques. Ground truths are verified by computation (math), exhaustive case analysis (logic), and actual execution (code).

#### Math reasoning

```
Problem M1: A sequence is defined by a₁ = 2, a₂ = 5, and
aₙ = 3aₙ₋₁ - 2aₙ₋₂ for n ≥ 3.
What is the remainder when a₁₀ is divided by 7?

Ground truth: 2
Derivation:
  1. Characteristic equation: x² - 3x + 2 = 0 → (x-1)(x-2) = 0
  2. General solution: aₙ = A + B·2ⁿ
  3. Initial conditions: A + 2B = 2, A + 4B = 5 → B = 3/2, A = -1
  4. Closed form: aₙ = -1 + 3·2^(n-1)
  5. a₁₀ = -1 + 3·512 = 1535
  6. 1535 mod 7 = 2
Verification: Direct computation confirms a₁₀ = 1535. Mod 7 residues
cycle with period 3: {2, 5, 4, 2, 5, 4, ...}.
Scoring: exact match on integer
Estimated baseline: 65-75% (chains recurrence → closed form → modular arithmetic)
```

```
Problem M2: In how many ways can you distribute 15 identical balls into
4 distinct boxes such that no box contains exactly 3 balls?

Ground truth: 508
Derivation (inclusion-exclusion):
  1. Total without restriction: C(18,3) = 816 (stars and bars)
  2. At least 1 box has exactly 3: C(4,1)·C(14,2) = 4·91 = 364
  3. At least 2 boxes have exactly 3: C(4,2)·C(10,1) = 6·10 = 60
  4. At least 3 boxes have exactly 3: C(4,3)·1 = 4
  5. All 4 have exactly 3: impossible (4×3 = 12 ≠ 15)
  6. Answer: 816 - 364 + 60 - 4 = 508
Verification: Brute-force enumeration of all (a,b,c,d) with a+b+c+d=15
and none equal to 3 confirms 508.
Scoring: exact match on integer
Estimated baseline: 55-70% (chains stars-and-bars → 4-term inclusion-exclusion)
```

#### Logic & constraint satisfaction

```
Problem L1: Five friends — Anna, Ben, Clara, Dan, Elena — each live on a
different floor (1-5) of an apartment building and each own a different
pet (cat, dog, fish, parrot, hamster).

Constraints:
1. The person on floor 3 owns the fish.
2. Anna lives on a higher floor than Ben but lower than Elena.
3. Clara does not live on floor 1 or floor 5.
4. The dog owner lives exactly two floors above the cat owner.
5. Dan lives on floor 1 or floor 5.
6. Ben does not own the parrot or the hamster.
7. The parrot owner lives on an odd-numbered floor.
8. Clara and Dan are not on adjacent floors.
9. Anna does not own the fish.
10. The hamster owner lives on a higher floor than the parrot owner.

Who lives on each floor and what pet do they own?

Ground truth: Floor 1=Dan(parrot), Floor 2=Ben(cat), Floor 3=Clara(fish),
             Floor 4=Anna(dog), Floor 5=Elena(hamster)
Derivation:
  - Dan∈{1,5} (C5). Case Dan=5: Elena needs floor>Anna>Ben → Elena∈{3,4}
    → all sub-branches contradict (C6 or C3). So Dan=1.
  - C8: Clara not adjacent to Dan(1) → Clara≠2, combined with C3: Clara∈{3,4}.
  - C2: Ben<Anna<Elena. Ben∈{2,3}, Anna∈{2,4}.
  - Ben=2 → Anna=4 → Elena=5 → Clara=3 (only remaining).
  - C1: Clara(floor 3)=fish. C4: dog-cat pair, only valid: cat=2,dog=4.
    Ben=cat, Anna=dog. C10: hamster>parrot → Dan(1)=parrot, Elena(5)=hamster.
  - Ben=3 → Ben=fish(C1), then Anna=4,Elena=5,Clara=2 → C8 violated. Dead.
Verification: All 10 constraints checked. Solution is unique (exhaustive
case analysis shows all other branches contradict).
Scoring: exact match on all 5 floor-person-pet assignments
Estimated baseline: 60-75% (5 entities, 10 constraints, multi-branch case analysis)
```

```
Problem L2: Four people — W, X, Y, Z — are each either a Truth-teller
(always tells the truth) or a Liar (always lies).

W says: "X is a Liar."
X says: "Exactly two of us are Truth-tellers."
Y says: "Z is a Truth-teller."
Z says: "W is a Truth-teller."

Determine the type of each person.

Ground truth: W=Truth-teller, X=Liar, Y=Truth-teller, Z=Truth-teller
Derivation:
  - Case W=T: X=Liar (W's statement). "Exactly 2 T" is false → count≠2.
    Sub-case count=1 (only W): Z=L → Z says "W is T" must be false →
    W=L, contradiction. Sub-case count=3 (W,Y,Z all T): Y says "Z is T"
    true ✓, Z says "W is T" true ✓. Valid.
  - Case W=L: X=T (W's statement false). "Exactly 2 T" is true → need
    exactly 1 more T from {Y,Z}. If Y=T: Y says "Z is T" must be true,
    but Z=L. Contradiction. If Z=T: Z says "W is T" must be true, but
    W=L. Contradiction. Both fail.
Verification: Exhaustive check of all 16 assignments confirms exactly one
valid solution (Case 5 of 16).
Scoring: exact match on all four types
Estimated baseline: 60-75% (4 people, requires case analysis with count constraint)
```

#### Code tracing

```
Problem C1: What is the output of the following call?

def group_consecutive(nums):
    """Groups consecutive numbers into sublists."""
    if not nums:
        return []
    groups = []
    current = [nums[0]]
    for i in range(1, len(nums)):
        if nums[i] == nums[i-1] + 1:
            current.append(nums[i])
        else:
            groups.append(current)
            current = [nums[i]]
    return groups  # Bug: last group never appended

print(group_consecutive([1, 2, 3, 7, 8, 10]))

Ground truth: [[1, 2, 3], [7, 8]]
Derivation: The loop processes [1,2,3] as consecutive (current=[1,2,3]),
hits 7 (non-consecutive, appends [1,2,3] to groups, current=[7]),
processes 8 (consecutive, current=[7,8]), hits 10 (non-consecutive,
appends [7,8], current=[10]). After the loop, current=[10] is never
appended. Return: [[1, 2, 3], [7, 8]].
Correct output (with fix: groups.append(current) before return):
[[1, 2, 3], [7, 8], [10]]
Verification: Executed in Python 3.12.
Scoring: exact match on output list
Estimated baseline: 65-80% (original code, classic fence-post bug, 5 iterations)
```

```
Problem C2: What is the output of the following call?

def compress(s):
    """Compress consecutive repeating chars: 'aaabbc' -> 'a3b2c1'"""
    if not s:
        return ""
    result = []
    count = 1
    for i in range(1, len(s)):
        if s[i] == s[i-1]:
            count += 1
        else:
            result.append(s[i-1] + str(count))
            count = 0  # Bug: should be count = 1
    result.append(s[-1] + str(count))
    return "".join(result)

print(compress("aaabbcddd"))

Ground truth: "a3b1c0d2"
Derivation: First group 'aaa' is counted correctly (count starts at 1,
incremented to 3). On each group boundary, count resets to 0 instead
of 1, so the first character of each subsequent group is not counted:
'bb' → count goes 0→1 = "b1" (should be 2), 'c' → count stays 0 = "c0"
(should be 1), 'ddd' → count goes 0→1→2 = "d2" (should be 3).
Correct output (with fix: count = 1): "a3b2c1d3"
Verification: Executed in Python 3.12.
Scoring: exact match on output string
Estimated baseline: 60-75% (original code, subtle reset bug, 8 iterations,
systematic under-counting pattern)
```

### 4.5 Full problem bank

The complete 30 problems will be stored in `problems/` as structured JSON:

```json
{
  "id": "M1",
  "category": "math",
  "difficulty": "medium-hard",
  "problem": "A sequence is defined by a₁ = 2, a₂ = 5, and aₙ = 3aₙ₋₁ - 2aₙ₋₂ for n ≥ 3. What is the remainder when a₁₀ is divided by 7?",
  "answer": "2",
  "answer_variants": ["2"],
  "scoring": "exact_integer"
}
```

Each problem is validated by running it at L0 before the experiment begins.

### 4.6 Scoring methodology: why deterministic, no judges

The core trade-off: **measurement precision vs. ecological validity**. With only 30 observations per cell, we cannot afford scoring noise — every noisy evaluation erodes statistical power. Deterministic scoring gives us a perfectly clean measurement instrument at zero marginal cost.

| Judging method | Cost per eval | Noise level | Confound risk | Verdict |
|---|---|---|---|---|
| **Exact-match automated** | $0 | Zero | None | **Primary method** |
| **LLM-as-judge** | ~$0.01-0.05 | Medium | Circular: using LLM to judge LLM reasoning | **Excluded** |
| **Human expert panel** | ~$3-5 | Low-medium | Fatigue, inter-rater disagreement, cost | **Excluded (budget)** |
| **Execution-based** | $0 | Zero | None | **Used for code ground truth verification** |

**Why LLM-as-judge is disqualifying for this experiment:**

We are studying whether LLM reasoning degrades with context. Using an LLM to judge another LLM's reasoning introduces a circular dependency. Judge models have known biases (verbosity preference, position bias, self-enhancement). With 30 observations per cell, we cannot separate *scoring noise* from *reasoning signal*. If we observed a 10% accuracy drop, we couldn't distinguish "model reasoned worse" from "judge scored inconsistently on longer/shorter responses."

LLM-as-judge is reserved for the `llm_judge.py` scorer module — available for future open-ended extensions, but excluded from the primary experiment.

**Why human judges are impractical:**

420 evaluations minimum (30 × 7 × 2), up to 1,260 with 3-rep non-determinism handling. At $3-5/evaluation for qualified judges, that's $1,260-$6,300 — far exceeding the entire experiment budget. Inter-rater reliability would require 2+ judges per evaluation, doubling cost. And human fatigue on evaluation 400 would degrade *scoring* quality — ironic for an experiment about cognitive degradation.

**The solution: every problem in the primary battery has exactly one correct answer verifiable by string/number comparison.** This constrains which reasoning tasks we can test (see Section 4.1 rejected categories), but the trade-off is correct: precise measurement of three reasoning types beats noisy measurement of six.

### 4.7 Ground truth verification protocol

Every problem must pass a **three-method verification** before inclusion. The v1.1→1.2 audit caught two wrong ground truths in earlier draft examples — this protocol prevents that class of error.

#### Per-category verification

| Category | Method 1: Derivation | Method 2: Independent computation | Method 3: Cross-check |
|---|---|---|---|
| **Math** | Hand-written step-by-step solution | Python/sympy symbolic computation | Wolfram Alpha (independent system) |
| **Logic** | Hand-written case analysis | Brute-force solver: enumerate all valid assignments, verify exactly one satisfies all constraints | Both models at L0 with 5 reps (adversarial pre-check) |
| **Code** | Hand-trace of execution | Actually run the code in Python 3.12, capture stdout | Assert hand-trace matches execution; also run both models at L0 |

#### Verification-first design approach

Instead of "write a problem, then figure out the answer," work backwards:

1. **Choose the answer** (e.g., 2)
2. **Design a problem that yields it** (linear recurrence with specific initial conditions whose a₁₀ mod 7 = 2)
3. **Verify forward** (solve the problem from scratch, confirm the answer)
4. **Adversarial pre-check** (see Section 4.2) — if a model consistently disagrees with our ground truth, investigate before dismissing the model as wrong

This is more work upfront but eliminates the worst failure mode: running the entire ~$252 experiment and discovering a ground truth was wrong, invalidating every cell that used that problem (~$8 wasted per wrong problem across 7 levels × 2 models).

#### Verification artifacts

Store verification alongside each problem in `problems/*.json`:

```json
{
  "id": "M1",
  "category": "math",
  "problem": "A sequence is defined by a₁ = 2, a₂ = 5, and aₙ = 3aₙ₋₁ - 2aₙ₋₂ for n ≥ 3. What is the remainder when a₁₀ is divided by 7?",
  "answer": "2",
  "answer_variants": ["2"],
  "scoring": "exact_integer",
  "verification": {
    "derivation": "Characteristic eq → closed form aₙ = -1 + 3·2^(n-1) → a₁₀ = 1535 → 1535 mod 7 = 2",
    "computation": "python: a=[0]*11; a[1]=2; a[2]=5; [exec('a[n]=3*a[n-1]-2*a[n-2]') for n in range(3,11)]; a[10]%7 == 2",
    "cross_check": "closed_form: -1 + 3*2**9 = 1535, 1535 % 7 = 2. Mod 7 cycle: {2,5,4} repeating.",
    "adversarial_precheck": {
      "opus_4.6": {"reps": 5, "answers": ["2","2","2","2","2"], "all_correct": true},
      "gemini_3.1_pro": {"reps": 5, "answers": ["2","2","2","2","2"], "all_correct": true}
    }
  }
}
```

### 4.8 Problem generation methodology: novelty and contamination mitigation

#### The contamination threat

If a problem appears in either model's training data, the model "recalls" rather than "reasons." Context filling might not affect recall the same way it affects reasoning — a memorized answer can be produced regardless of context load. This would bias our results toward H0 (no degradation), producing a false negative.

#### Novelty strategies

1. **Parameterized instances** — Use known problem *types* but with novel parameters:
   - Instead of a famous probability problem, generate: "Bag has {a} red, {b} blue, {c} green. Draw {d} without replacement. P(exactly one of each) = ?" with specific values chosen to avoid common examples.
   - Instead of classic Knights & Knaves from Raymond Smullyan's books, generate fresh instances with different statement structures.
   - The *structure* is known (ensures solvability), but the *specific instance* is almost certainly not in training data.

2. **Compositional novelty** — Combine two standard techniques into a single problem:
   - "Find all integers n in [1,100] where n² mod 7 = 2 AND the digit sum of n is prime"
   - Each component is basic; the combination creates a novel problem unlikely to appear in any dataset.

3. **Obfuscated presentation** — Real-world framing of abstract problems:
   - A pigeonhole principle problem framed as a library shelf organization question.
   - A modular arithmetic problem framed as a scheduling constraint.
   - The reasoning is the same but the surface form is novel.

4. **Fresh code for code tracing** — Write original Python functions with hand-crafted bugs. Never use code from LeetCode, HackerRank, or Stack Overflow. The function should be:
   - Short enough to mentally trace (10-20 lines)
   - Contain exactly one bug (off-by-one, wrong operator, missing edge case)
   - Produce a specific, deterministic wrong output on the given test input

#### Contamination checks

- **Web search**: Before finalizing each problem, search for its exact phrasing and key numerical values. If a match appears on math competition sites, educational platforms, or benchmark datasets, redesign.
- **Structural uniqueness**: Ensure no two problems in the battery use the same reasoning technique. (e.g., at most one counting/probability problem, at most one system-of-equations problem). This also diversifies the cognitive skills tested.
- **No benchmark overlap**: Cross-check against GSM8K, MATH, HumanEval, MMLU, ARC, HellaSwag problem sets. If a problem is structurally similar (same type, similar numbers), redesign.

---

## 5. Filler Content

### 5.1 Primary corpus: Wikipedia non-STEM articles

**Source**: English Wikipedia articles on history, geography, arts, sports, biography.

**Why Wikipedia**: Natural prose, factual, abundant, freely available, diverse vocabulary. Non-STEM topics avoid semantic overlap with test problems.

**Excluded topics**: Mathematics, computer science, logic, puzzles, programming languages, statistics — anything that could prime the model for the test tasks.

### 5.2 Construction procedure

1. Download ~200 Wikipedia articles (non-STEM) totaling >1M tokens
2. Concatenate into a single corpus, separated by `\n\n---\n\n`, stored in `filler/wikipedia/source_articles.txt`
3. At runtime, `BaseFiller.generate(target_tokens, tokenizer)` truncates the corpus to the exact target using each provider's own tokenizer (see Section 10.3). This ensures both models receive filler at precisely the same token count despite different tokenization schemes — no fixed filler files needed. **Article ordering is randomly shuffled per level** (seeded with `experiment_seed + level`). This prevents any level-specific content priming — if a particular article happens to prime a test problem, the effect is randomized across levels rather than systematically biasing one level.
4. The runner caches generated filler locally in `filler/.cache/` keyed by `(strategy, target_tokens, provider)` to avoid re-tokenizing on resume.
5. Verify: `BaseFiller.validate()` checks actual token count is within 1% of target after generation.

### 5.3 Filler validation

Before the experiment, send each filler to both models with a simple task ("What is 2+2?") to verify:
- The API accepts the full context
- Response quality isn't obviously broken
- Token counts match expectations

### 5.4 Why not conversation-style filler?

Simulated multi-turn conversation would be more realistic but introduces confounds:
- The model might reference earlier "conversation"
- Turn-taking structure activates different attention patterns than prose
- Generating realistic conversations of arbitrary length is itself an unsolved problem

**Recommendation**: Use neutral prose for the primary experiment. If budget remains after the primary experiment, run a small secondary experiment with conversation-style filler at L0, L4, L6 only to test whether filler type matters.

---

## 6. Prompt Template

### 6.1 Structure

```
[System message]
You are a helpful assistant. Solve the problem at the end step by step.

[User message]
Below is background reference material.

---BEGIN REFERENCE---
{FILLER_TEXT}
---END REFERENCE---

Now solve the following problem. Think step by step, then provide your final
answer on its own line in the exact format shown.

{PROBLEM_TEXT}

Answer format: ANSWER: {expected_format}
```

### 6.2 Format requirements by category

| Category | Answer format | Example |
|----------|--------------|---------|
| Math | `ANSWER: <number or fraction>` | `ANSWER: 2` |
| Logic | `ANSWER: <structured>` | `ANSWER: W=Truth-teller,X=Liar,Y=Truth-teller,Z=Truth-teller` |
| Code | `ANSWER: <output value>` | `ANSWER: [[1, 2, 3], [7, 8]]` |

### 6.3 Parsing

Regex: `r"ANSWER:\s*(.+?)(?:\n|$)"`

If the pattern isn't found in the response, flag for manual review and score as incorrect (conservative scoring).

---

## 7. API Configuration

### 7.1 Parameters

| Parameter | Opus 4.6 | Gemini 3.1 Pro |
|-----------|----------|----------------|
| model | `claude-opus-4-6` | `gemini-3.1-pro` |
| temperature | 0 | 0 |
| max_tokens / maxOutputTokens | 2048 | 2048 |
| top_p | 1.0 | 1.0 |
| extended thinking | disabled | N/A |
| system message | See Section 6 | See Section 6 |

### 7.2 Prompt caching (Anthropic)

**Essential for budget feasibility.** Anthropic's prompt caching stores the filler prefix across API calls.

Implementation:
- Split the user message into **two content blocks**: (1) the filler text block with `cache_control: {"type": "ephemeral"}`, and (2) the problem text block (varies per call). This ensures the filler prefix is cached while each problem triggers a new completion.
- Send all 30 problems at a given level in batches (cache TTL is 5 minutes by default, resets on each cache hit)
- **Concurrency strategy**: send problems in batches of 10, with ~5s between batches, to keep cache warm while respecting rate limits. At L5-L6 (750K-950K tokens), reduce batch size to 3-5 concurrent calls to stay within per-minute token rate limits.
- First call at each level pays cache write price ($18.75/M for cached portion); calls 2-30 pay cache read price ($1.875/M for cached portion). The problem portion (~500 tokens) always pays base input rate ($15/M), which is negligible relative to filler cost.

### 7.3 Context caching (Google)

**Required for Gemini 3.1 Pro (hard prerequisite — see Section 8.3b).** Without caching, Gemini costs $307, putting the experiment $83 over budget. With caching (reads at 10% of base price), Gemini becomes the cheapest component at $46.

Google's Gemini API offers explicit context caching:
- Create a cache object with the filler content
- Reference the cache in subsequent calls
- Cache read cost: $0.20/M tokens (<=200K) or $0.40/M tokens (>200K) — **10% of base input price**
- Cache storage cost: $4.50/M tokens/hour

Implementation:
- Create one explicit `CachedContent` per context level (creation pays base input rate)
- Run all 30 problems referencing the cache (each pays cache read rate)
- Delete cache after all problems complete
- Estimated cache lifetime per level: ~5 minutes (3 batches of 10 concurrent calls × ~60s/batch + cache creation overhead). Budget uses a conservative 15-minute estimate (~$1.07 storage at 950K) for safety margin; actual storage costs may be 3-5x lower.
- At L5-L6, reduce batch size to 3-5 concurrent calls to respect per-minute token rate limits

---

## 8. Budget

### 8.1 Cost model

Each API call costs: `(input_tokens × input_price) + (output_tokens × output_price)`

Assumptions:
- Output per problem: ~1,000 tokens (reasoning + answer)
- Problem prompt: ~500 tokens
- Filler: varies by level

### 8.2 Opus 4.6 — with prompt caching

At each level, call 1 pays cache write rate ($18.75/M); calls 2-30 pay cache read rate ($1.875/M).

| Level | Filler tokens | Call 1 (cache write) | Calls 2-30 (cache read, each) | Total input (30 calls) | Output (30K @ $75/M) | Level total |
|-------|--------------|---------------------|-------------------------------|----------------------|---------------------|----|
| L0 (0) | 0 | $0.01 | $0.01 | $0.30 | $2.25 | $2.55 |
| L1 (50K) | 50,000 | $0.94 | $0.09 | $3.55 | $2.25 | $5.80 |
| L2 (100K) | 100,000 | $1.88 | $0.19 | $7.39 | $2.25 | $9.64 |
| L3 (250K) | 250,000 | $4.69 | $0.47 | $18.32 | $2.25 | $20.57 |
| L4 (500K) | 500,000 | $9.38 | $0.94 | $36.64 | $2.25 | $38.89 |
| L5 (750K) | 750,000 | $14.06 | $1.41 | $54.95 | $2.25 | $57.20 |
| L6 (950K) | 950,000 | $17.81 | $1.78 | $69.43 | $2.25 | $71.68 |
| **Opus total** | | | | | | **~$206** |

### 8.3 Gemini 3.1 Pro — with context caching (required)

Gemini 3.1 Pro's base pricing ($2-4/M input) makes uncached calls expensive. **Context caching is strongly recommended** — cache reads cost only 10% of base input price, plus minor storage costs.

At each level, call 1 creates the cache at base input rate; calls 2-30 read from cache at 10% rate.

| Level | Filler tokens | Call 1 (base rate) | Calls 2-30 (cached, each) | Cache storage (~15 min) | Output (30K tokens) | Level total |
|-------|--------------|-------------------|--------------------------|------------------------|--------------------|----|
| L0 (0) | 0 | $0.001 | $0.001 | $0.00 | $0.36 | $0.39 |
| L1 (50K) | 50,000 | $0.10 | $0.01 | $0.06 | $0.36 | $0.81 |
| L2 (100K) | 100,000 | $0.20 | $0.02 | $0.11 | $0.36 | $1.25 |
| L3 (250K) | 250,000 | $1.00 | $0.10 | $0.28 | $0.54 | $4.72 |
| L4 (500K) | 500,000 | $2.00 | $0.20 | $0.56 | $0.54 | $8.90 |
| L5 (750K) | 750,000 | $3.00 | $0.30 | $0.84 | $0.54 | $13.08 |
| L6 (950K) | 950,000 | $3.80 | $0.38 | $1.07 | $0.54 | $16.43 |
| **Gemini total (cached)** | | | | | | **~$46** |

### 8.3b Why caching is a hard prerequisite (not optional)

Without caching, Gemini 3.1 Pro costs **$307** — making the full experiment impossible at €400:

| Level | Input rate | Input cost/call | 30 calls input | Output (30K tokens) | Level total |
|-------|-----------|----------------|---------------|--------------------|----|
| L0 (0) | $2/M | $0.001 | $0.03 | $0.36 | $0.39 |
| L1 (50K) | $2/M | $0.10 | $3.02 | $0.36 | $3.38 |
| L2 (100K) | $2/M | $0.20 | $6.02 | $0.36 | $6.38 |
| L3 (250K) | $4/M | $1.00 | $30.06 | $0.54 | $30.60 |
| L4 (500K) | $4/M | $2.00 | $60.06 | $0.54 | $60.60 |
| L5 (750K) | $4/M | $3.00 | $90.06 | $0.54 | $90.60 |
| L6 (950K) | $4/M | $3.80 | $114.06 | $0.54 | $114.60 |
| **Gemini total (uncached)** | | | | | **~$307** |

Uncached: $206 (Opus) + $307 (Gemini) = $513 — **$83 over the $430 budget** before calibration or buffer. Cutting to 20 problems would cost $393 for 33% less data. Cutting levels destroys curve fitting. There is no acceptable way to run this experiment without caching. See Section 8.5 for the caching validation gate and fallback chain.

### 8.4 Total budget

**Both models with caching — 30 problems, 7 levels. Non-negotiable.**

Caching is a hard prerequisite, not an optimization. Without it, the experiment exceeds €400 regardless of how many problems or levels are cut (Section 8.3b). The caching validation gate (Section 8.5) must pass before any experiment spending begins.

| Item | USD | EUR (approx) |
|------|-----|------|
| Opus 4.6 (prompt caching) | $206 | ~192 |
| Gemini 3.1 Pro (context caching) | $46 | ~43 |
| Calibration + adversarial pre-check (L0, 5 reps) | $17 | ~16 |
| Non-determinism diagnostic (L6, 2 extra reps × 5 problems × 2 models) | $23 | ~21 |
| Buffer for retries / failures | $25 | ~23 |
| **Total** | **~$317** | **~$295** |
| **Remaining budget** | **~$113** | **~$105** |

Remaining budget covers 1-2 extensions (Section 13): extended thinking (~$50) + needle-in-reasoning (~$40) = $90, leaving $23 for reruns.

### 8.5 Day 0: Caching validation gate

**Before any experiment spending, validate that caching works for both providers.** This is a go/no-go gate. Cost: ~$0.20.

```
python -m src.cli preflight                   # Standalone pre-flight check (Section 10.12)
```

The pre-flight check is a standalone module (`src/preflight.py`) — **not** part of the experiment runner or provider registry. It directly calls each provider's API with a small cached payload and verifies the response metadata confirms cache behavior. This separation means the pre-flight can run before the experiment infrastructure is fully built or tested.

**Validation protocol:**

| Provider | Test | Pass criteria |
|---|---|---|
| **Anthropic** | Send two calls with same `cache_control: ephemeral` prefix (~5,200 tokens — above Opus 4,096 minimum). | Call 2 response shows `cache_read_input_tokens > 0` in usage metadata. |
| **Google** | Create a `CachedContent` object (~34,000 tokens — above Google 32,768 minimum). Send one call referencing it. Delete cache. | `CachedContent.create()` returns a valid cache name. Call shows `cached_content_token_count > 0` in usage. Delete succeeds. |

**If pre-flight fails → do NOT proceed to the experiment.** Follow the fallback chain:

### 8.6 Fallback chain (if caching validation fails)

Ranked by preference. Each preserves full scope (30 problems, 7 levels, both models).

| Priority | Fallback | Action | Estimated cost | Scope preserved? |
|---|---|---|---|---|
| **1** | **Vertex AI** | Switch from Google AI Studio to Vertex AI for the Gemini calls. Same model (`gemini-3.1-pro`), different API surface. Vertex AI has supported context caching longer; may work when AI Studio doesn't. | Same as primary (~$294) | Full 30×7×2 |
| **2** | **Batch APIs** | Both Anthropic and Google offer batch prediction at ~50% discount. Anthropic batch: prompt caching supported within batch jobs. Google batch: uncached but at 50% rate ($154 instead of $307). Trade-off: results return in hours, not seconds. | ~$103 (Opus batch) + ~$154 (Gemini batch) + $42 = **~$299** | Full 30×7×2 |
| **3** | **Wait** | If context caching is "coming soon" for Gemini 3.1 Pro, delay 1-2 weeks. The $261 saved (Section 8.3b) is worth the wait. Re-run pre-flight weekly. | Same as primary (~$294) | Full 30×7×2 |
| **4** | **Model substitution** | Run Opus at full scope. Replace Gemini 3.1 Pro with a cheaper 1M-context model (e.g., Gemini 3.1 Flash if available with 1M context). Changes H2 from "Opus vs Gemini Pro" to "Opus vs Gemini Flash" — different comparison, but complete data on both. | ~$206 + ~$30-60 + $42 = **~$280-310** | Full 30×7×2 (different model) |

**Never**: reduce problems, cut levels, or run uncached Gemini at full base rates. These all produce strictly worse outcomes — more money for less data (Section 8.3b).

### 8.7 Budget risks during experiment execution

| Risk | Impact | Mitigation |
|------|--------|-----------|
| Anthropic cache miss (TTL expires mid-level) | $15/M instead of $1.875/M on missed calls | Parallelize within each level; complete all 30 calls within 5 min |
| Google cache eviction mid-level | $2-4/M instead of $0.20-0.40/M on missed calls | Explicit cache creation + monitor cache TTL; delete after use |
| Excessive output tokens | Higher output cost | Cap max_tokens at 2048; output cost is small relative to input |
| Problems need replacement (calibration) | Extra L0 runs | Budget includes $17 calibration/pre-check allocation |

---

## 9. Statistical Analysis Plan

### 9.1 Primary analysis: GLMM trend test

**Generalized Linear Mixed Model (GLMM)** with binary outcome (logit link), testing whether the `context_tokens` coefficient is significantly negative (one-sided).

**Why GLMM, not Cochran-Armitage**: The same 30 problems appear at every level — a repeated-measures design. Cochran-Armitage assumes independent observations at each level. Ignoring the cross-level correlation from shared problems produces standard errors that are too small, inflating Type I error (false positives). The GLMM properly models problem difficulty as a random intercept, absorbing this correlation.

**Per-model specification:**

```
correct ~ context_tokens + (1|problem_id)
```

**Joint specification (both models):**

```
correct ~ context_tokens * model + (1|problem_id) + (1|problem_id:model)
```

- `context_tokens`: continuous, in units of 100K (uses actual token counts, not ordinal ranks — the unequal spacing between levels is preserved)
- `(1|problem_id)`: random intercept for problem difficulty — a hard problem stays hard across levels
- `(1|problem_id:model)`: allows differential difficulty per model (some problems may be harder for Opus than Gemini)
- Test: one-sided Wald test on `context_tokens` coefficient (β < 0 = degradation)
- Significance threshold: **α = 0.025 per model** (Bonferroni-corrected for 2 primary tests)
- One-sided: gives more power to detect the hypothesized decline, but cannot detect a statistically significant accuracy *increase*. If exploratory analysis suggests an increase, re-run as two-sided.

**Implementation**: `statsmodels.genmod.bayes_mixed_glm` or `pymer4` (Python wrapper for R's `lme4::glmer()`). If convergence issues arise with the full random-effects structure, simplify to `(1|problem_id)` only and document.

### 9.1b Supplementary sensitivity: Cochran-Armitage trend test

As a robustness check, also run the Cochran-Armitage test with **contrast weights proportional to actual token counts**: `[0, 50, 100, 250, 500, 750, 950]`, not default integer scores `[1, 2, ..., 7]`. The unequal spacing matters: the jump from L2→L3 (150K tokens) is 3× the jump from L0→L1 (50K); default integer scores treat them as equal, distorting the dose-response test.

This test ignores the repeated-measures correlation structure, so its standard errors are anti-conservative. If it *also* finds significance despite this limitation, the result is robust to model specification choices. If it finds significance but the GLMM does not (or vice versa), report both and discuss.

- One-sided test (decrease), α = 0.025 per model
- 30 observations per level, 7 ordered levels

### 9.2 Secondary analysis: Effect characterization

**GLMM with interactions and nonlinearity:**

```
correct ~ context_tokens + I(context_tokens²) + model + task_type
        + context_tokens:model + context_tokens:task_type
        + (1|problem_id) + (1|problem_id:model)
```

- `context_tokens²` (quadratic): detects threshold/cliff effects (Scenario C in Section 12). A significant negative quadratic means degradation *accelerates* at high context levels. A significant positive quadratic means degradation decelerates (plateau). This costs one degree of freedom and lets the data reveal curve shape instead of forcing linearity.
- `context_tokens:model`: do models degrade at different rates? (H2)
- `context_tokens:task_type`: do task categories degrade differently? (H3)

**Report odds ratios with 95% confidence intervals.** Example interpretation: "Each additional 100K tokens reduces the odds of a correct answer by 12% (OR = 0.88, 95% CI: 0.79–0.98)." ORs convey both direction and magnitude; raw p-values alone do not.

Three-way interaction (`context_tokens:model:task_type`) omitted from the primary model — with 420 observations, there are only ~10 observations per cell for a given model-level-category combination. Include only if AIC/BIC improvement warrants it.

**Extended sensitivity model**: Add `(1|level)` as an additional random effect to account for within-level non-independence (all 30 problems at a given level share the same filler block). If this term absorbs meaningful variance, report it; if near-zero, the simpler model is adequate.

### 9.3 Pairwise comparisons (exploratory)

**McNemar's test** for each (L0 vs Ln) pair, per model. 30 paired problems.

- Bonferroni correction for 6 comparisons per model: α = 0.05/6 = 0.0083
- **These are exploratory, not confirmatory.** The GLMM (Section 9.1) is the primary test. McNemar's provides intuitive pairwise contrasts for visualization and discussion, but cannot detect effects smaller than ~20-27% (see Section 9.4).

### 9.4 Power analysis

**Simulation-based power analysis for the primary GLMM**, run before calibration data is seen (Day 2).

**Procedure:**
1. Simulate 30 binary problems × 7 levels under a specified degradation curve
2. Assign each problem a random baseline difficulty (logit ~ N(0.85, 0.5), targeting ~70% mean accuracy)
3. Apply the degradation effect: reduce log-odds by β per 100K tokens
4. Generate binary outcomes from the resulting probabilities
5. Fit the GLMM: `correct ~ context_tokens + (1|problem_id)`
6. Record whether the `context_tokens` coefficient is significant at α = 0.025 (one-sided)
7. Repeat 2,000 iterations; power = proportion of significant results

**Estimated detection thresholds (per model, 30 problems, 7 levels):**

| True total decline (L0→L6) | Approximate power | Effect size category (Section 2) |
|---|---|---|
| 5% (70%→65%) | ~25% | Mild — **undetectable** |
| 10% (70%→60%) | ~60% | Mild — marginal |
| 15% (70%→55%) | ~85% | Significant — **adequately powered** |
| 20% (70%→50%) | ~95% | Significant — well powered |

The GLMM trend test is substantially more powerful than McNemar's pairwise (which needs 20-27% drops) because it uses all 7 levels simultaneously and exploits the ordering. **The experiment is adequately powered to detect "significant" (15%+) and "severe" (30%+) degradation, and transparent about its inability to detect mild (5-10%) effects.**

The estimates above are illustrative. Run the actual simulation during Day 2 and commit the precise power curves to `results/analysis/power_simulation.py`.

**McNemar's pairwise power** (for reference — these comparisons are exploratory):

| Baseline | Min detectable drop | Degraded accuracy |
|---|---|---|
| 80% (24/30) | 27% (→53%) | Severe only |
| 70% (21/30) | 23% (→47%) | Severe only |
| 60% (18/30) | 20% (→40%) | Severe only |

### 9.5 Non-determinism diagnostic

Even at temperature=0, LLM outputs can vary across calls (floating-point non-associativity in parallel GPU computation, provider-side routing differences). If non-determinism *increases* with context length, single-rep results at high levels contain uncharacterized noise.

**Protocol** (piggybacked on the main experiment to reuse cached filler):

| Phase | Data source | Extra cost |
|---|---|---|
| L0 | Adversarial pre-check (Section 4.2): 5 reps × 30 problems already available | $0 |
| L6 | During main experiment: 2 extra reps on 5 randomly selected problems while L6 cache is warm | ~$23 |

Total diagnostic cost: **~$23** (dominated by Opus L6 cache reads at $1.78/call).

**Analysis:**
- **Agreement rate**: fraction of multi-rep problems where all reps produce the same extracted answer
- **By level**: compare L0 agreement (from pre-check, 30 problems × 5 reps) vs L6 agreement (5 problems × 3 reps)
- If agreement ≥ 95% at both levels: single-rep design validated — proceed as planned
- If agreement drops significantly at L6: non-determinism increases with context. This is itself a finding. Report it alongside the accuracy analysis and note that observed accuracy differences smaller than the non-determinism rate cannot be attributed to context length alone.

**Decision rule**: If L6 non-determinism ≥ 20% (1+ disagreement in 5 problems), consider adding 2 extra reps for all problems at L5–L6 (cost: ~$90 additional for Opus, ~$20 for Gemini). If budget doesn't allow, report the non-determinism bound as a limitation.

### 9.6 Significance reporting standards

For all analyses, report:
- **Effect sizes with confidence intervals**, not just p-values. The GLMM's odds ratio for `context_tokens` with 95% CI is the primary effect measure.
- **Both absolute and relative degradation** for each model: if Opus drops from 80%→70% and Gemini drops from 60%→50%, both are 10 percentage points absolute but 12.5% vs 16.7% relative. Models with different baselines have different interpretive scales.
- **Exact p-values** (not just "p < 0.05" vs "p > 0.05").
- **Model fit diagnostics**: AIC/BIC for GLMM model comparison, convergence status, random-effects variance estimates.

### 9.7 Visualization

1. **Accuracy curve**: X = context tokens, Y = % correct, separate lines per model. Error bars = 95% Wilson CIs.
2. **Per-category breakdown**: Same as above, faceted by task type.
3. **Heat map**: Problems (rows) × Levels (columns), colored by correct/incorrect. Reveals whether specific problems are sensitive to context.
4. **Latency curve**: X = context tokens, Y = TTFT and total generation time.
5. **Odds ratio forest plot**: GLMM coefficients with 95% CIs for `context_tokens`, `model`, `task_type`, interactions, and quadratic term.

---

## 10. Architecture

### 10.1 Design principles

1. **Config-driven**: Changing models, levels, problems, or filler requires editing YAML — not Python.
2. **Registry pattern**: Each component type (provider, filler, scorer, analyzer) self-registers. Drop a new file in the right folder and reference it by name.
3. **Checkpoint-and-resume**: Every result persisted immediately. Adding a model or level to an existing experiment only runs the delta.
4. **Budget circuit breaker**: Real-time cost tracking. Pauses before exceeding the configured limit.
5. **Composable analysis**: Analysis modules are independent consumers of the result store. Adding a new analysis touches zero experiment code.
6. **Dependency direction**: Imports flow inward toward the composition root (`runner.py`). Shared types live in `types.py` with zero internal imports. Leaf modules (providers, fillers, scorers) import only from their own `base.py` + `types.py` — never from each other or from the runner. Analysis modules import from nothing in `src/` — they read CSV files.

### 10.1b Module dependency rules

```
                         ┌─────────┐
                         │  cli.py │
                         └────┬────┘
                              │
                         ┌────▼────┐
                    ┌────│ runner  │────┐
                    │    └────┬────┘    │
                    │         │         │
              ┌─────▼──┐  ┌──▼───┐  ┌──▼────┐
              │provider│  │filler│  │scorer │
              │registry│  │regis.│  │regist.│
              └───┬────┘  └──┬───┘  └──┬────┘
                  │          │         │
              ┌───▼────┐  ┌──▼───┐  ┌──▼────┐
              │base.py │  │base. │  │base.  │
              └───┬────┘  └──┬───┘  └──┬────┘
                  │          │         │
                  └──────────┼─────────┘
                             │
          ┌──────┬───────┬───▼───┬──────────┬────────┐
          │      │       │       │          │        │
       types  config  prompt  budget  checkpoint  results
          │
     (stdlib only)
```

**Import rules** — enforced by convention, verifiable by import linter:

| Module | May import from | Must NOT import from |
|---|---|---|
| `types.py` | stdlib only | anything in `src/` |
| `config.py` | `types` | providers, fillers, scorers, runner |
| `prompt.py` | `types` | providers, fillers, scorers, runner |
| `providers/base.py` | `types` | fillers, scorers, runner, config |
| `providers/anthropic.py` | `providers/base`, `types`, `anthropic` SDK | fillers, scorers, runner |
| `providers/google.py` | `providers/base`, `types`, `google-genai` SDK | fillers, scorers, runner |
| `fillers/base.py` | stdlib only (uses `callable` for tokenizer) | providers, scorers, runner |
| `fillers/wikipedia.py` | `fillers/base` | providers, scorers, runner |
| `scoring/base.py` | `types` | providers, fillers, runner |
| `scoring/exact.py` | `scoring/base`, `types` | providers, fillers, runner |
| `scoring/structured.py` | `scoring/base`, `types` | providers, fillers, runner |
| `budget.py` | `types`, `checkpoint` | providers, fillers, scorers, runner |
| `checkpoint.py` | stdlib only | anything in `src/` |
| `error_log.py` | stdlib only | anything in `src/` |
| `results.py` | `types` | providers, fillers, scorers, runner |
| `runner.py` | everything above (composition root) | analysis |
| `analysis/*.py` | pandas, scipy, statsmodels, matplotlib | **nothing in `src/`** — reads CSV only |
| `preflight.py` | `anthropic` SDK, `google-genai` SDK | **nothing in `src/`** — standalone |

**Key invariants**:
- No circular imports. Dependency graph is a DAG with `types.py` at the leaf and `runner.py` at the root.
- Providers never import fillers. Fillers never import scorers. Scorers never import providers. They are parallel branches that meet only at the runner.
- Analysis is fully decoupled: it consumes the CSV contract, not Python types. You can rewrite the entire experiment infrastructure without touching analysis, and vice versa.
- Preflight is fully decoupled: it tests raw SDK behavior, not our abstractions. It can run before the rest of the codebase exists.

### 10.2 Repository structure

```
context-window-test/
├── DESIGN.md
│
├── config/
│   ├── experiment.yaml              # Active experiment definition
│   ├── models/
│   │   ├── claude-opus-4-6.yaml     # Provider config + pricing
│   │   ├── gemini-3-1-pro.yaml
│   │   └── _template.yaml           # Copy this to add a new model
│   └── presets/
│       ├── quick.yaml               # 2 levels, 5 problems (pipeline validation)
│       ├── standard.yaml            # 7 levels, 30 problems (primary experiment)
│       └── comprehensive.yaml       # 10 levels, 50 problems, 2 fillers
│
├── problems/
│   ├── math.json                    # 10 problems with ground truth
│   ├── logic.json                   # 10 problems
│   ├── code.json                    # 10 problems
│   └── _schema.json                 # JSON Schema for problem validation
│
├── filler/
│   ├── wikipedia/
│   │   ├── source_articles.txt      # Raw corpus (>1M tokens)
│   │   └── README.md                # Download/generation instructions
│   ├── conversation/                # Synthetic multi-turn conversations
│   └── code/                        # Code repository dumps (future)
│
├── src/
│   ├── __init__.py
│   ├── types.py                     # Shared data types — zero internal imports (Section 10.1b)
│   ├── cli.py                       # Entry point: run / analyze / budget / validate / status
│   ├── runner.py                    # Experiment orchestrator (composition root)
│   ├── config.py                    # YAML → typed config objects (validation + merging)
│   │
│   ├── providers/                   # --- Model providers ---
│   │   ├── __init__.py              # Provider registry + factory
│   │   ├── base.py                  # Abstract BaseProvider
│   │   ├── anthropic.py             # Claude (prompt caching)
│   │   ├── google.py                # Gemini (context caching)
│   │   └── openai.py                # GPT (future)
│   │
│   ├── fillers/                     # --- Context filler strategies ---
│   │   ├── __init__.py              # Filler registry + factory
│   │   ├── base.py                  # Abstract BaseFiller
│   │   ├── wikipedia.py             # Neutral prose from Wikipedia
│   │   ├── conversation.py          # Synthetic multi-turn dialogue
│   │   └── synthetic.py             # Repeated/random text (control)
│   │
│   ├── scoring/                     # --- Answer scoring ---
│   │   ├── __init__.py              # Scorer registry + factory
│   │   ├── base.py                  # Abstract BaseScorer
│   │   ├── exact.py                 # Whitespace-normalized string/list match (code output)
│   │   ├── numeric.py               # Number/fraction comparison (int, float, fraction)
│   │   ├── structured.py            # Key-value assignment matching (logic problems)
│   │   └── llm_judge.py             # LLM-as-judge for open-ended (future)
│   │
│   ├── analysis/                    # --- Statistical analysis ---
│   │   ├── __init__.py
│   │   ├── glmm.py                  # Primary: GLMM trend test + effect characterization
│   │   ├── trend.py                 # Supplementary: Cochran-Armitage trend test
│   │   ├── pairwise.py              # Exploratory: McNemar's paired tests
│   │   ├── power.py                 # Simulation-based power analysis for GLMM
│   │   └── plots.py                 # Accuracy curves, heatmaps, latency, forest plots
│   │
│   ├── budget.py                    # Cost tracking + circuit breaker
│   ├── checkpoint.py                # Persist/resume experiment state (5-tuple key)
│   ├── error_log.py                 # Failed API call recording (JSONL, append-only)
│   ├── results.py                   # Result store (save, query, export)
│   ├── prompt.py                    # Produces PromptParts from template + filler + problem
│   ├── verification.py             # Ground truth verification (sympy, brute-force, pre-check)
│   └── preflight.py                # Standalone caching validation (Section 8.5, 10.12)
│
├── results/                         # --- Output (gitignored except schema) ---
│   ├── .gitkeep
│   ├── raw/{run_id}/{model}/{level}/ # Full API responses, one JSON per cell
│   ├── errors/                      # Failed API calls: exception + cell key + timestamp
│   ├── scored/                      # Scored results as CSV/Parquet (includes raw_file_path column)
│   └── analysis/                    # Plots, tables, statistical output
│
├── tests/
│   ├── test_scoring.py              # Exact (whitespace norm), numeric (int/float/fraction), structured (logic)
│   ├── test_prompt.py               # PromptParts assembly, L0 delimiter handling
│   ├── test_config.py               # YAML loading, preset merging, CLI overrides
│   ├── test_providers.py            # Mock API tests (send, caching, retry/backoff)
│   ├── test_budget.py               # Circuit breaker, cost projection, remaining estimate
│   ├── test_checkpoint.py           # 5-tuple key, atomic save, resume correctness
│   ├── test_error_log.py            # Error recording, deduplication, summary generation
│   ├── test_analysis.py             # GLMM, trend test, pairwise on synthetic data
│   └── test_preflight.py            # Mock SDK tests for cache validation logic
│
├── pyproject.toml                   # anthropic, google-genai, scipy, statsmodels, matplotlib, pandas, pyyaml
└── .env                             # API keys (gitignored)
```

### 10.3 Core interfaces

All shared data types (`PromptParts`, `ProviderResponse`, `BatchFailure`, `ScoredResult`, `ResultRecord`) are defined in `src/types.py` — a leaf module with zero imports from `src/`. They are shown inline below for readability, but the canonical definition lives in `types.py`. This prevents circular imports: providers, scorers, and the runner all import types from one place.

#### PromptParts — Structured prompt for caching

```python
# src/types.py
from dataclasses import dataclass

@dataclass
class PromptParts:
    """Structured prompt that preserves the filler/problem boundary.
    
    This separation is critical for caching: the filler block is cacheable
    (identical across all 30 problems at a given level), while the problem
    block varies per call. Each provider uses this boundary differently:
    - Anthropic: filler_block → content block with cache_control, problem_block → separate content block
    - Google: filler_block was cached via prepare_cache(), problem_block is the user message
    - Non-caching: concatenate filler_block + problem_block into a single string
    """
    system: str                        # System message
    filler_block: str                  # Reference material with delimiters (cacheable)
    problem_block: str                 # Question + instructions (varies per call)
```

`src/prompt.py` produces `PromptParts` from the YAML template + filler + problem. The split point is the `---END REFERENCE---` delimiter. At L0 (no filler), `filler_block` contains just the empty delimiters — keeping prompt structure identical across all levels (avoids a format confound).

#### BaseProvider — Model abstraction

```python
from abc import ABC, abstractmethod

@dataclass
class ProviderResponse:
    text: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    ttft_ms: float
    total_ms: float
    cost_usd: float                    # Self-reported cost for budget tracking
    stop_reason: str                   # 'end_turn'/'stop' (normal) or 'max_tokens' (truncated)
    raw: dict                          # Full API response for debugging

@dataclass
class BatchFailure:
    """Returned by run_batch() for API calls that failed after all retries."""
    problem: Problem
    exception: Exception
    retries: int                       # Number of retries attempted before giving up

class BaseProvider(ABC):
    """One implementation per model provider (Anthropic, Google, OpenAI, ...).
    
    All API methods are async. The runner executes them within an asyncio event loop.
    Each provider implements internal retry with exponential backoff for transient
    errors (429 rate limits, 500/503 server errors). Max 3 retries, base delay 2s.
    Non-retriable errors (400 bad request, 401 auth) raise immediately.
    """

    @abstractmethod
    async def send(self, prompt: PromptParts) -> ProviderResponse:
        """Send a structured prompt and return the response.
        
        The provider is responsible for assembling PromptParts into the
        API-specific format, including caching directives:
        - Anthropic: prompt.filler_block → content block with cache_control: ephemeral,
          prompt.problem_block → separate content block. If prepare_cache() was called,
          the filler block hits the cache automatically.
        - Google: if prepare_cache() created a CachedContent, reference it and send
          only prompt.problem_block as the user message.
        - Non-caching: concatenate filler_block + problem_block into a single user message.
        """

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Count tokens using this provider's tokenizer."""

    @abstractmethod
    def supports_caching(self) -> bool:
        """Whether this provider supports prefix/context caching."""

    @abstractmethod
    async def prepare_cache(self, filler_block: str) -> None:
        """Pre-warm the cache with the filler block (including template delimiters).
        Must match exactly what appears as PromptParts.filler_block in subsequent
        send() calls — otherwise the cached content won't be recognized.
        For Anthropic: stores filler_block internally (ephemeral caching is automatic on send).
        For Google: creates an explicit CachedContent object via API call with filler_block
        as the cached content prefix."""

    @abstractmethod
    async def clear_cache(self) -> None:
        """Clean up any cached content (e.g., delete Google CachedContent)."""

    @abstractmethod
    def pricing(self) -> dict:
        """Return pricing info: input, output, cache_read, cache_write per M tokens."""

    def name(self) -> str:
        """Human-readable model name for result labeling."""
        return self.__class__.__name__
```

#### BaseFiller — Context filling strategy

```python
class BaseFiller(ABC):
    """Generates filler content to consume a target number of tokens."""

    @abstractmethod
    def generate(self, target_tokens: int, tokenizer: callable) -> str:
        """Return text that consumes approximately target_tokens.
        tokenizer is a callable(str) -> int provided by the active provider."""

    @abstractmethod
    def strategy_name(self) -> str:
        """Name for result labeling (e.g., 'wikipedia', 'conversation')."""

    def validate(self, text: str, target_tokens: int, tokenizer: callable) -> bool:
        """Check that generated filler is within 1% of target."""
        actual = tokenizer(text)
        return abs(actual - target_tokens) / max(target_tokens, 1) < 0.01
```

#### BaseScorer — Answer evaluation

```python
@dataclass
class ScoredResult:
    correct: bool
    extracted_answer: str | None       # What was parsed from the response
    expected_answer: str               # Ground truth
    method: str                        # 'exact', 'numeric', 'structured', 'llm_judge'
    notes: str | None                  # e.g., "no ANSWER: line found"

class BaseScorer(ABC):
    """Evaluates a model response against ground truth."""

    @abstractmethod
    def score(self, response_text: str, problem: dict) -> ScoredResult:
        """Extract the answer from response_text and compare to problem ground truth."""

    def extract(self, response_text: str) -> str | None:
        """Default extraction: look for ANSWER: line."""
        match = re.search(r"ANSWER:\s*(.+?)(?:\n|$)", response_text)
        return match.group(1).strip() if match else None
```

#### Scorer implementations — handling format variation

The three scorers handle the distinct failure modes of each category:

- **`numeric`** (math): Parse answer as int, float, or fraction (`fractions.Fraction`). Compare numerically with tolerance for float rounding (`abs(a - b) < 1e-9`). Handles `2`, `2.0`, `2/1`, `-3/2`, `1.5` transparently.

- **`exact`** (code): Normalize whitespace before comparison — strip outer whitespace, collapse internal runs of spaces, remove spaces after `[` and before `]`. This handles `[[1, 2, 3], [7, 8]]` vs `[[1,2,3],[7,8]]`. For string outputs like `"a3b1c0d2"`, strip surrounding quotes. Fall back to `ast.literal_eval()` for structural comparison when both sides parse as Python literals.

- **`structured`** (logic): **Critical for avoiding false negatives.** Logic answers contain key-value assignments in varied formats. The scorer:
  1. Splits the answer on `,` or `;` into individual assignments
  2. For each assignment, extracts a `(key, value)` pair using patterns: `key=value`, `key:value`, `key(value)`, `key is value`
  3. Normalizes: lowercase, strip whitespace, expand abbreviations (`t`→`truth-teller`, `l`→`liar`)
  4. Compares the extracted set of `(key, value)` pairs against ground truth — order-independent
  5. For floor-assignment problems (L1 style), also parses `Floor N=Name(Pet)` patterns
  
  This handles the full range of model output formats for the same correct answer. Without it, a correct answer like `W=T, X=L, Y=T, Z=T` would fail against ground truth `W=Truth-teller,X=Liar,Y=Truth-teller,Z=Truth-teller`.

#### Registry pattern — adding new components

```python
# src/providers/__init__.py
PROVIDER_REGISTRY: dict[str, type[BaseProvider]] = {}

def register_provider(name: str):
    """Decorator to register a provider class by name."""
    def decorator(cls):
        PROVIDER_REGISTRY[name] = cls
        return cls
    return decorator

def get_provider(name: str, config: dict) -> BaseProvider:
    """Instantiate a provider by registry name."""
    if name not in PROVIDER_REGISTRY:
        available = ", ".join(PROVIDER_REGISTRY.keys())
        raise ValueError(f"Unknown provider '{name}'. Available: {available}")
    return PROVIDER_REGISTRY[name](config)

# src/providers/anthropic.py
@register_provider("anthropic")
class AnthropicProvider(BaseProvider):
    ...

# src/providers/google.py
@register_provider("google")
class GoogleProvider(BaseProvider):
    ...

# Fillers use identical registry pattern in their __init__.py

# src/scoring/__init__.py — scorer registry with config resolution
SCORER_REGISTRY: dict[str, type[BaseScorer]] = {}

def register_scorer(name: str):
    def decorator(cls):
        SCORER_REGISTRY[name] = cls
        return cls
    return decorator

def build_scorer_map(default: str, overrides: dict[str, str]) -> dict[str, BaseScorer]:
    """Build a category → scorer mapping. Called once at runner init.
    Takes simple args (not ScoringConfig) to keep scoring independent of config module
    per Section 10.1b dependency rules. The runner extracts values from config:
        build_scorer_map(config.problems.scoring.default, config.problems.scoring.overrides)
    Returns a defaultdict: known categories get their override scorer,
    unknown categories fall back to the default scorer."""
    default_scorer = SCORER_REGISTRY[default]()
    override_scorers = {
        category: SCORER_REGISTRY[scorer_name]()
        for category, scorer_name in overrides.items()
    }
    return defaultdict(lambda: default_scorer, override_scorers)
```

### 10.4 Configuration schema

Everything is driven by YAML. The experiment config references registered components by name.

#### Main experiment config: `config/experiment.yaml`

```yaml
experiment:
  name: "context-drift-v1"
  description: "Measure reasoning degradation across context fill levels"
  budget_limit_usd: 430          # Circuit breaker threshold
  seed: 42                       # For problem shuffle reproducibility
  temperature: 0
  max_output_tokens: 2048
  repetitions: 1                 # Increase for stochastic runs (temp > 0)

levels:                          # Context fill levels in tokens
  - 0
  - 50000
  - 100000
  - 250000
  - 500000
  - 750000
  - 950000

models:
  - name: "Claude Opus 4.6"
    provider: anthropic          # Matches registry key
    model_id: "claude-opus-4-6"
    caching: true
    config_file: config/models/claude-opus-4-6.yaml

  - name: "Gemini 3.1 Pro"
    provider: google
    model_id: "gemini-3.1-pro"
    caching: true
    config_file: config/models/gemini-3-1-pro.yaml

filler:
  strategy: wikipedia            # Matches filler registry key
  source_dir: filler/wikipedia/
  cache_dir: filler/.cache/      # Pre-tokenized filler blocks cached here

problems:
  files:
    - problems/math.json
    - problems/logic.json
    - problems/code.json
  scoring:
    default: exact               # Matches scorer registry key
    overrides:                   # Per-category scorer override
      math: numeric
      logic: structured          # Parses key=value assignments, normalizes, compares as sets
      code: exact                # Whitespace-normalized string/list comparison

prompt:
  system: "You are a helpful assistant. Solve the problem at the end step by step."
  template: |
    Below is background reference material.

    ---BEGIN REFERENCE---
    {filler}
    ---END REFERENCE---

    Now solve the following problem. Think step by step, then provide your
    final answer on its own line in the exact format shown.

    {problem}

    Answer format: ANSWER: {answer_format}

output:
  results_dir: results/
  raw_format: json               # json or jsonl
  scored_format: csv             # csv or parquet
```

#### Model config: `config/models/gemini-3-1-pro.yaml`

```yaml
provider: google
model_id: "gemini-3.1-pro"
context_window: 1000000
max_output: 65536

pricing:                         # Per million tokens
  input: 2.00
  input_long: 4.00              # When prompt > 200K tokens
  output: 12.00
  output_long: 18.00
  cache_read: 0.20
  cache_read_long: 0.40
  cache_storage_per_hour: 4.50
  long_context_threshold: 200000

caching:
  enabled: true
  strategy: explicit             # 'explicit' (Google) vs 'ephemeral' (Anthropic)
  ttl_minutes: 60                # How long to keep cache alive

rate_limits:
  requests_per_minute: 60
  tokens_per_minute: 4000000
  concurrent_requests: 10
```

#### Preset config: `config/presets/quick.yaml`

```yaml
# Override for fast pipeline validation. Use: python -m src.cli run --preset quick
levels: [0, 500000]
problems:
  files:
    - problems/math.json         # Only math (10 problems × 2 levels = 20 calls)
models:
  - name: "Gemini 3.1 Pro"      # Cheapest model only
    provider: google
    model_id: "gemini-3.1-pro"
    caching: true
    config_file: config/models/gemini-3-1-pro.yaml
```

Config merging order: `experiment.yaml` (base) → `preset` (selective override) → `CLI flags` (highest priority). This lets you run `python -m src.cli run --preset quick --levels 0,100000,500000` without editing any file. Presets use full replacement for array fields (`levels`, `models`, `problems.files`) — this is deliberate: a preset that claims "2 levels, 1 model" should mean exactly that, not merge with the base config's 7 levels.

#### Config typing

`config.py` validates YAML and produces typed dataclasses — the runner never accesses raw dicts:

```python
# src/config.py

@dataclass
class ModelConfig:
    name: str
    provider: str                      # Registry key: "anthropic", "google"
    model_id: str
    caching: bool
    pricing: PricingConfig             # Parsed from model config YAML
    rate_limits: RateLimitConfig

@dataclass
class ExperimentConfig:
    experiment: ExperimentMeta         # name, seed, temperature, max_output_tokens, repetitions
    levels: list[int]                  # [0, 50000, ..., 950000]
    models: list[ModelConfig]
    filler: FillerConfig               # strategy, source_dir, cache_dir
    problems: ProblemConfig            # files, scoring (default + overrides)
    prompt: PromptConfig               # system, template
    output: OutputConfig               # results_dir, raw_format, scored_format
    budget_limit_usd: float

def load_config(path: Path, preset: str | None = None, overrides: dict | None = None) -> ExperimentConfig:
    """Load YAML → merge preset → apply CLI overrides → validate → return typed config.
    Raises ConfigError with specific message if validation fails."""
```

This boundary means the runner, providers, and scorers receive typed objects with known fields — no `config["models"][0]["rate_limits"].get("tokens_per_minute", 4000000)` deep-dict navigation.

### 10.5 Orchestrator flow

```python
# src/runner.py — simplified

class ExperimentRunner:
    """Composition root — the only module that imports from all layers."""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.run_id = uuid4().hex[:8]              # Short unique ID for this execution
        self.checkpoint = Checkpoint(config.output.results_dir)
        self.budget = BudgetTracker(config.budget_limit_usd, self.checkpoint)
        self.results = ResultStore(config.output.results_dir, self.run_id)
        self.error_log = ErrorLog(config.output.results_dir)
        self.prompt_builder = PromptBuilder(config.prompt)  # Produces PromptParts

        # Pre-build scorer map — runner extracts simple values from config,
        # scoring module never imports from config (Section 10.1b dependency rules).
        self.scorers: dict[str, BaseScorer] = build_scorer_map(
            default=config.problems.scoring.default,
            overrides=config.problems.scoring.overrides,
        )

    async def run(self):
        problems = load_problems(self.config.problems)
        filler_conditions = resolve_filler_conditions(self.config.filler)
        reps = self.config.experiment.repetitions  # 1 for deterministic, 3 for majority vote

        for model_cfg in self.config.models:
            provider = get_provider(model_cfg.provider, model_cfg)

            for filler_cfg in filler_conditions:
                filler_strategy = get_filler(filler_cfg.strategy)

                # --- Randomize level order (Section 10.9) ---
                for level in randomize_levels(
                    self.config.levels, self.config.seed, model_cfg.name
                ):
                    filler_name = filler_strategy.strategy_name()

                    # --- Skip if already complete ---
                    problem_ids = [p.id for p in problems]
                    if self.checkpoint.is_level_complete(
                        model_cfg.name, level, filler_name, problem_ids, reps
                    ):
                        log.info(f"Skipping {model_cfg.name} @ {level} [{filler_name}]")
                        continue

                    # --- Generate or load cached filler ---
                    filler_text = filler_strategy.generate(level, provider.count_tokens)
                    filler_tokens_actual = provider.count_tokens(filler_text)

                    # --- Build the filler_block (with template delimiters) ---
                    # This is the cacheable prefix, identical for all problems at this level.
                    filler_block = self.prompt_builder.build_filler_block(filler_text)

                    # --- Prepare provider cache (if supported) ---
                    if provider.supports_caching() and model_cfg.caching:
                        await provider.prepare_cache(filler_block)

                    # --- Dynamic batch size based on rate limits ---
                    batch_size = compute_batch_size(level, model_cfg.rate_limits)

                    for rep in range(1, reps + 1):
                        # --- Shuffle problems deterministically per (level, rep) ---
                        shuffled = seeded_shuffle(problems, self.config.seed, level, rep)

                        # --- Send problems in concurrent batches ---
                        for batch in batched(shuffled, size=batch_size):
                            tasks = []
                            for problem in batch:
                                if self.checkpoint.is_done(
                                    model_cfg.name, level, filler_name, problem.id, rep
                                ):
                                    continue

                                # Budget gate (once per batch, not per problem)
                                self.budget.check_or_pause(provider, level, len(tasks))
                                prompt = self.prompt_builder.build(filler_text, problem)
                                tasks.append((problem, provider, prompt, rep))

                            # Run batch concurrently with async semaphore
                            successes, failures = await run_batch(tasks, self.config)

                            # --- Record failures ---
                            for failure in failures:
                                self.error_log.record(
                                    model=model_cfg.name, level=level,
                                    filler=filler_name, problem_id=failure.problem.id,
                                    rep=rep, exception=failure.exception,
                                    retries_attempted=failure.retries,
                                )

                            for result in successes:
                                scorer = self.scorers[result.problem.category]
                                scored = scorer.score(result.response.text, result.problem)

                                record = build_record(
                                    model_cfg, level, filler_name,
                                    filler_tokens_actual, result, scored, rep,
                                    raw_file_path=self.results.record_path(
                                        model_cfg.name, level, result.problem.id, rep
                                    ),
                                )
                                self.results.save(record)
                                self.checkpoint.mark_done(
                                    model_cfg.name, level, filler_name, result.problem.id, rep
                                )
                                self.budget.record(result.response.cost_usd)

                    # --- Clean up cache for this level ---
                    if provider.supports_caching():
                        await provider.clear_cache()

        self.results.export_scored_csv()
        log.info(f"Experiment complete. Run ID: {self.run_id}")
        log.info(f"Total cost: ${self.budget.total_spent:.2f}")
        if self.error_log.has_errors():
            log.warning(f"Failed calls: {self.error_log.count()} — see results/errors/")
            self.error_log.print_summary()


def compute_batch_size(level: int, rate_limits: dict) -> int:
    """Reduce batch size at high context levels to respect tokens_per_minute."""
    tpm = rate_limits.get("tokens_per_minute", 4_000_000)
    tokens_per_call = level + 2048 + 500  # filler + max_output + problem
    max_concurrent = max(1, tpm // tokens_per_call)
    return min(max_concurrent, rate_limits.get("concurrent_requests", 10))


def resolve_filler_conditions(filler_config) -> list:
    """Support both single-strategy and multi-condition filler configs."""
    if hasattr(filler_config, "conditions"):
        return filler_config.conditions
    return [filler_config]  # Wrap single strategy as one-element list
```

### 10.5b Error log

Failed API calls (after all retries exhausted) are recorded to `results/errors/` so that failures are visible, diagnosable, and distinguishable from problems that simply haven't been attempted yet.

```python
# src/error_log.py

@dataclass
class ErrorRecord:
    timestamp: str                     # ISO 8601
    model: str                         # "Claude Opus 4.6"
    level: int                         # 500000
    filler: str                        # "wikipedia"
    problem_id: str                    # "M1"
    rep: int                           # 1
    exception_type: str                # "RateLimitError"
    exception_message: str             # "429: Too Many Requests"
    retries_attempted: int             # 3

class ErrorLog:
    """Records permanently failed API calls. One JSONL file, append-only."""

    def __init__(self, results_dir: Path):
        self.path = results_dir / "errors" / "failures.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._count = 0

    def record(self, model: str, level: int, filler: str,
               problem_id: str, rep: int, exception: Exception,
               retries_attempted: int):
        entry = ErrorRecord(
            timestamp=datetime.utcnow().isoformat(),
            model=model, level=level, filler=filler,
            problem_id=problem_id, rep=rep,
            exception_type=type(exception).__name__,
            exception_message=str(exception),
            retries_attempted=retries_attempted,
        )
        with open(self.path, "a") as f:
            f.write(json.dumps(asdict(entry)) + "\n")
        self._count += 1
        log.error(f"FAILED: {model} @ L{level} {problem_id} rep{rep}: {exception}")

    def has_errors(self) -> bool:
        return self._count > 0

    def count(self) -> int:
        return self._count

    def print_summary(self):
        """Group errors by (model, level) and print counts."""
        errors = [json.loads(line) for line in open(self.path)]
        by_model_level = Counter((e["model"], e["level"]) for e in errors)
        for (model, level), count in sorted(by_model_level.items()):
            log.warning(f"  {model} @ L{level}: {count} failed calls")
```

Failed cells are **not** marked in the checkpoint — so the next `python -m src.cli run` will retry them automatically. The error log is append-only (JSONL), so errors from multiple runs accumulate and you can see the full failure history. If a cell fails in run 1 but succeeds in run 2, the error log has the failure record and `results/raw/` has the success — both are preserved.

### 10.6 Budget circuit breaker

```python
# src/budget.py

class BudgetTracker:
    def __init__(self, limit_usd: float, checkpoint: Checkpoint):
        self.limit = limit_usd
        self.checkpoint = checkpoint  # Needed to estimate remaining calls
        self.spent = 0.0
        self.calls: list[CallRecord] = []

    def record(self, cost_usd: float):
        self.spent += cost_usd
        # ... log call details ...

    def check_or_pause(self, provider: BaseProvider, level: int, batch_size: int):
        """Estimate cost of remaining experiment. If projected total exceeds budget, pause.
        Called once per batch (not per problem) to avoid excessive prompts."""
        estimated_batch = estimate_call_cost(provider, level) * batch_size
        remaining = self._remaining_calls_cost(provider)
        projected = self.spent + estimated_batch + remaining

        if projected > self.limit:
            log.warning(
                f"Budget alert: ${self.spent:.2f} spent, "
                f"${projected:.2f} projected, ${self.limit:.2f} limit"
            )
            if not confirm("Continue? (y/n): "):
                raise BudgetExceeded(self.spent, self.limit)

    def _remaining_calls_cost(self, provider: BaseProvider) -> float:
        """Estimate cost of all remaining cells not yet in checkpoint.
        Uses provider pricing + level info to project, not just a count."""
        # Count uncompleted cells from checkpoint, multiply by estimated per-call cost
        ...

    def summary(self) -> dict:
        """Per-model, per-level cost breakdown."""
        # Group self.calls by model and level
        ...
```

### 10.7 Checkpoint and resume

```python
# src/checkpoint.py

# Checkpoint key: 5-tuple that uniquely identifies one experimental cell.
# Using a 5-tuple (not 3-tuple) from day one so that adding filler conditions
# or repetitions doesn't require checkpoint migration.
CellKey = tuple[str, int, str, str, int]  # (model, level, filler_strategy, problem_id, repetition)

class Checkpoint:
    """Tracks completed cells in a JSON file. Atomic write after each mark."""

    def __init__(self, results_dir: Path):
        self.path = results_dir / ".checkpoint.json"
        self.completed: set[CellKey] = self._load()

    def is_done(self, model: str, level: int, filler: str, problem_id: str, rep: int = 1) -> bool:
        return (model, level, filler, problem_id, rep) in self.completed

    def is_level_complete(self, model: str, level: int, filler: str,
                          problem_ids: list[str], reps: int = 1) -> bool:
        """Takes problem_ids explicitly (not derived internally) so this works
        correctly on the first run when the checkpoint is empty."""
        return all(
            (model, level, filler, pid, r) in self.completed
            for pid in problem_ids
            for r in range(1, reps + 1)
        )

    def mark_done(self, model: str, level: int, filler: str, problem_id: str, rep: int = 1):
        self.completed.add((model, level, filler, problem_id, rep))
        self._save()  # Atomic write: write to .tmp, then os.replace()
```

This means you can:
- Kill the experiment mid-run and resume without re-spending
- Add a new model to `experiment.yaml` and re-run — only the new model executes
- Add a new context level and re-run — only the new level executes
- Add new problems and re-run — only the new problems execute
- Add a filler condition or increase repetitions — only the new cells execute
- The 5-tuple key prevents checkpoint migration if the experiment is extended later

### 10.8 Result record schema

Every result is a flat record with all context needed for analysis:

```python
@dataclass
class ResultRecord:
    # --- Identifiers ---
    experiment_name: str          # "context-drift-v1"
    run_id: str                   # UUID, unique per execution
    timestamp: str                # ISO 8601

    # --- Experiment dimensions ---
    model_name: str               # "Claude Opus 4.6"
    provider: str                 # "anthropic"
    model_id: str                 # "claude-opus-4-6"
    level: int                    # 500000 (target filler tokens)
    filler_strategy: str          # "wikipedia"
    filler_tokens_actual: int     # Actual filler tokens (may differ from level by up to 1%)
    repetition: int               # 1 (for multi-rep experiments; >1 when handling non-determinism)

    # --- Problem ---
    problem_id: str               # "M1"
    problem_category: str         # "math"
    problem_position: int         # Shuffled position within this level (for position analysis)

    # --- Response ---
    raw_response: str             # Full model output (chain-of-thought + answer)
    stop_reason: str              # 'end_turn'/'stop' (normal) or 'max_tokens' (truncated)
    extracted_answer: str | None  # Parsed from ANSWER: line
    correct: bool                 # Scorer verdict
    scorer_method: str            # "numeric"
    scorer_notes: str | None      # e.g., "parsed '2' from response, matches ground truth"

    # --- Telemetry ---
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    ttft_ms: float
    total_ms: float
    cost_usd: float

    # --- File reference ---
    raw_file_path: str                # e.g., "results/raw/a1b2c3d4/claude-opus-4-6/500000/M1_rep1.json"
```

Stored as one JSON file per record in `results/raw/{run_id}/{model}/{level}/{problem_id}_rep{n}.json`. Each JSON file contains both the `ResultRecord` fields **and** the full `ProviderResponse.raw` dict (raw API response with usage metadata, cache stats, safety ratings, etc.) under a `"provider_raw"` key. This ensures the archival record includes everything the provider returned — not just the fields extracted into `ResultRecord`. Each run is self-contained under its `run_id` directory — re-running the experiment produces a new directory rather than overwriting previous results. Exported to a single CSV in `results/scored/` for analysis. The CSV includes `raw_file_path` (so any row can be traced to its full response) and `stop_reason` (so truncated responses can be filtered), but excludes `raw_response` text and `provider_raw` dict to keep the CSV manageable.

### 10.9 Execution strategy

**Model order**: Run Gemini first (cheaper with caching — validates pipeline before spending on Opus).

**Level order**: Randomized per model. At experiment start, generate a random permutation of the 7 levels (seeded with `experiment_seed + model_name`), persist in `results/run_config.json` for reproducibility. This prevents time-of-day confounds — if API performance varies over the hours the experiment runs, the variation is randomized across context levels rather than systematically correlated with them.

**Within a level**: Send problems concurrently in batches. Default batch size is 10, but at L5-L6 (750K-950K tokens), reduce to 3-5 to respect per-minute token rate limits (10 × 950K = 9.5M tokens/batch would exceed most API tiers). The runner dynamically adjusts batch size based on `tokens_per_minute` from model config.

**Checkpointing**: Save each result to disk immediately. If the script crashes, resume from the last incomplete (model, level, filler_strategy, problem_id, repetition) 5-tuple (Section 10.7).

**Rate limits**: Per-provider config in `config/models/*.yaml`. The runner uses an async semaphore bounded by `concurrent_requests` and a token-bucket limiter bounded by `requests_per_minute`. At high context levels, `tokens_per_minute` becomes the binding constraint — the runner estimates per-call token cost and throttles accordingly. With prompt caching, cached tokens may count at a reduced rate against the limit (provider-dependent — verify with each provider's documentation).

### 10.10 CLI interface

```
# --- Experiment execution ---
python -m src.cli run                         # Run full experiment from config/experiment.yaml
python -m src.cli run --preset quick          # Run with preset overrides
python -m src.cli run --models anthropic      # Run only one provider
python -m src.cli run --levels 0,500000       # Override levels from CLI
python -m src.cli run --dry-run               # Show what would run + estimated cost

# --- Pre-experiment validation ---
python -m src.cli preflight                   # Day 0 go/no-go: test caching for both providers (Section 8.5)
                                              # Standalone — no dependency on runner, scorer, or filler
python -m src.cli validate                    # Validate config, problems (incl. verification
                                              # artifacts from Section 4.7), filler, API keys
python -m src.cli calibrate                   # Run L0, 1 rep per model, report baseline accuracy
python -m src.cli calibrate --precheck        # Adversarial pre-check: L0, 5 reps per model (Section 4.2)
                                              # Reports non-determinism + ground truth disagreements
python -m src.cli verify-problems             # Offline: check all problems have 3-method verification
                                              # artifacts, run sympy/brute-force solvers, flag gaps
python -m src.cli power-sim                   # GLMM power simulation (2,000 iterations, Section 9.4)

# --- Budget and monitoring ---
python -m src.cli budget                      # Show spend so far + projection
python -m src.cli budget --breakdown          # Per-model, per-level cost table
python -m src.cli status                      # Live progress: completion %, accuracy so far, errors, budget
                                              # Reads checkpoint + scored results + error log. Example output:
                                              #   Claude Opus 4.6:  L0 ████████ 30/30 (77%)  L4 ████░░░░ 17/30 (65%)
                                              #   Gemini 3.1 Pro:   L0 ████████ 30/30 (73%)  L1 ████████ 30/30 (70%)
                                              #   Errors: 2 (see results/errors/)
                                              #   Budget: $142.30 / $430.00 (33%)

# --- Analysis ---
python -m src.cli analyze                     # Run all analysis modules
python -m src.cli analyze --module glmm       # Run primary GLMM analysis
python -m src.cli analyze --module trend      # Run supplementary Cochran-Armitage

python -m src.cli compare run-1 run-2         # Compare results across experiment runs
```

### 10.11 Extension guide — how to add...

#### A new model (e.g., GPT-5)

1. Create `config/models/gpt-5.yaml` (copy `_template.yaml`, fill in pricing + rate limits)
2. Create `src/providers/openai.py`:
   - Subclass `BaseProvider`
   - Decorate with `@register_provider("openai")`
   - Implement `send()`, `count_tokens()`, `supports_caching()`, etc.
3. Add a model entry in `config/experiment.yaml` under `models:`
4. Run `python -m src.cli run` — checkpoint ensures only GPT-5 calls execute

**No changes to**: runner, config loader, analysis, scoring, filler, CLI.

#### A new context level

1. Add the number to `levels:` in `config/experiment.yaml`
2. Run `python -m src.cli run` — checkpoint runs only the new level

**No changes to**: any code.

#### A new problem category (e.g., spatial reasoning)

1. Create `problems/spatial.json` following `_schema.json`
2. Add it to `problems.files` in `config/experiment.yaml`
3. Optionally add a scorer override: `scoring.overrides.spatial: spatial_match`
4. If a new scorer is needed: create `src/scoring/spatial.py`, register with `@register_scorer("spatial_match")`
5. Run — checkpoint runs only new problems

**No changes to**: runner, provider, filler, analysis (new category appears automatically in per-category breakdowns).

#### A new filler strategy (e.g., code repository dump)

1. Create `src/fillers/codebase.py`:
   - Subclass `BaseFiller`
   - Decorate with `@register_filler("codebase")`
   - Implement `generate()` to concatenate code files to target token count
2. Create `filler/code/` with source material
3. Change `filler.strategy` in config to `"codebase"` (or add a second experiment config)
4. Run

**No changes to**: runner, provider, scoring, analysis.

#### A new analysis module (e.g., per-position accuracy)

1. Create `src/analysis/position.py`:
   - Read from `ResultStore`
   - Analyze whether `problem_position` within a batch correlates with accuracy
   - Output plots/tables to `results/analysis/`
2. Register in `src/analysis/__init__.py`
3. Run `python -m src.cli analyze --module position`

**No changes to**: runner, provider, scoring, filler.

#### A second filler condition in the same experiment

```yaml
# config/experiment.yaml
filler:
  conditions:                    # Run each condition independently
    - strategy: wikipedia
      source_dir: filler/wikipedia/
    - strategy: conversation
      source_dir: filler/conversation/
```

The runner iterates `model × level × filler_condition × problem`. Checkpoint tracks the filler condition as part of the key. Analysis modules gain a `filler_strategy` dimension automatically.

**No changes to**: any code. The runner's `resolve_filler_conditions()` (Section 10.5) handles both single-strategy and multi-condition configs from day one. The 5-tuple checkpoint key (Section 10.7) includes `filler_strategy`, so each condition's cells are tracked independently.

### 10.12 Pre-flight caching validation (standalone)

`src/preflight.py` is a **standalone module** with zero dependencies on the experiment infrastructure (no runner, no scorer, no filler, no checkpoint, no config loader). It reads API keys from `.env` and directly tests each provider's caching API.

**Design rationale**: The pre-flight must run before the experiment architecture is fully built — it's the Day 0 gate (Section 8.5). If it imported from `src/providers/`, a bug in an unfinished provider would block the one check that matters most. Keeping it standalone means it can be written, tested, and run on Day 0 of the timeline while the rest of the codebase is still being developed.

```python
# src/preflight.py — standalone, no imports from src/providers or src/runner

import anthropic
import google.generativeai as genai
import os, sys

# Payload sizes must exceed provider-specific minimum cache thresholds:
#   Anthropic: ~4,096 tokens minimum for Opus prompt caching
#   Google: ~32,768 tokens minimum for CachedContent creation
# Using separate payloads avoids wasting money on Anthropic's $18.75/M cache-write rate.

BASE_TEXT = (
    "The history of cartography traces the development of maps and mapmaking "
    "from ancient times to the modern era. Early maps were carved on clay tablets "
    "in Babylonia around 2300 BCE. Greek scholars such as Anaximander and Eratosthenes "
    "made significant contributions to geographic understanding. Medieval mapmaking "
    "was heavily influenced by religious worldviews, producing the famous mappa mundi. "
    "The Age of Exploration brought dramatic improvements in accuracy and detail. "
)  # ~80 tokens per repetition

ANTHROPIC_PAYLOAD = BASE_TEXT * 65     # ~5,200 tokens (above Opus 4,096 minimum)
GOOGLE_PAYLOAD = BASE_TEXT * 425       # ~34,000 tokens (above Google 32,768 minimum)


def test_anthropic_caching() -> bool:
    """Send two calls with same ephemeral-cached prefix. Verify call 2 is a cache hit."""
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    # Call 1: cache write
    r1 = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=10,
        system="You are a test assistant.",
        messages=[{"role": "user", "content": [
            {"type": "text", "text": ANTHROPIC_PAYLOAD,
             "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "Say OK."}
        ]}]
    )
    write_tokens = r1.usage.cache_creation_input_tokens or 0

    # Call 2: cache read (same prefix)
    r2 = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=10,
        system="You are a test assistant.",
        messages=[{"role": "user", "content": [
            {"type": "text", "text": ANTHROPIC_PAYLOAD,
             "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "Say OK again."}
        ]}]
    )
    read_tokens = r2.usage.cache_read_input_tokens or 0

    print(f"  Anthropic: write={write_tokens}, read={read_tokens}")
    return write_tokens > 0 and read_tokens > 0


def test_google_caching() -> bool:
    """Create an explicit CachedContent, use it in a call, then delete it."""
    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

    # Create cache (must exceed 32,768 token minimum)
    cache = genai.caching.CachedContent.create(
        model="models/gemini-3.1-pro",
        contents=[{"role": "user", "parts": [{"text": GOOGLE_PAYLOAD}]}],
        ttl="300s",
    )
    cache_name = cache.name
    print(f"  Google: cache created — {cache_name}")

    # Use cache
    model = genai.GenerativeModel.from_cached_content(cache)
    response = model.generate_content("Say OK.")
    cached_tokens = response.usage_metadata.cached_content_token_count or 0
    print(f"  Google: cached_tokens={cached_tokens}")

    # Cleanup
    cache.delete()
    print(f"  Google: cache deleted")
    return cached_tokens > 0


def main():
    print("Pre-flight caching validation (Day 0 gate)\n")
    results = {}

    for name, test_fn in [("Anthropic", test_anthropic_caching),
                           ("Google", test_google_caching)]:
        try:
            passed = test_fn()
            results[name] = "PASS" if passed else "FAIL (no cache tokens in response)"
        except Exception as e:
            results[name] = f"FAIL ({type(e).__name__}: {e})"

    print("\nResults:")
    all_pass = True
    for name, status in results.items():
        icon = "OK" if status == "PASS" else "BLOCKED"
        print(f"  [{icon}] {name}: {status}")
        if status != "PASS":
            all_pass = False

    if all_pass:
        print("\nAll providers passed. Proceed with experiment.")
    else:
        print("\nBLOCKED. Do NOT proceed. See Section 8.6 for fallback chain.")
        sys.exit(1)

if __name__ == "__main__":
    main()
```

**Cost**: ~$0.20 (Anthropic: 5K tokens × cache-write $18.75/M + cache-read $1.875/M = ~$0.10. Google: 34K tokens × base $2/M = ~$0.07 + storage + call = ~$0.10). Negligible compared to the $252 experiment it gates.

**No coupling to experiment code**: `preflight.py` imports only the raw provider SDKs (`anthropic`, `google.generativeai`) and `os/sys`. It does not import from `src/providers/`, `src/runner.py`, `src/config.py`, or any other experiment module. If the experiment codebase is empty or broken, `preflight.py` still runs.

---

## 11. Threats to Validity

### 11.1 Internal validity

| Threat | Severity | Mitigation |
|--------|----------|-----------|
| **Problem memorization**: if a problem is in training data, baseline accuracy is inflated | Medium | Parameterized instances, compositional novelty, benchmark cross-check, web search (Section 4.8) |
| **Filler-task interaction**: filler content semantically influences problem-solving | Low | Use non-STEM Wikipedia; verify with "2+2" sanity check across levels |
| **Position-within-batch effects**: first problems in a batch get better attention | Low | Randomize problem order; analyze for position effects post-hoc |
| **Cache artifacts**: caching might change model behavior | Very low | Prompt caching is an inference optimization; does not change the model's view of the prompt |
| **Temperature=0 non-determinism**: even at temp=0, outputs may vary | Medium | Non-determinism diagnostic (Section 9.5): compare agreement at L0 (from adversarial pre-check, 5 reps) vs L6 (2 extra reps on 5 problems). If non-determinism increases with context, report as finding + bound on measurement precision. |

### 11.2 External validity

| Threat | Severity | Mitigation |
|--------|----------|-----------|
| **Filler type**: real usage fills context with conversation, not prose | Medium | Primary experiment uses prose for control; secondary experiment with conversation filler if budget allows |
| **Task type coverage**: only 3 categories may miss modality-specific effects | Medium | Categories deliberately chosen to triangulate reasoning from 3 distinct cognitive channels (sequential computation, constraint propagation, state tracking — see Section 4.1). Physics/business/etc. rejected for principled reasons (Section 4.1). Spatial reasoning is a viable future extension. |
| **Model versions**: results specific to these exact model checkpoints | Low | Record exact model IDs; results may not generalize to future versions |
| **API-level optimizations**: providers may handle long contexts differently at infrastructure level (KV-cache compression, attention sparsification) | Unknown | Cannot control; acknowledge as limitation; this is what we're measuring in practice |

### 11.3 Statistical validity

| Threat | Severity | Mitigation |
|--------|----------|-----------|
| **Repeated-measures correlation**: same 30 problems at every level | High | GLMM with `(1\|problem_id)` random intercept as primary analysis (Section 9.1). Cochran-Armitage (which assumes independence) demoted to supplementary sensitivity check (Section 9.1b). |
| **Multiple comparisons**: 2 primary tests + regression + 12 pairwise tests | Medium | Bonferroni: α=0.025 per model for primary GLMM; α/6 for pairwise McNemar's. Pre-register on OSF before calibration (Section 14). |
| **Small n per category**: 10 problems per category limits per-category power | Medium | Per-category analysis is exploratory, not confirmatory. Three-way interaction omitted from primary model (Section 9.2). |
| **Non-independence within level**: problems at same level share filler context | Medium | Random filler article ordering per level (Section 5.2); `(1\|level)` random intercept in extended GLMM as sensitivity check (Section 9.2). |
| **Non-linearity on logit scale**: threshold effects missed by linear model | Medium | Quadratic term `context_tokens²` in regression (Section 9.2); significant quadratic = evidence for cliff/plateau vs linear decline. |
| **Temperature=0 non-determinism**: uncharacterized noise in single-rep data | Medium | Non-determinism diagnostic (Section 9.5): compare agreement at L0 (from pre-check) vs L6 (2 extra reps on 5 problems). If non-determinism increases with context, report as finding + bound on measurement precision. |

---

## 12. Expected Outcomes & Interpretation Guide

### Scenario A: No degradation (H0 confirmed)

Accuracy is flat (within noise) from L0 through L6 for both models.

**Interpretation**: 1M-context models maintain reasoning quality regardless of context fill. This is good news for long-session use cases.

**Caveats**: We only tested with neutral filler. Conversational filler or adversarial content might still cause degradation.

### Scenario B: Gradual linear degradation

Accuracy declines steadily. Example: 75% at L0, 70% at L3, 60% at L6.

**Interpretation**: There is a "tax" on reasoning per unit of context consumed. Quantify the slope: "each additional 100K tokens costs X% accuracy."

**Practical implication**: For reasoning-heavy tasks, keep context short. Use summarization or context pruning strategies.

### Scenario C: Threshold / cliff effect

Accuracy holds steady until some point, then drops sharply. Example: 75% through L4, then 50% at L5-L6.

**Interpretation**: There is a capacity boundary. Below the threshold, context is essentially free. Above it, reasoning degrades rapidly.

**Practical implication**: Identify the threshold for each model. Use it as a soft limit in production systems.

### Scenario D: Model-dependent degradation

One model degrades significantly, the other holds. Example: Opus flat at 75%, Gemini drops from 75% to 50%.

**Interpretation**: Architecture matters. The more robust model has a better long-context implementation.

**Practical implication**: Model selection guidance for long-context applications.

### Scenario E: Task-dependent degradation

Math degrades but code doesn't (or vice versa).

**Interpretation**: Context load affects some reasoning modalities more than others. Possibly related to working memory requirements of different task types.

**Practical implication**: Task-specific context management strategies.

---

## 13. Extensions (if primary budget allows)

### 13.1 Extended thinking comparison (~$50 additional for Opus)

Run L0 and L6 only, with extended thinking ON (budget_tokens=8192).

**Question**: Can the model "think harder" to compensate for context degradation?

- If L6+thinking matches L0-thinking: thinking compensates fully
- If L6+thinking < L0-thinking but > L6-thinking: partial compensation
- If L6+thinking = L6-thinking: thinking doesn't help

Cost: 2 levels × 30 problems × 1 call = 60 calls. With L6 caching: ~$50 Opus.

### 13.2 Conversation-style filler (~$80 additional)

Replace Wikipedia with synthetic multi-turn conversations at L0, L4, L6 only.

**Question**: Does filler type modulate the degradation effect?

Generate filler with a cheap model (Haiku/Flash). Structure as alternating user/assistant turns on diverse non-STEM topics.

Cost: 3 levels × 30 problems × 2 models. With caching: ~$80.

### 13.3 Needle-in-reasoning test (~$40 additional)

Embed a critical fact in the filler that is REQUIRED to solve the problem. Place it at specific positions (25%, 50%, 75% through the filler). Tests compound effect: retrieval + reasoning under context load.

This is a different experiment (closer to needle-in-a-haystack) but reveals whether long-context degradation compounds when the model also needs to retrieve information.

---

## 14. Execution Timeline

| Day | Activity | Cost | Deliverable |
|-----|----------|------|-------------|
| **0** | **Pre-flight: run `preflight.py`** (Section 10.12). If BLOCKED → follow fallback chain (Section 8.6) before proceeding. This is a hard gate. | ~$0.20 | Go/no-go decision |
| 1 | Curate 30 problems (parameterized instances, compositional novelty); three-method verification per problem; write scoring logic | $0 | `problems/*.json` with verification artifacts, `scorer.py` |
| 2 | Download Wikipedia articles; build filler files; count tokens. **Pre-register** analysis plan on OSF (GLMM specification, α=0.025, one-sided, effect size thresholds). Run GLMM power simulation. | $0 | `filler/*.txt`, OSF pre-registration URL, power curves |
| 3 | Build harness; calibrate problems at L0; adversarial pre-check (5 reps × 2 models). Analyze L0 non-determinism from pre-check data. | ~$17 | `harness.py`, calibrated problem set, L0 determinism report |
| 4 | Run full Gemini experiment; non-determinism diagnostic at L6 (2 extra reps, 5 problems) | ~$50 | `results/raw/{run_id}/gemini-3-1-pro/`, Gemini determinism report |
| 5 | Run full Opus experiment; non-determinism diagnostic at L6 | ~$225 | `results/raw/{run_id}/claude-opus-4-6/`, Opus determinism report |
| 6 | Score all results; run statistical analysis | $0 | `results/scored/`, `results/analysis/` |
| 7 | Write up findings; decide on extensions | $0 | Report document |
| 8+ | Run extensions if budget remains (~$113 available) | ~$20-110 | Extension results |

**Day 0 is not optional.** It takes 2 minutes and costs ~$0.20. Skipping it risks discovering caching doesn't work mid-experiment after spending $46-252.

---

## 15. Success Criteria

The experiment succeeds (regardless of which hypothesis is confirmed) if:

1. All 440 API calls complete successfully (420 core: 7 levels × 30 problems × 2 models, plus 20 non-determinism diagnostic at L6)
2. Answer extraction rate > 95% (< 5% flagged for manual review)
3. Baseline (L0) accuracy is in the 60-80% target range for both models
4. Statistical analysis produces clear trend test results (significant or clearly non-significant)
5. Results are reproducible (deterministic at temp=0, or variance is characterized)

---

## Appendix A: Pricing Reference (as of April 2026)

### Anthropic — Claude Opus 4.6

| Token type | Price per million tokens |
|-----------|------------------------|
| Input | $15.00 |
| Output | $75.00 |
| Prompt cache write | $18.75 |
| Prompt cache read | $1.875 |

### Google — Gemini 3.1 Pro

| Token type | Price per million tokens |
|-----------|------------------------|
| Input (<=200K context) | $2.00 |
| Input (>200K context) | $4.00 |
| Output (<=200K context) | $12.00 |
| Output (>200K context) | $18.00 |
| Context cache read (<=200K) | $0.20 (10% of base) |
| Context cache read (>200K) | $0.40 (10% of base) |
| Context cache storage | $4.50/M tokens/hour |

*Note: Verify current pricing before running. Prices may have changed since this document was written. Sources: [Google AI pricing](https://ai.google.dev/gemini-api/docs/pricing), [Vertex AI pricing](https://cloud.google.com/vertex-ai/generative-ai/pricing).*

---

## Appendix B: Reproducibility Checklist

- [ ] Analysis plan pre-registered on OSF before calibration data is seen (Section 14, Day 2)
- [ ] GLMM power simulation code and results committed to repo
- [ ] Exact model IDs recorded
- [ ] API parameters documented and version-locked in code
- [ ] Filler text files committed to repo (or reproducible download script)
- [ ] Problem set with ground truth AND verification artifacts committed to repo (Section 4.7)
- [ ] All ground truths passed three-method verification (derivation + computation + cross-check)
- [ ] Adversarial pre-check results recorded in problem JSON
- [ ] Random seeds for problem shuffling recorded
- [ ] All raw API responses saved (including usage metadata)
- [ ] Statistical analysis code committed (not just results)
- [ ] Level presentation order (randomized permutation per model) recorded in `results/run_config.json`
- [ ] Non-determinism diagnostic results and decision documented
- [ ] Environment (Python version, package versions) pinned in requirements.txt
