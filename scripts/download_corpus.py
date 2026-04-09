"""Download Wikipedia articles to build filler corpora for the experiment.

Uses the MediaWiki API (no package dependencies beyond requests).
Downloads plain text extracts, cleans them, and concatenates with --- separators.

Usage:
    python scripts/download_corpus.py non-stem   # -> filler/wikipedia/source_articles.txt
    python scripts/download_corpus.py stem        # -> filler/stem_wikipedia/source_articles.txt
    python scripts/download_corpus.py both        # both corpora
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import requests

SEPARATOR = "\n\n---\n\n"
CHARS_PER_TOKEN = 4  # Approximate; matches provider heuristic
TARGET_TOKENS = 1_100_000  # 10% buffer over 1M
TARGET_CHARS = TARGET_TOKENS * CHARS_PER_TOKEN

# MediaWiki API endpoint
API_URL = "https://en.wikipedia.org/w/api.php"

# Rate limit: Wikipedia asks for no more than 200 req/s; we'll be much slower
REQUEST_DELAY = 0.3  # seconds between requests

# ---------------------------------------------------------------------------
# Article lists — curated to avoid overlap with test problems
# ---------------------------------------------------------------------------

# Non-STEM: history, geography, arts, sports, biography, culture, food, architecture
# EXCLUDED: mathematics, computer science, logic, puzzles, programming, statistics
NON_STEM_ARTICLES = [
    # History
    "Ancient Egypt", "Roman Empire", "Byzantine Empire", "Ottoman Empire",
    "Mongol Empire", "British Empire", "Spanish Empire", "Persian Empire",
    "Han dynasty", "Tang dynasty", "Ming dynasty", "Mughal Empire",
    "French Revolution", "American Revolution", "Russian Revolution",
    "Industrial Revolution", "Renaissance", "Age of Enlightenment",
    "World War I", "World War II", "Cold War", "Crusades",
    "Viking Age", "Meiji Restoration", "Fall of Constantinople",
    "Hundred Years' War", "Thirty Years' War", "Napoleonic Wars",
    "American Civil War", "Scramble for Africa",
    # Geography
    "Amazon rainforest", "Sahara", "Great Barrier Reef", "Himalayas",
    "Grand Canyon", "Nile", "Amazon River", "Mississippi River",
    "Danube", "Congo River", "Lake Baikal", "Caspian Sea",
    "Mediterranean Sea", "Arctic Ocean", "Antarctica",
    "Pacific Islands", "Galápagos Islands", "Madagascar",
    "New Zealand", "Iceland", "Greenland",
    # Arts & Literature
    "Impressionism", "Baroque", "Romanticism (music)",
    "Gothic architecture", "Art Nouveau", "Surrealism",
    "William Shakespeare", "Leo Tolstoy", "Charles Dickens",
    "Jane Austen", "Mark Twain", "Gabriel García Márquez",
    "Pablo Picasso", "Leonardo da Vinci", "Michelangelo",
    "Ludwig van Beethoven", "Wolfgang Amadeus Mozart", "Johann Sebastian Bach",
    "Jazz", "Blues", "Rock and roll", "Hip hop music",
    "Opera", "Ballet", "Kabuki", "Flamenco",
    # Sports
    "Olympic Games", "FIFA World Cup", "Cricket World Cup",
    "Tour de France", "Rugby World Cup", "Super Bowl",
    "History of association football", "History of basketball",
    "History of tennis", "History of cricket",
    "Ancient Olympic Games", "Marathon",
    "Wimbledon Championships", "Formula One",
    # Food & Agriculture
    "History of chocolate", "History of coffee", "History of tea",
    "Wine", "Beer", "Olive oil", "Rice",
    "Wheat", "Maize", "Potato", "Tomato",
    "Sushi", "Pizza", "Curry", "Bread",
    # Architecture & Engineering
    "Great Wall of China", "Colosseum", "Pantheon, Rome",
    "Hagia Sophia", "Taj Mahal", "Angkor Wat",
    "Machu Picchu", "Petra", "Parthenon",
    "Notre-Dame de Paris", "Sagrada Família",
    "Empire State Building", "Eiffel Tower", "Sydney Opera House",
    "Panama Canal", "Suez Canal", "Hoover Dam",
    # Culture & Society
    "Silk Road", "Spice trade", "Age of Discovery",
    "Printing press", "History of writing", "History of paper",
    "History of photography", "History of cinema",
    "History of television", "History of radio",
    "Ancient Greek philosophy", "Roman law",
    # Biography (non-STEM)
    "Alexander the Great", "Julius Caesar", "Cleopatra",
    "Genghis Khan", "Napoleon", "Queen Victoria",
    "Mahatma Gandhi", "Nelson Mandela", "Martin Luther King Jr.",
    "Abraham Lincoln", "Winston Churchill", "Franklin D. Roosevelt",
    "Catherine the Great", "Elizabeth I", "Hatshepsut",
    "Marco Polo", "Christopher Columbus", "Ferdinand Magellan",
    "Amelia Earhart", "Roald Amundsen",
    # Nature & Animals
    "African elephant", "Blue whale", "Great white shark",
    "Giant panda", "Bald eagle", "Lion",
    "Coral reef", "Mangrove", "Boreal forest",
    "Volcanic eruption", "Earthquake", "Tsunami",
    "Aurora (astronomy)", "Monsoon", "Hurricane",
    # Music history
    "History of music", "Classical music", "Gregorian chant",
    "Ragtime", "Swing music", "Bossa nova",
    "Electronic music", "Punk rock", "Heavy metal music",
    "Country music", "Reggae", "Soul music",
]

# STEM: mathematics, computer science, logic, philosophy of science, statistics, physics
STEM_ARTICLES = [
    # Mathematics — Pure
    "Mathematics", "Number theory", "Abstract algebra", "Group theory",
    "Ring (mathematics)", "Field (mathematics)", "Galois theory",
    "Linear algebra", "Matrix (mathematics)", "Eigenvalues and eigenvectors",
    "Vector space", "Topology", "Algebraic topology",
    "Differential geometry", "Riemannian geometry",
    "Real analysis", "Complex analysis", "Functional analysis",
    "Measure (mathematics)", "Lebesgue integration",
    "Set theory", "Zermelo–Fraenkel set theory", "Axiom of choice",
    "Ordinal number", "Cardinal number",
    "Combinatorics", "Graph theory", "Ramsey theory",
    "Category theory", "Homological algebra",
    "Algebraic geometry", "Commutative algebra",
    # Mathematics — Applied
    "Calculus", "Differential equation", "Partial differential equation",
    "Fourier analysis", "Fourier transform",
    "Numerical analysis", "Finite element method",
    "Optimization (mathematics)", "Linear programming",
    "Game theory", "Chaos theory", "Fractal",
    "Mathematical logic", "Model theory", "Proof theory",
    # Number theory & famous problems
    "Prime number", "Riemann hypothesis",
    "Fermat's Last Theorem", "Goldbach's conjecture",
    "Twin prime", "P versus NP problem",
    "Millennium Prize Problems", "Hilbert's problems",
    "Poincaré conjecture", "Birch and Swinnerton-Dyer conjecture",
    # Computer Science — Theory
    "Computer science", "Theory of computation",
    "Turing machine", "Church–Turing thesis",
    "Computability theory", "Halting problem",
    "Computational complexity theory", "NP-completeness",
    "Time complexity", "Space complexity",
    "Automata theory", "Formal language",
    "Context-free grammar", "Regular expression",
    "Lambda calculus", "Combinatory logic",
    # Computer Science — Algorithms & Data Structures
    "Algorithm", "Sorting algorithm", "Merge sort", "Quicksort",
    "Binary search algorithm", "Hash table",
    "Binary tree", "Red–black tree", "B-tree",
    "Graph (abstract data type)", "Dijkstra's algorithm",
    "Dynamic programming", "Greedy algorithm",
    "Divide-and-conquer algorithm",
    "Fast Fourier transform",
    "Travelling salesman problem", "Knapsack problem",
    # Computer Science — Systems & Architecture
    "Operating system", "Compiler", "Interpreter (computing)",
    "Computer architecture", "Von Neumann architecture",
    "Central processing unit", "Memory management",
    "Concurrency (computer science)", "Parallel computing",
    "Distributed computing", "Cloud computing",
    # Computer Science — AI & ML
    "Artificial intelligence", "Machine learning",
    "Deep learning", "Neural network (machine learning)",
    "Convolutional neural network", "Recurrent neural network",
    "Transformer (deep learning architecture)",
    "Reinforcement learning", "Backpropagation",
    "Natural language processing", "Computer vision",
    "Support vector machine", "Decision tree learning",
    "Random forest", "Gradient boosting",
    # Computer Science — Cryptography & Security
    "Cryptography", "RSA (cryptosystem)",
    "Elliptic-curve cryptography", "Hash function",
    "Public-key cryptography", "Advanced Encryption Standard",
    "Blockchain", "Zero-knowledge proof",
    "Quantum computing", "Shor's algorithm",
    # Logic & Foundations
    "Mathematical logic", "Propositional calculus",
    "First-order logic", "Second-order logic",
    "Modal logic", "Intuitionistic logic",
    "Gödel's incompleteness theorems", "Gödel's completeness theorem",
    "Boolean algebra", "Predicate logic",
    "Proof assistant", "Automated theorem proving",
    "Type theory", "Homotopy type theory",
    "Curry–Howard correspondence",
    # Philosophy of Science & Epistemology
    "Philosophy of mathematics", "Philosophy of science",
    "Epistemology", "Scientific method",
    "Falsifiability", "Paradigm shift",
    "Logical positivism", "Philosophy of logic",
    "Philosophy of mind", "Chinese room",
    "Turing test", "Philosophy of artificial intelligence",
    # Statistics & Probability
    "Statistics", "Probability theory",
    "Bayesian statistics", "Frequentist inference",
    "Statistical hypothesis testing", "Confidence interval",
    "Regression analysis", "Linear regression",
    "Analysis of variance", "Chi-squared test",
    "Central limit theorem", "Law of large numbers",
    "Markov chain", "Monte Carlo method",
    "Bayes' theorem", "Maximum likelihood estimation",
    "Normal distribution", "Poisson distribution",
    "Stochastic process", "Random variable",
    # Physics (mathematical)
    "Quantum mechanics", "General relativity",
    "Special relativity", "Electromagnetism",
    "Thermodynamics", "Statistical mechanics",
    "Lagrangian mechanics", "Hamiltonian mechanics",
    "Noether's theorem", "Standard Model",
    "String theory", "Quantum field theory",
    "Information theory", "Entropy (information theory)",
    # Famous mathematicians & computer scientists
    "Leonhard Euler", "Carl Friedrich Gauss", "Bernhard Riemann",
    "David Hilbert", "Emmy Noether", "Évariste Galois",
    "Alan Turing", "John von Neumann", "Kurt Gödel",
    "Claude Shannon", "Andrey Kolmogorov", "Paul Erdős",
    "Andrew Wiles", "Terence Tao", "Grigori Perelman",
    "Ada Lovelace", "Grace Hopper", "Donald Knuth",
    "Edsger W. Dijkstra", "Tony Hoare",
]


# ---------------------------------------------------------------------------
# MediaWiki API helpers
# ---------------------------------------------------------------------------


def fetch_extract(title: str, session: requests.Session) -> str | None:
    """Fetch the plain-text extract for a Wikipedia article.

    Uses the TextExtracts API with exlimit=1, explaintext, exsectionformat=plain.
    Returns cleaned text or None on failure.
    """
    params = {
        "action": "query",
        "titles": title,
        "prop": "extracts",
        "explaintext": 1,
        "exsectionformat": "plain",
        "format": "json",
        "redirects": 1,
    }
    try:
        resp = session.get(API_URL, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        pages = data.get("query", {}).get("pages", {})
        for page_id, page in pages.items():
            if page_id == "-1":
                return None
            return page.get("extract")
    except Exception as e:
        print(f"  WARNING: Failed to fetch '{title}': {e}", file=sys.stderr)
        return None


def clean_text(text: str) -> str:
    """Clean a Wikipedia extract for use as filler.

    - Remove empty sections / stub markers
    - Collapse excessive whitespace
    - Remove == Section Headers == (keep text flowing as prose)
    """
    # Remove section headers (== Foo == style)
    text = re.sub(r"^={2,}\s*.+?\s*={2,}\s*$", "", text, flags=re.MULTILINE)
    # Collapse multiple blank lines into one
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Remove leading/trailing whitespace
    text = text.strip()
    return text


# ---------------------------------------------------------------------------
# Corpus builder
# ---------------------------------------------------------------------------


def build_corpus(
    article_titles: list[str],
    output_path: Path,
    corpus_name: str,
    target_chars: int = TARGET_CHARS,
) -> None:
    """Download articles and build a filler corpus file."""
    print(f"\n{'=' * 60}")
    print(f"Building {corpus_name} corpus")
    print(f"Target: >{target_chars:,} chars (~{target_chars // CHARS_PER_TOKEN:,} tokens)")
    print(f"Articles to try: {len(article_titles)}")
    print(f"Output: {output_path}")
    print(f"{'=' * 60}\n")

    session = requests.Session()
    session.headers.update({
        "User-Agent": "ContextWindowExperiment/1.0 (research; mailto:noreply@example.com)",
    })

    articles: list[str] = []
    total_chars = 0
    skipped = 0
    too_short = 0

    for i, title in enumerate(article_titles, 1):
        if total_chars >= target_chars:
            print(f"\nTarget reached at article {i - 1}. Stopping.")
            break

        print(f"  [{i}/{len(article_titles)}] {title}...", end=" ", flush=True)
        time.sleep(REQUEST_DELAY)

        raw = fetch_extract(title, session)
        if raw is None:
            print("SKIP (not found)")
            skipped += 1
            continue

        cleaned = clean_text(raw)

        # Skip very short articles (< 500 chars ~ 125 tokens)
        if len(cleaned) < 500:
            print(f"SKIP (too short: {len(cleaned)} chars)")
            too_short += 1
            continue

        articles.append(cleaned)
        total_chars += len(cleaned)
        tokens_est = total_chars // CHARS_PER_TOKEN
        print(f"OK ({len(cleaned):,} chars, total: {total_chars:,} chars / ~{tokens_est:,} tokens)")

    # Write output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    corpus = SEPARATOR.join(articles)
    output_path.write_text(corpus)

    final_tokens = total_chars // CHARS_PER_TOKEN
    print(f"\n{'=' * 60}")
    print(f"DONE: {corpus_name}")
    print(f"  Articles: {len(articles)} (skipped: {skipped} not found, {too_short} too short)")
    print(f"  Total chars: {total_chars:,}")
    print(f"  Approx tokens: {final_tokens:,}")
    print(f"  Written to: {output_path}")

    if final_tokens < 950_000:
        shortfall = 950_000 - final_tokens
        print(f"\n  WARNING: Corpus is {shortfall:,} tokens short of L6 (950K).")
        print(f"  Add more article titles to the list and re-run.")
    else:
        headroom = final_tokens - 950_000
        print(f"\n  Headroom above L6 (950K): {headroom:,} tokens")
    print(f"{'=' * 60}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Download Wikipedia articles for filler corpora",
    )
    parser.add_argument(
        "corpus",
        choices=["non-stem", "stem", "both"],
        help="Which corpus to build",
    )
    parser.add_argument(
        "--target-tokens",
        type=int,
        default=TARGET_TOKENS,
        help=f"Target token count (default: {TARGET_TOKENS:,})",
    )
    args = parser.parse_args()

    target_chars = args.target_tokens * CHARS_PER_TOKEN

    if args.corpus in ("non-stem", "both"):
        build_corpus(
            NON_STEM_ARTICLES,
            Path("filler/wikipedia/source_articles.txt"),
            "Non-STEM (domain-irrelevant)",
            target_chars=target_chars,
        )

    if args.corpus in ("stem", "both"):
        build_corpus(
            STEM_ARTICLES,
            Path("filler/stem_wikipedia/source_articles.txt"),
            "STEM (domain-relevant)",
            target_chars=target_chars,
        )


if __name__ == "__main__":
    main()
