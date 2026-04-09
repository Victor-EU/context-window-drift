"""Standalone caching validation — Day 0 go/no-go gate.

This module has ZERO imports from src/. It tests raw SDK behavior directly.
If this fails, do NOT proceed to the experiment. See DESIGN.md Section 8.6
for the fallback chain.

Cost: ~$0.20 total.
"""

import os
import sys

import anthropic
import google.generativeai as genai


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
        model="models/gemini-3.1-pro-preview",
        contents=[{"role": "user", "parts": [{"text": GOOGLE_PAYLOAD}]}],
        ttl=300,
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
        print("\nBLOCKED. Do NOT proceed. See DESIGN.md Section 8.6 for fallback chain.")
        sys.exit(1)


if __name__ == "__main__":
    main()
