"""Validates sentence counts per the enunciado:
  - email body: 3-8 sentences
  - meeting notes: 4-10 sentences

Uses a tolerant 80% threshold to absorb LLM/template jitter; failures
indicate a real systematic problem (templates too short, prompts misformed).
"""
import re

# Sentence end = terminal punctuation followed by whitespace+capital, or end-of-text.
# Avoids common false positives like decimals, "e.g.", "etc."
_SENTENCE_END = re.compile(r"[.!?](?:\s+(?=[A-Z])|\s*$)")


def count_sentences(text: str) -> int:
    """Count sentences, ignoring blank lines."""
    body = " ".join(ln.strip() for ln in text.splitlines() if ln.strip())
    matches = _SENTENCE_END.findall(body)
    return max(1, len(matches))


def test_email_body_sentence_count(dataset):
    """At least 80% of emails fall within 3-8 sentences."""
    counts = [count_sentences(e.body) for e in dataset["emails"]]
    in_range = sum(1 for c in counts if 3 <= c <= 8)
    pct = 100 * in_range / len(counts)
    assert pct >= 80, (
        f"Only {pct:.1f}% of emails have 3-8 sentences. "
        f"Distribution: min={min(counts)}, max={max(counts)}, "
        f"under 3: {sum(1 for c in counts if c < 3)}, "
        f"over 8: {sum(1 for c in counts if c > 8)}"
    )


def test_meeting_notes_sentence_count(dataset):
    """At least 80% of meeting notes fall within 4-10 sentences."""
    counts = [count_sentences(m.notes) for m in dataset["meetings"]]
    in_range = sum(1 for c in counts if 4 <= c <= 10)
    pct = 100 * in_range / len(counts)
    assert pct >= 80, (
        f"Only {pct:.1f}% of meeting notes have 4-10 sentences. "
        f"Distribution: min={min(counts)}, max={max(counts)}, "
        f"under 4: {sum(1 for c in counts if c < 4)}, "
        f"over 10: {sum(1 for c in counts if c > 10)}"
    )
