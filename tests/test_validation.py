from prospectiq.validation import validate_all


def test_full_validation_passes(dfs):
    result = validate_all(
        companies=dfs["companies"],
        contacts=dfs["contacts"],
        sales_reps=dfs["reps"],
        deals=dfs["deals"],
        emails=dfs["emails"],
        meetings=dfs["meetings"],
    )
    assert result.passed, "\n".join(result.errors)
    assert result.counts["companies"] >= 1
    assert result.counts["emails"] >= 1


def test_sentiment_stratification_in_range(dataset):
    """Per-health sentiment respects enunciado ranges (at deal-level aggregation)."""
    from collections import Counter
    by_health: dict[str, Counter] = {}
    health_of = {d.deal_id: d.health.value for d in dataset["deals"]}
    for e in dataset["emails"]:
        h = health_of[e.deal_id]
        by_health.setdefault(h, Counter())[e.sentiment.value] += 1
    targets = {
        "Positive": {"Positive": (55, 70), "Neutral": (25, 35), "Negative": (0, 10)},
        "Neutral":  {"Positive": (25, 40), "Neutral": (35, 50), "Negative": (15, 25)},
        "Negative": {"Positive": (0, 20),  "Neutral": (30, 45), "Negative": (35, 55)},
    }
    for h, c in by_health.items():
        total = sum(c.values())
        if total < 10:
            continue  # too small to assert
        for label, (lo, hi) in targets[h].items():
            pct = 100.0 * c[label] / total
            assert lo - 5 <= pct <= hi + 5, f"{h}/{label} = {pct:.1f}% out of [{lo},{hi}]"
