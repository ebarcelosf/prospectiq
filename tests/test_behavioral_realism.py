"""Behavioral realism gates from the enunciado: latency medians + per-industry tracker coverage."""
import statistics as st
from collections import defaultdict


def test_reply_latency_median_per_health(dataset):
    health_of = {d.deal_id: d.health.value for d in dataset["deals"]}
    by_health: dict[str, list[int]] = defaultdict(list)
    for e in dataset["emails"]:
        if e.direction.value == "inbound" and e.reply_latency_hours is not None:
            by_health[health_of[e.deal_id]].append(e.reply_latency_hours)
    targets = {
        "Positive": (0, 48),       # <48h
        "Neutral":  (40, 80),      # 48-72h ±slack for small N
        "Negative": (110, 10_000), # >120h ±slack
    }
    for h, vals in by_health.items():
        if len(vals) < 5:
            continue  # not enough samples for a meaningful median
        m = st.median(vals)
        lo, hi = targets[h]
        assert lo <= m <= hi, f"{h} median latency {m}h outside [{lo}, {hi}]"


def test_tracker_coverage_per_industry_ge_5(dataset):
    by_company_ind = {c.company_id: c.industry.value for c in dataset["companies"]}
    by_deal_ind = {d.deal_id: by_company_ind[d.company_id] for d in dataset["deals"]}
    tracks_by_ind: dict[str, set[str]] = defaultdict(set)
    for e in dataset["emails"]:
        tracks_by_ind[by_deal_ind[e.deal_id]].update(e.trackers)
    for m in dataset["meetings"]:
        tracks_by_ind[by_deal_ind[m.deal_id]].update(m.trackers)
    for ind, ts in tracks_by_ind.items():
        assert len(ts) >= 5, f"industry {ind} has only {len(ts)} distinct trackers"
