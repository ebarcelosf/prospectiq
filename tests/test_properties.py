"""Property-based + invariant tests."""
from hypothesis import given, settings, strategies as st

from prospectiq.skeleton import stratified_sentiments
from prospectiq.models import Health, Sentiment
from prospectiq.utils import RNGBundle


@given(n=st.integers(min_value=10, max_value=50), seed=st.integers(min_value=0, max_value=10000))
@settings(max_examples=80, deadline=None)
def test_stratified_respects_caps(n, seed):
    rng = RNGBundle.from_seed(seed)
    caps = {
        Health.POSITIVE: {Sentiment.POSITIVE: (0.55, 0.70), Sentiment.NEUTRAL: (0.25, 0.35), Sentiment.NEGATIVE: (0.0, 0.10)},
        Health.NEUTRAL:  {Sentiment.POSITIVE: (0.25, 0.40), Sentiment.NEUTRAL: (0.35, 0.50), Sentiment.NEGATIVE: (0.15, 0.25)},
        Health.NEGATIVE: {Sentiment.POSITIVE: (0.0, 0.20),  Sentiment.NEUTRAL: (0.30, 0.45), Sentiment.NEGATIVE: (0.35, 0.55)},
    }
    for health, mix in caps.items():
        bag = stratified_sentiments(rng, n, health)
        assert len(bag) == n
        for label, (lo, hi) in mix.items():
            c = sum(1 for s in bag if s == label)
            pct = c / n
            # leave ±5pp slack for small N edge cases
            assert pct <= hi + 0.05, f"{health}/{label} N={n}: {pct:.2f} > {hi}+0.05"


def test_closed_won_has_closed_at(dataset):
    for d in dataset["deals"]:
        if d.stage.value == "Closed-Won":
            assert d.closed_at is not None
            assert d.loss_reason is None


def test_meeting_attendees_have_rep_and_contact(dataset):
    rep_ids = {r.rep_id for r in dataset["reps"]}
    contact_ids = {c.contact_id for c in dataset["contacts"]}
    for m in dataset["meetings"]:
        assert any(a in rep_ids for a in m.attendee_ids)
        assert any(a in contact_ids for a in m.attendee_ids)


def test_at_least_one_meeting_references_prior_email(dataset):
    """Per enunciado: at least one meeting per active deal must reference a prior email."""
    by_deal_emails = {}
    for e in dataset["emails"]:
        by_deal_emails.setdefault(e.deal_id, []).append(e)
    # for deals that have emails AND meetings, at least one meeting note should contain a reference marker
    import re
    pat = re.compile(r"prior email|earlier email|last week|as discussed|picking up where|from email", re.IGNORECASE)
    by_deal_meetings = {}
    for m in dataset["meetings"]:
        by_deal_meetings.setdefault(m.deal_id, []).append(m)
    for deal_id, ms in by_deal_meetings.items():
        if deal_id not in by_deal_emails:
            continue
        assert any(pat.search(m.notes) for m in ms), f"deal {deal_id} has no meeting referencing prior email"
