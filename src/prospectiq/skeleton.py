"""Skeleton engine — purely deterministic. Decides every quantitative/categorical variable.

Produces: companies, contacts, sales_reps, deals, email_slots, meeting_slots.
Content engine later fills email.subject/body, meeting.notes, company.context_note, contact.relationship_note.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional

from faker import Faker

from .models import (
    Company,
    Contact,
    Deal,
    DealContext,
    DealStage,
    Direction,
    Email,
    EmailOutcome,
    EmailSlot,
    GrowthStage,
    Health,
    Industry,
    Meeting,
    MeetingOutcome,
    MeetingSlot,
    RepTier,
    SalesRep,
    Seniority,
    Sentiment,
)
from .packs import IndustryPack
from .threads import EmailThreadBuilder
from .utils import (
    RNGBundle,
    add_business_hours,
    now_anchor,
    rejection_sample_cycle_days,
    sample_business_datetime,
    slugify,
    trunc_normal,
)

# ---- Calibration tables (design §4) ----

REP_TIER_TARGET = {
    RepTier.TOP: (8, 12),
    RepTier.GOOD: (5, 8),
    RepTier.AVERAGE: (3, 5),
    RepTier.UNDER: (1, 3),
}

EMPLOYEES_BY_STAGE = {
    GrowthStage.STARTUP: (10, 80),
    GrowthStage.SCALEUP: (80, 800),
    GrowthStage.ENTERPRISE: (800, 25000),
}

REVENUE_PER_EMPLOYEE = {
    GrowthStage.STARTUP: (90_000, 220_000),
    GrowthStage.SCALEUP: (130_000, 320_000),
    GrowthStage.ENTERPRISE: (180_000, 520_000),
}

STAGE_MULTIPLIER = {
    DealStage.PROSPECTING: 0.90,
    DealStage.QUALIFIED: 0.95,
    DealStage.DEMO: 1.00,
    DealStage.PROPOSAL: 1.05,
    DealStage.NEGOTIATION: 1.10,
    DealStage.CLOSED_WON: 1.00,
    DealStage.CLOSED_LOST: 0.85,
}

WIN_RATE_BY_HEALTH = {Health.POSITIVE: 0.70, Health.NEUTRAL: 0.35, Health.NEGATIVE: 0.10}
HEALTH_MIX = {Health.POSITIVE: 0.30, Health.NEUTRAL: 0.40, Health.NEGATIVE: 0.30}

# Fraction of deals still open at snapshot time (default; overridable via CLI flag).
OPEN_DEAL_PROBABILITY = 0.30

# Email sentiment distribution by health — biased toward the safe interior of the enunciado ranges
# Positive health: Pos 55-70 / Neu 25-35 / Neg ≤10
# Neutral  health: Pos 25-40 / Neu 35-50 / Neg 15-25
# Negative health: Pos ≤20  / Neu 30-45 / Neg 35-55
SENT_MIX_BY_HEALTH = {
    Health.POSITIVE: {Sentiment.POSITIVE: 0.62, Sentiment.NEUTRAL: 0.32, Sentiment.NEGATIVE: 0.06},
    Health.NEUTRAL:  {Sentiment.POSITIVE: 0.32, Sentiment.NEUTRAL: 0.45, Sentiment.NEGATIVE: 0.23},
    Health.NEGATIVE: {Sentiment.POSITIVE: 0.12, Sentiment.NEUTRAL: 0.40, Sentiment.NEGATIVE: 0.48},
}

# Hard caps for each (health, sentiment) to clamp stratified-sample rounding
SENT_CAPS = {
    Health.POSITIVE: {Sentiment.POSITIVE: (0.55, 0.70), Sentiment.NEUTRAL: (0.25, 0.35), Sentiment.NEGATIVE: (0.0, 0.10)},
    Health.NEUTRAL:  {Sentiment.POSITIVE: (0.25, 0.40), Sentiment.NEUTRAL: (0.35, 0.50), Sentiment.NEGATIVE: (0.15, 0.25)},
    Health.NEGATIVE: {Sentiment.POSITIVE: (0.0, 0.20),  Sentiment.NEUTRAL: (0.30, 0.45), Sentiment.NEGATIVE: (0.35, 0.55)},
}

# Median reply_latency_hours by health → TruncNorm (mu, sigma, low, high)
LATENCY_BY_HEALTH = {
    Health.POSITIVE: (22.0, 10.0, 1.0, 46.0),     # <48h
    Health.NEUTRAL:  (58.0, 12.0, 30.0, 84.0),    # 48-72h-ish
    Health.NEGATIVE: (150.0, 40.0, 120.0, 260.0), # >120h
}

NO_SHOW_BY_HEALTH = {Health.POSITIVE: 0.05, Health.NEUTRAL: 0.12, Health.NEGATIVE: 0.25}
RESCHEDULE_BY_HEALTH = {Health.POSITIVE: 0.05, Health.NEUTRAL: 0.15, Health.NEGATIVE: 0.25}

# Possible stage paths; final stage decides closed_at presence and loss_reason
ACTIVE_STAGES = [DealStage.PROSPECTING, DealStage.QUALIFIED, DealStage.DEMO,
                 DealStage.PROPOSAL, DealStage.NEGOTIATION]
ALL_STAGES_ORDERED = ACTIVE_STAGES + [DealStage.CLOSED_WON, DealStage.CLOSED_LOST]

# Email count per stage (enunciado cadence)
EMAILS_PER_STAGE = {
    DealStage.PROSPECTING: (3, 5),
    DealStage.QUALIFIED: (2, 4),
    DealStage.DEMO: (2, 4),
    DealStage.PROPOSAL: (3, 5),
    DealStage.NEGOTIATION: (2, 4),
    DealStage.CLOSED_WON: (1, 2),
    DealStage.CLOSED_LOST: (1, 2),
}

CANONICAL_MEETING_PATH = [
    (DealStage.QUALIFIED, "Discovery Call"),
    (DealStage.DEMO, "Demo"),
    (DealStage.PROPOSAL, "Technical Deep Dive"),
    (DealStage.PROPOSAL, "Proposal Review"),
    (DealStage.NEGOTIATION, "Final Decision"),
]


# ------------------------- Stratified sentiment sampling -------------------------


def stratified_sentiments(rng, n: int, health: Health) -> list[Sentiment]:
    """Strata respect enunciado ranges per deal — counts clamped to [floor(low*N), floor(high*N)]."""
    if n <= 0:
        return []
    mix = SENT_MIX_BY_HEALTH[health]
    caps = SENT_CAPS[health]
    counts = {s: int(round(n * p)) for s, p in mix.items()}
    # clamp each count to the cap
    for s, (lo, hi) in caps.items():
        floor_n = int(lo * n)            # never less than lo*N
        ceil_n = int(hi * n)              # never more than hi*N (floor to be safe)
        counts[s] = max(floor_n, min(ceil_n, counts[s]))
    # balance to N: dump remainder into the strongest mid-range label
    diff = n - sum(counts.values())
    most = max(mix, key=mix.get)
    if diff > 0:
        counts[most] += diff
    elif diff < 0:
        # need to remove; remove from the most-likely first
        for s in sorted(mix, key=mix.get, reverse=True):
            if counts[s] + diff >= 0:
                counts[s] += diff
                break
            else:
                diff += counts[s]
                counts[s] = 0
    bag: list[Sentiment] = []
    for s, c in counts.items():
        bag.extend([s] * max(0, c))
    # safety: pad/trim
    while len(bag) < n:
        bag.append(most)
    bag = bag[:n]
    rng.py.shuffle(bag)
    return bag


# ------------------------- Sales reps -------------------------


def gen_sales_reps(rng: RNGBundle, faker: Faker, n: int) -> list[SalesRep]:
    tiers_pool = [RepTier.TOP, RepTier.GOOD, RepTier.GOOD, RepTier.AVERAGE, RepTier.AVERAGE, RepTier.UNDER]
    reps: list[SalesRep] = []
    for i in range(n):
        tier = tiers_pool[i % len(tiers_pool)]
        lo, hi = REP_TIER_TARGET[tier]
        target = int(rng.np.integers(lo, hi + 1))
        reps.append(SalesRep(
            rep_id=f"rep_{i+1:03d}",
            full_name=faker.name(),
            tier=tier,
            quarter_deals_closed_target=target,
        ))
    return reps


# ------------------------- Companies -------------------------


def gen_company(rng: RNGBundle, faker: Faker, pack: IndustryPack, idx: int) -> Company:
    stage = rng.py.choices(
        [GrowthStage.STARTUP, GrowthStage.SCALEUP, GrowthStage.ENTERPRISE],
        weights=[0.35, 0.45, 0.20],
        k=1,
    )[0]
    emp_lo, emp_hi = EMPLOYEES_BY_STAGE[stage]
    employees = int(rng.np.integers(emp_lo, emp_hi + 1))
    rev_lo, rev_hi = REVENUE_PER_EMPLOYEE[stage]
    revenue = int(employees * rng.np.integers(rev_lo, rev_hi + 1))
    locale = pack.hq_locales[idx % len(pack.hq_locales)]
    region_faker = Faker(locale)
    region_faker.seed_instance(rng.seed + idx)
    region = f"{region_faker.city()}, {region_faker.country()}"
    name = faker.unique.company().split(",")[0]
    return Company(
        company_id=f"co_{idx+1:04d}",
        name=name,
        industry=pack.industry,
        employee_count=employees,
        growth_stage=stage,
        hq_region=region,
        annual_revenue_usd=revenue,
        context_note="",  # filled by Content engine
    )


# ------------------------- Contacts -------------------------


SENIORITY_BY_ROLE_BUCKET = {
    "exec": Seniority.C_LEVEL,
    "buyer": Seniority.VP,
    "technical": Seniority.IC,
    "procurement": Seniority.MANAGER,
    "legal": Seniority.DIRECTOR,
}


def gen_contacts(rng: RNGBundle, faker: Faker, pack: IndustryPack, company: Company,
                 start_idx: int) -> list[Contact]:
    n = int(rng.np.integers(3, 7))  # 3..6
    buckets = ["exec", "buyer", "technical", "procurement", "legal"]
    chosen_buckets = ["buyer", "technical"]  # always at least 1 buyer + 1 technical
    while len(chosen_buckets) < n:
        chosen_buckets.append(rng.py.choice(buckets))
    chosen_buckets = chosen_buckets[:n]
    rng.py.shuffle(chosen_buckets)

    contacts: list[Contact] = []
    domain = slugify(company.name)[:40].replace("-", "") + ".com"
    for j, bucket in enumerate(chosen_buckets):
        roles = getattr(pack.role_pools, bucket) or pack.role_pools.all_roles()
        title = rng.py.choice(roles)
        name = faker.name()
        local = slugify(name).replace("-", ".")
        contact = Contact(
            contact_id=f"ct_{start_idx + j + 1:05d}",
            company_id=company.company_id,
            full_name=name,
            title=title,
            seniority=SENIORITY_BY_ROLE_BUCKET.get(bucket, Seniority.MANAGER),
            email=f"{local}@{domain}",
            relationship_note="",  # filled by Content engine
        )
        contacts.append(contact)
    return contacts


# ------------------------- Deals -------------------------


def _sample_final_stage(rng: RNGBundle, health: Health, is_open: bool) -> DealStage:
    if is_open:
        # weighted active stage
        return rng.py.choices(ACTIVE_STAGES, weights=[0.15, 0.20, 0.25, 0.25, 0.15], k=1)[0]
    win = WIN_RATE_BY_HEALTH[health]
    return DealStage.CLOSED_WON if rng.np.random() < win else DealStage.CLOSED_LOST


def gen_deal(rng: RNGBundle, pack: IndustryPack, company: Company, contacts: list[Contact],
             reps: list[SalesRep], idx: int,
             open_deal_probability: float = OPEN_DEAL_PROBABILITY) -> Deal:
    # health
    health = rng.py.choices(
        list(HEALTH_MIX.keys()),
        weights=list(HEALTH_MIX.values()),
        k=1,
    )[0]
    # Fraction of deals still open at snapshot time (default OPEN_DEAL_PROBABILITY).
    is_open = rng.np.random() < open_deal_probability
    stage = _sample_final_stage(rng, health, is_open)

    # cycle length 30-90
    cycle = pack.deal_cycle_days[company.growth_stage]
    cycle_days = rejection_sample_cycle_days(
        rng.np, cycle.mu, cycle.sigma, cycle.low, cycle.high, 30, 90,
    )

    # value
    base = pack.base_acv[company.growth_stage]
    jitter = float(rng.np.uniform(0.85, 1.15))
    amount = base * (company.employee_count ** 0.6) * STAGE_MULTIPLIER[stage] * jitter
    acv_range = pack.acv_usd[company.growth_stage]
    amount_clamped = int(max(acv_range.min, min(acv_range.max, amount)))

    # timeline
    anchor = now_anchor(rng.seed)
    # opened_at in last ~12 months but late enough so closed deals can fit cycle
    max_offset = 365
    min_offset = cycle_days + 1
    offset = int(rng.np.integers(min_offset, max_offset))
    opened_at = sample_business_datetime(rng.np, anchor - timedelta(days=offset))
    expected_close_at = opened_at + timedelta(days=cycle_days)
    closed_at = expected_close_at if stage in (DealStage.CLOSED_WON, DealStage.CLOSED_LOST) else None
    loss_reason = (
        rng.py.choice(pack.loss_reasons) if stage == DealStage.CLOSED_LOST else None
    )

    primary_contact = next((c for c in contacts if c.seniority in (Seniority.VP, Seniority.DIRECTOR)), contacts[0])
    rep = rng.py.choice(reps)
    return Deal(
        deal_id=f"d_{idx+1:05d}",
        company_id=company.company_id,
        primary_contact_id=primary_contact.contact_id,
        rep_id=rep.rep_id,
        stage=stage,
        health=health,
        value_usd=amount_clamped,
        opened_at=opened_at,
        expected_close_at=expected_close_at,
        closed_at=closed_at,
        loss_reason=loss_reason,
    )


# ------------------------- Email slots -------------------------


def _stage_progression(final_stage: DealStage) -> list[DealStage]:
    """Stages the deal visited in order, ending at final_stage."""
    if final_stage in (DealStage.CLOSED_WON, DealStage.CLOSED_LOST):
        return ACTIVE_STAGES + [final_stage]
    end_idx = ACTIVE_STAGES.index(final_stage)
    return ACTIVE_STAGES[: end_idx + 1]


def _pick_trackers(rng: RNGBundle, pack: IndustryPack, stage: DealStage, count: int) -> list[str]:
    pool = pack.trackers.all_trackers()
    # weight late-stage compliance/legal
    if stage in (DealStage.PROPOSAL, DealStage.NEGOTIATION, DealStage.CLOSED_WON):
        pool = pack.trackers.compliance + pack.trackers.business + pack.trackers.technical
    rng.py.shuffle(pool)
    return pool[:count]


def gen_email_slots(rng: RNGBundle, pack: IndustryPack, deal: Deal, company: Company,
                    contacts: list[Contact], rep: SalesRep, threads: EmailThreadBuilder,
                    start_idx: int) -> list[EmailSlot]:
    stages = _stage_progression(deal.stage)
    total_window = (deal.closed_at or deal.expected_close_at) - deal.opened_at
    total_seconds = max(total_window.total_seconds(), 60 * 60 * 24 * 14)
    # Two threads: main + late-stage procurement (if reaches Proposal)
    threads_to_use: list[str] = [f"{deal.deal_id}-T1"]
    if DealStage.PROPOSAL in stages or DealStage.NEGOTIATION in stages:
        threads_to_use.append(f"{deal.deal_id}-T2")

    # --- Pre-plan email counts per stage ---
    n_per_stage = []
    for stage in stages:
        lo, hi = EMAILS_PER_STAGE[stage]
        n_per_stage.append(int(rng.np.integers(lo, hi + 1)))
    total_emails = sum(n_per_stage)

    # --- Deal-level stratified sentiment sampling (avoids per-stage overshoot) ---
    deal_sentiments = stratified_sentiments(rng, total_emails, deal.health)
    sentiment_iter = iter(deal_sentiments)

    slots: list[EmailSlot] = []
    em_counter = start_idx
    # Distribute stage starts evenly across deal window
    n_stages = len(stages)
    for s_i, stage in enumerate(stages):
        stage_start = deal.opened_at + timedelta(seconds=total_seconds * s_i / n_stages)
        stage_end = deal.opened_at + timedelta(seconds=total_seconds * (s_i + 1) / n_stages)
        n_emails = n_per_stage[s_i]
        sentiments = [next(sentiment_iter) for _ in range(n_emails)]
        topics = pack.topics_for(stage)
        # pick a thread for this stage's emails: T1 main, T2 only in late stages
        thread_id = threads_to_use[0]
        if stage in (DealStage.NEGOTIATION, DealStage.PROPOSAL) and len(threads_to_use) > 1 and rng.np.random() < 0.5:
            thread_id = threads_to_use[1]

        for k in range(n_emails):
            frac = (k + 1) / (n_emails + 1)
            ts_anchor = stage_start + (stage_end - stage_start) * frac
            ts = sample_business_datetime(rng.np, ts_anchor)
            seq = threads.next_seq(thread_id)
            prev_id = threads.last_email_id(thread_id)
            # direction: outbound starts, then alternates with bias by stage
            outbound_prob = 0.65 if stage in (DealStage.PROSPECTING, DealStage.QUALIFIED) else 0.45
            direction = Direction.OUTBOUND if (seq == 0 or rng.np.random() < outbound_prob) else Direction.INBOUND

            # latency: only meaningful for inbound (time since previous in thread)
            latency: Optional[int] = None
            if direction == Direction.INBOUND and prev_id is not None:
                mu, sigma, low, high = LATENCY_BY_HEALTH[deal.health]
                latency = int(round(trunc_normal(rng.np, mu, sigma, low, high)))
                # enforce ts > prev: prev ts was set; we re-derive ts as prev_ts + latency
                prev_ts = slots[-1].timestamp if slots and slots[-1].email_id == prev_id else ts - timedelta(hours=latency)
                ts = add_business_hours(prev_ts, latency)

            if direction == Direction.OUTBOUND:
                sender_id = rep.rep_id
                recipients = [contacts[int(rng.np.integers(0, len(contacts)))].contact_id]
            else:
                sender = contacts[int(rng.np.integers(0, len(contacts)))]
                sender_id = sender.contact_id
                recipients = [rep.rep_id]

            outcomes_pool = [
                EmailOutcome.REPLIED, EmailOutcome.IGNORED, EmailOutcome.FORWARDED,
                EmailOutcome.OBJECTION, EmailOutcome.SCHEDULING_REQUEST,
            ]
            outcome_weights = (
                [0.65, 0.15, 0.05, 0.05, 0.10] if deal.health == Health.POSITIVE else
                [0.45, 0.25, 0.10, 0.10, 0.10] if deal.health == Health.NEUTRAL else
                [0.25, 0.45, 0.05, 0.20, 0.05]
            )
            outcome = rng.py.choices(outcomes_pool, weights=outcome_weights, k=1)[0]

            n_trackers = int(rng.np.integers(0, 3))  # 0..2
            trackers = _pick_trackers(rng, pack, stage, n_trackers)
            topic = rng.py.choice(topics) if topics else "follow-up"

            slot = EmailSlot(
                email_id=f"em_{em_counter+1:06d}",
                deal_id=deal.deal_id,
                thread_id=thread_id,
                direction=direction,
                sender_id=sender_id,
                recipient_ids=recipients,
                timestamp=ts,
                sequence_index=seq,
                sentiment=sentiments[k],
                trackers=trackers,
                reply_latency_hours=latency,
                in_reply_to_email_id=prev_id,
                outcome=outcome,
                stage_at_time=stage,
                topic_hint=topic,
                prior_summary=threads.summary(thread_id),
            )
            slots.append(slot)
            beat = f"{stage.value}/{slot.sentiment.value}: {topic}"
            threads.record(thread_id, slot.email_id, beat)
            em_counter += 1

    # Ensure timestamps strictly increase per thread (in case rounding collisions)
    by_thread: dict[str, list[EmailSlot]] = {}
    for s in slots:
        by_thread.setdefault(s.thread_id, []).append(s)
    for tid, items in by_thread.items():
        items.sort(key=lambda x: x.sequence_index)
        for i in range(1, len(items)):
            if items[i].timestamp <= items[i - 1].timestamp:
                items[i].timestamp = items[i - 1].timestamp + timedelta(hours=1)

    # Clamp all email timestamps to deal window [opened_at, closed_at OR expected_close_at]
    deal_end = deal.closed_at if deal.closed_at else deal.expected_close_at
    # leave 1h margin before deal_end
    cap = deal_end - timedelta(hours=1)
    for s in slots:
        if s.timestamp < deal.opened_at:
            s.timestamp = deal.opened_at + timedelta(hours=1)
        if s.timestamp > cap:
            s.timestamp = cap
    # Re-fix monotonic if clamping collapsed timestamps. (Cap has 1h safety margin so 15min bumps stay inside.)
    for tid, items in by_thread.items():
        items.sort(key=lambda x: x.sequence_index)
        for i in range(1, len(items)):
            if items[i].timestamp <= items[i - 1].timestamp:
                items[i].timestamp = items[i - 1].timestamp + timedelta(minutes=15)
    return slots


# ------------------------- Meeting slots -------------------------


def gen_meeting_slots(rng: RNGBundle, pack: IndustryPack, deal: Deal, contacts: list[Contact],
                     rep: SalesRep, email_slots: list[EmailSlot], start_idx: int) -> list[MeetingSlot]:
    stages = _stage_progression(deal.stage)
    # filter canonical path to stages visited (avoid post-final)
    canonical = [(stg, title) for stg, title in CANONICAL_MEETING_PATH if stg in stages]
    if not canonical:
        canonical = [(stages[-1], pack.meeting_title_for(stages[-1]))]

    total_window = (deal.closed_at or deal.expected_close_at) - deal.opened_at
    total_seconds = max(total_window.total_seconds(), 60 * 60 * 24 * 14)

    slots: list[MeetingSlot] = []
    mt_counter = start_idx
    cursor = deal.opened_at + timedelta(days=int(rng.np.integers(3, 7)))
    for i, (stage_at, title) in enumerate(canonical):
        # spacing 5-10 days uniform
        if i > 0:
            cursor = cursor + timedelta(days=int(rng.np.integers(5, 11)))
        # clamp inside deal window
        if cursor >= (deal.closed_at or deal.expected_close_at):
            cursor = (deal.closed_at or deal.expected_close_at) - timedelta(days=1)
        scheduled_start = sample_business_datetime(rng.np, cursor)
        scheduled_end = scheduled_start + timedelta(minutes=int(rng.np.choice([30, 45, 60])))

        # outcome
        no_show = rng.np.random() < NO_SHOW_BY_HEALTH[deal.health]
        rescheduled = (not no_show) and rng.np.random() < RESCHEDULE_BY_HEALTH[deal.health]
        if no_show:
            outcome = MeetingOutcome.NO_SHOW
            actual_start = None
            actual_end = None
        elif rescheduled:
            outcome = MeetingOutcome.RESCHEDULED
            actual_start = None
            actual_end = None
        else:
            outcome = MeetingOutcome.COMPLETED if i < len(canonical) - 1 else (
                MeetingOutcome.DECISION_MEETING if stage_at in (DealStage.PROPOSAL, DealStage.NEGOTIATION)
                else MeetingOutcome.COMPLETED
            )
            # actual times within 10 min of scheduled
            actual_start = scheduled_start + timedelta(minutes=int(rng.np.integers(-5, 6)))
            actual_end = scheduled_end + timedelta(minutes=int(rng.np.integers(-5, 11)))

        # sentiment biased to health
        sent = stratified_sentiments(rng, 1, deal.health)[0]

        # attendees: rep + 1-3 contacts (always include primary)
        attendee_ids = [rep.rep_id]
        contact_pool = [c.contact_id for c in contacts]
        rng.py.shuffle(contact_pool)
        attendee_ids.extend(contact_pool[: max(1, int(rng.np.integers(1, 4)))])

        trackers = _pick_trackers(rng, pack, stage_at, int(rng.np.integers(1, 4)))
        follow_up_pool = [
            "Send SOC2 report", "Share API rate limits", "Draft MSA", "Send pricing sheet",
            "Schedule technical deep dive", "Loop in procurement", "Send architecture doc",
            "Send BAA draft", "Share compliance matrix", "Confirm pilot scope",
        ]
        follow_up = rng.py.choice(follow_up_pool)

        slot = MeetingSlot(
            meeting_id=f"mt_{mt_counter+1:06d}",
            deal_id=deal.deal_id,
            title=title,
            stage_at_time=stage_at,
            scheduled_start=scheduled_start,
            scheduled_end=scheduled_end,
            actual_start=actual_start,
            actual_end=actual_end,
            attendee_ids=attendee_ids,
            outcome=outcome,
            sentiment=sent,
            trackers=trackers,
            follow_up_action=follow_up,
            must_reference_prior_email=False,  # set below
            prior_summary="",
        )
        slots.append(slot)
        mt_counter += 1

    # Mark at least one meeting per deal to reference prior email.
    # Prefer a meeting that has emails before it; otherwise force-reference the last meeting using any 2 emails.
    if slots and email_slots:
        eligible = [s for s in slots if any(es.timestamp < s.scheduled_start for es in email_slots)]
        target = eligible[-1] if eligible else slots[-1]
        target.must_reference_prior_email = True
        prior_pool = sorted(email_slots, key=lambda x: x.timestamp)
        # use the 2 emails closest in time to the meeting, regardless of strict precedence
        before = [es for es in prior_pool if es.timestamp < target.scheduled_start][-2:]
        if not before:
            before = prior_pool[:2]
        beats: list[str] = []
        for p in before:
            beat = f"{p.stage_at_time.value}: {p.topic_hint}"
            if not beats or beats[-1] != beat:
                beats.append(beat)
        target.prior_summary = " | ".join(beats)
    return slots


# ------------------------- Top-level skeleton build -------------------------


def build_skeleton(seed: int, n_companies: int, industry_keys: list[str], packs_by_key: dict[str, IndustryPack],
                   open_deal_probability: float = OPEN_DEAL_PROBABILITY,
                   ) -> tuple[list[SalesRep], list[Company], list[Contact], list[Deal],
                              list[EmailSlot], list[MeetingSlot], list[DealContext]]:
    rng = RNGBundle.from_seed(seed)
    faker = Faker("en_US")
    faker.seed_instance(seed)

    # 1) sales reps: ~6 + n_companies/3
    n_reps = 6 + max(0, n_companies // 3)
    reps = gen_sales_reps(rng, faker, n_reps)

    # 2-3) companies + contacts
    companies: list[Company] = []
    contacts_all: list[Contact] = []
    contacts_by_company: dict[str, list[Contact]] = {}
    cycle = max(1, len(industry_keys))
    contact_idx = 0
    for i in range(n_companies):
        key = industry_keys[i % cycle]
        pack = packs_by_key[key]
        c = gen_company(rng, faker, pack, i)
        companies.append(c)
        cs = gen_contacts(rng, faker, pack, c, contact_idx)
        contact_idx += len(cs)
        contacts_all.extend(cs)
        contacts_by_company[c.company_id] = cs

    # 4) deals: 1-2 per company
    deals: list[Deal] = []
    deal_idx = 0
    contexts: list[DealContext] = []
    email_slots_all: list[EmailSlot] = []
    meeting_slots_all: list[MeetingSlot] = []
    threads = EmailThreadBuilder()
    em_counter = 0
    mt_counter = 0
    for company in companies:
        pack = packs_by_key[next(k for k in industry_keys if packs_by_key[k].industry == company.industry)]
        n_deals = int(rng.np.integers(1, 3))
        for _ in range(n_deals):
            cs = contacts_by_company[company.company_id]
            deal = gen_deal(rng, pack, company, cs, reps, deal_idx,
                            open_deal_probability=open_deal_probability)
            deal_idx += 1
            deals.append(deal)
            rep = next(r for r in reps if r.rep_id == deal.rep_id)
            e_slots = gen_email_slots(rng, pack, deal, company, cs, rep, threads, em_counter)
            em_counter += len(e_slots)
            email_slots_all.extend(e_slots)
            m_slots = gen_meeting_slots(rng, pack, deal, cs, rep, e_slots, mt_counter)
            mt_counter += len(m_slots)
            meeting_slots_all.extend(m_slots)
            contexts.append(DealContext(
                deal=deal, company=company, contacts=cs, rep=rep,
                email_slots=e_slots, meeting_slots=m_slots,
            ))

    return reps, companies, contacts_all, deals, email_slots_all, meeting_slots_all, contexts


# ------------------------- Slot → Email / Meeting (after Content engine fills text) -------------------------


def materialize_email(slot: EmailSlot, subject: str, body: str) -> Email:
    return Email(
        email_id=slot.email_id,
        deal_id=slot.deal_id,
        thread_id=slot.thread_id,
        direction=slot.direction,
        sender_id=slot.sender_id,
        recipient_ids=list(slot.recipient_ids),
        timestamp=slot.timestamp,
        subject=subject,
        body=body,
        sequence_index=slot.sequence_index,
        sentiment=slot.sentiment,
        trackers=list(slot.trackers),
        reply_latency_hours=slot.reply_latency_hours,
        in_reply_to_email_id=slot.in_reply_to_email_id,
        outcome=slot.outcome,
    )


def materialize_meeting(slot: MeetingSlot, notes: str) -> Meeting:
    return Meeting(
        meeting_id=slot.meeting_id,
        deal_id=slot.deal_id,
        title=slot.title,
        stage_at_time=slot.stage_at_time,
        scheduled_start=slot.scheduled_start,
        scheduled_end=slot.scheduled_end,
        actual_start=slot.actual_start,
        actual_end=slot.actual_end,
        attendee_ids=list(slot.attendee_ids),
        outcome=slot.outcome,
        notes=notes,
        sentiment=slot.sentiment,
        trackers=list(slot.trackers),
        follow_up_action=slot.follow_up_action,
    )
