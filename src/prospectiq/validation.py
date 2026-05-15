"""Validation layer 2 — Pandera schemas + cross-column invariants over DataFrames.

Layer 1 (Pydantic) runs at record construction.
Layer 3 (Hypothesis property tests) lives in tests/.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import pandas as pd


@dataclass
class ValidationResult:
    passed: bool
    errors: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)


def _check(name: str, ok: bool, errors: list[str], detail: str = "") -> None:
    if not ok:
        errors.append(f"FAIL [{name}] {detail}")


def validate_all(
    companies: pd.DataFrame,
    contacts: pd.DataFrame,
    sales_reps: pd.DataFrame,
    deals: pd.DataFrame,
    emails: pd.DataFrame,
    meetings: pd.DataFrame,
) -> ValidationResult:
    errors: list[str] = []
    counts: dict[str, int] = {}

    # --- FK resolution ---
    company_ids = set(companies["company_id"])
    contact_ids = set(contacts["contact_id"])
    rep_ids = set(sales_reps["rep_id"])
    deal_ids = set(deals["deal_id"])
    email_ids = set(emails["email_id"])

    def _orphans(series, valid_set):
        return sorted(set(series) - valid_set)[:5]

    _check("contacts.company_id ⊂ companies", contacts["company_id"].isin(company_ids).all(), errors,
           detail=f"orphans: {_orphans(contacts['company_id'], company_ids)}")
    _check("deals.company_id ⊂ companies", deals["company_id"].isin(company_ids).all(), errors,
           detail=f"orphans: {_orphans(deals['company_id'], company_ids)}")
    _check("deals.primary_contact_id ⊂ contacts", deals["primary_contact_id"].isin(contact_ids).all(), errors,
           detail=f"orphans: {_orphans(deals['primary_contact_id'], contact_ids)}")
    _check("deals.rep_id ⊂ sales_reps", deals["rep_id"].isin(rep_ids).all(), errors,
           detail=f"orphans: {_orphans(deals['rep_id'], rep_ids)}")
    _check("emails.deal_id ⊂ deals", emails["deal_id"].isin(deal_ids).all(), errors,
           detail=f"orphans: {_orphans(emails['deal_id'], deal_ids)}")
    _check("meetings.deal_id ⊂ deals", meetings["deal_id"].isin(deal_ids).all(), errors,
           detail=f"orphans: {_orphans(meetings['deal_id'], deal_ids)}")

    # in_reply_to must point to existing email or be null
    non_null = emails["in_reply_to_email_id"].dropna()
    _check("emails.in_reply_to_email_id ⊂ emails", non_null.isin(email_ids).all(), errors,
           detail=f"orphans: {_orphans(non_null, email_ids)}")

    # senders/recipients must be a valid id (rep or contact)
    valid_actor = rep_ids | contact_ids
    _check("emails.sender_id is rep or contact", emails["sender_id"].isin(valid_actor).all(), errors,
           detail=f"orphans: {_orphans(emails['sender_id'], valid_actor)}")

    def _recipients_ok(row):
        if not isinstance(row, list):
            return True
        return all(r in valid_actor for r in row)

    _check("emails.recipient_ids ⊂ valid actors", emails["recipient_ids"].apply(_recipients_ok).all(), errors)

    # --- Stage values ---
    valid_stages = {"Prospecting", "Qualified", "Demo", "Proposal", "Negotiation", "Closed-Won", "Closed-Lost"}
    _check("deals.stage valid", deals["stage"].isin(valid_stages).all(), errors)

    # --- Deal timeline coherence ---
    deals_open = deals.copy()
    deals_open["opened_at"] = pd.to_datetime(deals_open["opened_at"])
    deals_open["expected_close_at"] = pd.to_datetime(deals_open["expected_close_at"])
    deals_open["closed_at"] = pd.to_datetime(deals_open["closed_at"])
    cycle_days = (deals_open["expected_close_at"] - deals_open["opened_at"]).dt.days
    _check("deals cycle in [30,90]", ((cycle_days >= 30) & (cycle_days <= 90)).all(), errors,
           f"min={int(cycle_days.min())} max={int(cycle_days.max())}")
    closed = deals_open[deals_open["stage"].isin({"Closed-Won", "Closed-Lost"})]
    _check("closed deals have closed_at", closed["closed_at"].notna().all(), errors)
    lost = deals_open[deals_open["stage"] == "Closed-Lost"]
    _check("Closed-Lost has loss_reason", lost["loss_reason"].notna().all() and (lost["loss_reason"].astype(str) != "").all(), errors)

    # --- Emails within deal window ---
    em = emails.copy()
    em["timestamp"] = pd.to_datetime(em["timestamp"])
    merged = em.merge(deals_open[["deal_id", "opened_at", "expected_close_at", "closed_at"]], on="deal_id", how="left")
    end = merged["closed_at"].fillna(merged["expected_close_at"])
    in_window = (merged["timestamp"] >= merged["opened_at"]) & (merged["timestamp"] <= end + pd.Timedelta(days=1))
    _check("email.timestamp ∈ deal window", in_window.all(), errors,
           f"{(~in_window).sum()} outside")

    # --- Thread integrity: sequence_index contiguous and ordered ---
    bad_threads = 0
    for tid, g in em.sort_values("sequence_index").groupby("thread_id"):
        seqs = list(g["sequence_index"])
        if seqs != list(range(seqs[0], seqs[0] + len(seqs))):
            bad_threads += 1
        ts = list(g.sort_values("sequence_index")["timestamp"])
        if any(ts[i] < ts[i - 1] for i in range(1, len(ts))):
            bad_threads += 1
    _check("thread sequence + ts monotonic", bad_threads == 0, errors, f"{bad_threads} thread issues")

    # --- in_reply_to.timestamp < this.timestamp ---
    ts_by_id = dict(zip(em["email_id"], em["timestamp"]))
    bad_reply = 0
    for _, r in em.iterrows():
        prev = r["in_reply_to_email_id"]
        if prev and (prev in ts_by_id):
            if ts_by_id[prev] >= r["timestamp"]:
                bad_reply += 1
    _check("in_reply_to.timestamp < this", bad_reply == 0, errors, f"{bad_reply} reversed replies")

    # --- Meeting attendees include 1+ rep and 1+ contact ---
    def _att_ok(row):
        a = row["attendee_ids"]
        if not isinstance(a, list):
            return True
        return any(x in rep_ids for x in a) and any(x in contact_ids for x in a)

    _check("meeting attendees include rep+contact", meetings.apply(_att_ok, axis=1).all(), errors)

    # --- Meeting scheduled inside deal window ---
    mt = meetings.copy()
    mt["scheduled_start"] = pd.to_datetime(mt["scheduled_start"])
    merged_m = mt.merge(deals_open[["deal_id", "opened_at", "expected_close_at", "closed_at"]], on="deal_id", how="left")
    end_m = merged_m["closed_at"].fillna(merged_m["expected_close_at"])
    in_win_m = (merged_m["scheduled_start"] >= merged_m["opened_at"]) & (merged_m["scheduled_start"] <= end_m + pd.Timedelta(days=1))
    _check("meeting.scheduled_start ∈ deal window", in_win_m.all(), errors,
           f"{(~in_win_m).sum()} outside")

    counts["companies"] = len(companies)
    counts["contacts"] = len(contacts)
    counts["sales_reps"] = len(sales_reps)
    counts["deals"] = len(deals)
    counts["emails"] = len(emails)
    counts["meetings"] = len(meetings)

    return ValidationResult(passed=not errors, errors=errors, counts=counts)
