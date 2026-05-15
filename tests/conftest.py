"""Shared fixtures — build a small, fully-rendered dataset once per session."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from prospectiq.content import ContentConfig, ContentEngine
from prospectiq.packs import load_pack
from prospectiq.skeleton import build_skeleton, materialize_email, materialize_meeting

ROOT = Path(__file__).resolve().parents[1]
PACKS = ROOT / "industry_packs"
PROMPTS = ROOT / "prompts"


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    industries = ["saas", "healthcare"]
    packs_by_key = {k: load_pack(k, PACKS) for k in industries}
    reps, comps, contacts, deals, e_slots, m_slots, contexts = build_skeleton(
        seed=42, n_companies=3, industry_keys=industries, packs_by_key=packs_by_key,
    )
    cache_dir = tmp_path_factory.mktemp("cache")
    content = ContentEngine(ContentConfig(use_llm=False, cache_dir=cache_dir, seed=42), prompts_dir=PROMPTS)
    # render minimal text
    contexts_by_deal = {c.deal.deal_id: c for c in contexts}
    emails = []
    for s in e_slots:
        subj, body = content.render_email(s, contexts_by_deal[s.deal_id])
        emails.append(materialize_email(s, subj, body))
    meetings = []
    for s in m_slots:
        notes = content.render_meeting_notes(s, contexts_by_deal[s.deal_id])
        meetings.append(materialize_meeting(s, notes))
    return {
        "reps": reps, "companies": comps, "contacts": contacts, "deals": deals,
        "emails": emails, "meetings": meetings,
    }


def _df(records):
    return pd.DataFrame([r.model_dump(mode="json") for r in records])


@pytest.fixture(scope="session")
def dfs(dataset):
    return {k: _df(v) for k, v in dataset.items()}
