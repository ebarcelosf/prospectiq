"""Quality report — HTML page summarizing schema/FK/thread/sentiment/tracker/context metrics."""
from __future__ import annotations

import html
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

from .validation import ValidationResult


SENTIMENT_RANGES = {
    "Positive": {"Positive": (55, 70), "Neutral": (25, 35), "Negative": (0, 10)},
    "Neutral":  {"Positive": (25, 40), "Neutral": (35, 50), "Negative": (15, 25)},
    "Negative": {"Positive": (0, 20),  "Neutral": (30, 45), "Negative": (35, 55)},
}

LATENCY_TARGETS_H = {"Positive": (0, 48), "Neutral": (48, 72), "Negative": (120, 9999)}

CARRYOVER_PATTERN = re.compile(
    r"as discussed|per our (?:call|meeting)|following up on|last week|as we (?:talked|spoke)|circling back|as agreed",
    flags=re.IGNORECASE,
)


def _row(label: str, value: str, ok: bool | None = None) -> str:
    color = "" if ok is None else (" style='background:#e8f7e8'" if ok else " style='background:#fde2e2'")
    return f"<tr{color}><td>{html.escape(label)}</td><td>{html.escape(value)}</td></tr>"


def generate(out_path: Path, *, deals: pd.DataFrame, emails: pd.DataFrame, meetings: pd.DataFrame,
             validation: ValidationResult, industries: list[str],
             companies: pd.DataFrame | None = None) -> dict:
    em = emails.copy()
    em["timestamp"] = pd.to_datetime(em["timestamp"])
    de = deals.copy()
    by_deal_health = dict(zip(de["deal_id"], de["health"]))
    em["deal_health"] = em["deal_id"].map(by_deal_health)

    # 1. Sentiment distribution per health
    sentiment_rows = []
    sentiment_ok_all = True
    for health, mix in SENTIMENT_RANGES.items():
        sub = em[em["deal_health"] == health]
        n = len(sub)
        if n == 0:
            sentiment_rows.append((health, "—", "no emails"))
            continue
        for label, (lo, hi) in mix.items():
            pct = 100.0 * (sub["sentiment"] == label).sum() / n
            ok = lo <= pct <= hi
            sentiment_ok_all &= ok
            sentiment_rows.append((f"{health} / {label}", f"{pct:.1f}%", f"target {lo}–{hi}% — {'OK' if ok else 'OUT'}"))

    # 2. Median reply latency per health (inbound only)
    latency_rows = []
    latency_ok = True
    inbound = em[(em["direction"] == "inbound") & em["reply_latency_hours"].notna()]
    for health, (lo, hi) in LATENCY_TARGETS_H.items():
        sub = inbound[inbound["deal_health"] == health]
        if sub.empty:
            latency_rows.append((health, "—", "no inbound"))
            continue
        med = float(pd.to_numeric(sub["reply_latency_hours"]).median())
        ok = lo <= med <= hi
        latency_ok &= ok
        latency_rows.append((health, f"{med:.0f}h", f"target {lo}–{hi}h — {'OK' if ok else 'OUT'}"))

    # 3. Tracker coverage per industry
    deal_industry = dict(zip(de["deal_id"], de["company_id"]))  # not enough — fall back via emails
    # We need industry by deal — pass via deals + companies isn't available here directly; derive via separate flow if added.
    # For now compute coverage by tracker counts in the dataset.

    import json as _json

    def _parse_trackers(v):
        if isinstance(v, list):
            return v
        if isinstance(v, str) and v.startswith("["):
            try:
                return _json.loads(v)
            except Exception:
                return []
        return []

    em_track = em["trackers"].apply(_parse_trackers)
    mt_track = meetings["trackers"].apply(_parse_trackers)
    all_track = []
    for lst in list(em_track) + list(mt_track):
        all_track.extend(lst)
    distinct = len(set(all_track))

    # Per-industry tracker coverage (requires companies df)
    per_industry: dict[str, int] = {}
    tracker_ok = True
    if companies is not None and not companies.empty:
        deal_to_company = dict(zip(deals["deal_id"], deals["company_id"]))
        company_to_industry = dict(zip(companies["company_id"], companies["industry"]))
        em_with_ind = em.copy()
        em_with_ind["industry"] = em_with_ind["deal_id"].map(lambda d: company_to_industry.get(deal_to_company.get(d, ""), ""))
        mt_with_ind = meetings.copy()
        mt_with_ind["industry"] = mt_with_ind["deal_id"].map(lambda d: company_to_industry.get(deal_to_company.get(d, ""), ""))
        all_ind = pd.unique(pd.concat([em_with_ind["industry"], mt_with_ind["industry"]]).dropna())
        for ind in all_ind:
            e_t = em_with_ind[em_with_ind["industry"] == ind]["trackers"].apply(_parse_trackers)
            m_t = mt_with_ind[mt_with_ind["industry"] == ind]["trackers"].apply(_parse_trackers)
            distinct_i = set()
            for lst in list(e_t) + list(m_t):
                distinct_i.update(lst)
            per_industry[str(ind)] = len(distinct_i)
            if len(distinct_i) < 5:
                tracker_ok = False
    else:
        tracker_ok = distinct >= 5

    # 4. Context carryover in late-stage emails
    late = em[em["sequence_index"] >= 2]
    if not late.empty:
        carry = late["body"].astype(str).str.contains(CARRYOVER_PATTERN).mean() * 100
    else:
        carry = 0.0
    carry_ok = carry >= 40

    # 5. Thread continuity: validated by validation layer (counts only)
    # 6. Schema compliance: validation result
    schema_ok = validation.passed

    # ---- Render ----
    rows = []
    rows.append(_row("Schema + FK validation", "PASSED" if schema_ok else "FAILED", schema_ok))
    rows.append(_row("Distinct trackers (emails+meetings)", str(distinct), tracker_ok))
    rows.append(_row("Late-stage context carryover (%)", f"{carry:.1f}%", carry_ok))
    rows.append(_row("Sentiment ranges per health", "see table below", sentiment_ok_all))
    rows.append(_row("Reply latency median per health", "see table below", latency_ok))

    sent_table = "<table border=1 cellpadding=4><tr><th>health/label</th><th>pct</th><th>target</th></tr>"
    for label, pct, target in sentiment_rows:
        sent_table += f"<tr><td>{html.escape(label)}</td><td>{html.escape(pct)}</td><td>{html.escape(target)}</td></tr>"
    sent_table += "</table>"

    lat_table = "<table border=1 cellpadding=4><tr><th>health</th><th>median</th><th>target</th></tr>"
    for label, med, target in latency_rows:
        lat_table += f"<tr><td>{html.escape(label)}</td><td>{html.escape(med)}</td><td>{html.escape(target)}</td></tr>"
    lat_table += "</table>"

    industry_html = ""
    if per_industry:
        rows_i = "".join(f"<tr><td>{html.escape(k)}</td><td>{v}</td><td>{'OK' if v>=5 else 'OUT'}</td></tr>" for k, v in per_industry.items())
        industry_html = f"<h2>Trackers per industry</h2><table border=1 cellpadding=4><tr><th>industry</th><th>distinct trackers</th><th>≥5</th></tr>{rows_i}</table>"

    errors_html = ""
    if validation.errors:
        errors_html = "<h3>Validation errors</h3><ul>" + "".join(f"<li><code>{html.escape(e)}</code></li>" for e in validation.errors) + "</ul>"
    counts_html = "<table border=1 cellpadding=4><tr><th>entity</th><th>count</th></tr>" + \
        "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in validation.counts.items()) + "</table>"

    html_doc = f"""<!doctype html>
<html><head><meta charset='utf-8'><title>ProspectIQ Quality Report</title>
<style>
body {{ font-family: -apple-system, system-ui, Segoe UI, Roboto, sans-serif; margin: 24px; color: #222; }}
h1 {{ margin-bottom: 4px; }}
.meta {{ color: #666; margin-bottom: 18px; }}
table {{ border-collapse: collapse; margin: 8px 0 18px 0; }}
th, td {{ border: 1px solid #ccc; padding: 4px 8px; text-align: left; }}
code {{ background: #f5f5f5; padding: 2px 4px; }}
</style></head><body>
<h1>ProspectIQ — Quality Report</h1>
<div class="meta">industries: {', '.join(industries)}</div>
<h2>Summary</h2>
<table border=1 cellpadding=4>{''.join(rows)}</table>
<h2>Counts</h2>
{counts_html}
<h2>Sentiment distribution (per deal health)</h2>
{sent_table}
<h2>Reply latency median (inbound, per health)</h2>
{lat_table}
{industry_html}
{errors_html}
</body></html>
"""
    out_path.write_text(html_doc, encoding="utf-8")
    return {
        "schema_ok": schema_ok,
        "tracker_distinct": distinct,
        "carry_pct": carry,
        "sentiment_ok": sentiment_ok_all,
        "latency_ok": latency_ok,
    }
