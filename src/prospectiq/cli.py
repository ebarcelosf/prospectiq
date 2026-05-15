"""Typer CLI — `python -m prospectiq generate --seed 42 ...`"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeRemainingColumn

from .content import ContentConfig, ContentEngine, ollama_available
from .packs import load_pack
from .quality_report import generate as gen_quality_report
from .repository import save_all
from .skeleton import build_skeleton, materialize_email, materialize_meeting
from .validation import validate_all

app = typer.Typer(add_completion=False, help="ProspectIQ — synthetic B2B pipeline data generator", no_args_is_help=True)
console = Console()


@app.callback()
def _root() -> None:
    """ProspectIQ CLI root (subcommands: generate)."""
    return

DEFAULT_INDUSTRIES = "saas,healthcare,finserv,manufacturing"


def _to_df(records):
    return pd.DataFrame([r.model_dump(mode="json") for r in records])


@app.command()
def generate(
    seed: int = typer.Option(42, "--seed", help="Seed controls all RNGs"),
    companies: int = typer.Option(15, "--companies", min=1, help="Number of companies"),
    industries: str = typer.Option(DEFAULT_INDUSTRIES, "--industries", help="CSV of industry pack keys"),
    out: Path = typer.Option(Path("output"), "--out", help="Output directory"),
    formats: str = typer.Option("csv,json", "--formats", help="CSV of output formats (csv,json)"),
    use_llm: bool = typer.Option(False, "--llm/--no-llm", help="Use Ollama if available (default: Jinja-only)"),
    llm_model: str = typer.Option("llama3.1:8b", "--llm-model", help="Ollama model id"),
    open_deal_probability: float = typer.Option(
        0.30, "--open-deal-probability", min=0.0, max=1.0,
        help="Fraction of deals still open at snapshot (default 0.30)",
    ),
    packs_dir: Path = typer.Option(Path("industry_packs"), "--packs-dir"),
    prompts_dir: Path = typer.Option(Path("prompts"), "--prompts-dir"),
    cache_dir: Path = typer.Option(Path(".cache/content"), "--cache-dir"),
    quiet: bool = typer.Option(False, "--quiet"),
) -> None:
    industries_list = [k.strip() for k in industries.split(",") if k.strip()]
    if not industries_list:
        raise typer.BadParameter("--industries cannot be empty")
    formats_list = [f.strip().lower() for f in formats.split(",") if f.strip()]
    if not formats_list:
        raise typer.BadParameter("--formats cannot be empty")
    valid_formats = {"csv", "json"}
    bad = set(formats_list) - valid_formats
    if bad:
        raise typer.BadParameter(f"unknown formats: {sorted(bad)}; valid: {sorted(valid_formats)}")
    packs_by_key = {k: load_pack(k, packs_dir) for k in industries_list}

    if use_llm and not ollama_available(llm_model):
        console.print(f"[yellow]Ollama with model '{llm_model}' not detected — falling back to Jinja templates.[/yellow]")
        use_llm = False

    if not quiet:
        console.rule("[bold]ProspectIQ — generate")
        console.print(f"seed={seed}  companies={companies}  industries={industries_list}  llm={use_llm}")

    # Skeleton
    reps, comps, contacts, deals, email_slots, meeting_slots, contexts = build_skeleton(
        seed=seed,
        n_companies=companies,
        industry_keys=industries_list,
        packs_by_key=packs_by_key,
        open_deal_probability=open_deal_probability,
    )

    # Content
    content = ContentEngine(
        ContentConfig(use_llm=use_llm, llm_model=llm_model, cache_dir=cache_dir, seed=seed),
        prompts_dir=prompts_dir,
    )

    # Fill company.context_note + contact.relationship_note
    by_company_id = {c.company_id: c for c in comps}
    for company in comps:
        # pick two themes from the industry pack via topic pool heuristic
        pack = packs_by_key[next(k for k in industries_list if packs_by_key[k].industry == company.industry)]
        themes = pack.trackers.business + pack.trackers.technical
        theme_a = themes[0] if themes else "growth"
        theme_b = themes[1] if len(themes) > 1 else "operational efficiency"
        company.context_note = content.render_company_note(company, theme_a, theme_b)

    prior_pool = [
        "Met at SaaStr 2025; expressed interest in better attribution.",
        "Inbound demo request via website; cited tooling consolidation as a priority.",
        "Warm intro from existing customer in the same industry segment.",
        "Engaged with our whitepaper on compliance automation last quarter.",
        "Attended our roundtable on procurement modernization.",
        "Active in the buyer committee for the last vendor selection.",
    ]
    for i, contact in enumerate(contacts):
        prior = prior_pool[(seed + i) % len(prior_pool)]
        company_name = by_company_id[contact.company_id].name
        contact.relationship_note = content.render_contact_note(contact, company_name, prior)

    # Render emails + meetings with progress bar
    emails = []
    meetings = []
    total = len(email_slots) + len(meeting_slots)
    if not quiet:
        progress = Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeRemainingColumn(),
            console=console,
        )
        task = progress.add_task("Rendering content", total=total)
        progress.start()
    else:
        progress = None
        task = None

    # index slots by deal for context lookup
    contexts_by_deal = {ctx.deal.deal_id: ctx for ctx in contexts}
    for slot in email_slots:
        ctx = contexts_by_deal[slot.deal_id]
        subj, body = content.render_email(slot, ctx)
        emails.append(materialize_email(slot, subj, body))
        if progress is not None:
            progress.advance(task)
    for slot in meeting_slots:
        ctx = contexts_by_deal[slot.deal_id]
        notes = content.render_meeting_notes(slot, ctx)
        meetings.append(materialize_meeting(slot, notes))
        if progress is not None:
            progress.advance(task)
    if progress is not None:
        progress.stop()

    # Persist
    save_all(out, companies=comps, contacts=contacts, sales_reps=reps,
             deals=deals, emails=emails, meetings=meetings, formats=formats_list)

    # Validation + quality report
    df_companies = _to_df(comps)
    df_contacts = _to_df(contacts)
    df_reps = _to_df(reps)
    df_deals = _to_df(deals)
    df_emails = _to_df(emails)
    df_meetings = _to_df(meetings)
    result = validate_all(df_companies, df_contacts, df_reps, df_deals, df_emails, df_meetings)
    summary = gen_quality_report(
        out / "quality_report.html",
        deals=df_deals, emails=df_emails, meetings=df_meetings,
        validation=result, industries=industries_list,
        companies=df_companies,
    )

    if not quiet:
        console.rule("[bold]summary")
        console.print(f"counts: {result.counts}")
        console.print(f"validation: {'PASSED' if result.passed else 'FAILED'}")
        if not result.passed:
            for e in result.errors:
                console.print(f"  [red]- {e}[/red]")
        console.print(f"trackers distinct: {summary['tracker_distinct']}  carryover late-stage: {summary['carry_pct']:.1f}%")
        console.print(f"sentiment OK: {summary['sentiment_ok']}  latency OK: {summary['latency_ok']}")
        console.print(f"outputs in: {out.resolve()}")

    # Non-zero exit on validation failure
    if not result.passed:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
