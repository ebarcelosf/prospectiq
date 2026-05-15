"""Content engine — generates free text (email subject/body, meeting notes, short notes).

Default: Jinja templates (no external deps at runtime).
Optional: Ollama via Instructor — same prompt template feeds the LLM, output validated by Pydantic.
Cache: diskcache keyed on hash(prompt + model_id + seed). Re-runs are bit-identical.
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from diskcache import Cache
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from .models import (
    Company,
    Contact,
    DealContext,
    DealStage,
    Direction,
    EmailSlot,
    EmailText,
    MeetingNotesText,
    MeetingSlot,
    SalesRep,
    Seniority,
    Sentiment,
    ShortText,
)


@dataclass
class ContentConfig:
    use_llm: bool = False
    llm_model: str = "llama3.1:8b"
    cache_dir: Path = Path(".cache/content")
    seed: int = 42


# ---------- Ollama detection ----------


def ollama_available(model: str = "llama3.1:8b") -> bool:
    if shutil.which("ollama") is None:
        return False
    try:
        out = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=4)
        return model.split(":")[0] in out.stdout
    except Exception:
        return False


# ---------- Engine ----------


class ContentEngine:
    def __init__(self, config: ContentConfig, prompts_dir: Path | str = "prompts") -> None:
        self.config = config
        self.env = Environment(
            loader=FileSystemLoader(str(prompts_dir)),
            undefined=StrictUndefined,
            trim_blocks=True,
            lstrip_blocks=True,
            keep_trailing_newline=False,
        )
        self.config.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache = Cache(str(self.config.cache_dir))
        self._llm_client = None
        if config.use_llm and ollama_available(config.llm_model):
            self._llm_client = self._init_llm_client()
        elif config.use_llm:
            # explicitly requested but unavailable; we'll silently fall back
            pass

    def _init_llm_client(self):
        try:
            import instructor  # type: ignore
            return instructor.from_provider(f"ollama/{self.config.llm_model}", mode=instructor.Mode.JSON)
        except Exception:
            return None

    def _cache_key(self, kind: str, prompt: str) -> str:
        h = hashlib.sha256(f"{kind}|{self.config.llm_model if self._llm_client else 'jinja'}|{self.config.seed}|{prompt}".encode("utf-8")).hexdigest()
        return h

    def _render_template(self, name: str, **vars) -> str:
        return self.env.get_template(name).render(**vars).strip()

    # ------------------- Email -------------------

    def render_email(self, slot: EmailSlot, ctx: DealContext) -> tuple[str, str]:
        sender_name, sender_title, is_exec = self._sender_meta(slot, ctx)
        recipient_names = self._recipient_names(slot, ctx)

        subj_prompt = self._render_template(
            "email_subject.j2",
            direction=slot.direction.value,
            stage=slot.stage_at_time.value,
            topic=slot.topic_hint,
            sender_name=sender_name,
            company_name=ctx.company.name,
            seq=slot.sequence_index,
        )
        body_prompt = self._render_template(
            "email_body.j2",
            direction=slot.direction.value,
            stage=slot.stage_at_time.value,
            sentiment=slot.sentiment.value,
            sender_name=sender_name,
            sender_title=sender_title,
            recipient_names=recipient_names,
            company_name=ctx.company.name,
            industry=ctx.company.industry.value,
            topic=slot.topic_hint,
            trackers=list(slot.trackers),
            prior_summary=slot.prior_summary,
            is_late_stage=slot.stage_at_time in (DealStage.PROPOSAL, DealStage.NEGOTIATION),
            is_exec=is_exec,
            seq=slot.sequence_index,
        )

        key = self._cache_key("email", subj_prompt + "||" + body_prompt)
        cached = self.cache.get(key)
        if cached is not None:
            return cached  # type: ignore[return-value]

        if self._llm_client is not None:
            try:
                result: EmailText = self._llm_client.chat.completions.create(
                    response_model=EmailText,
                    messages=[
                        {"role": "system", "content": "You are a B2B sales rep writing a realistic, concise email. Match the stage and sentiment. Use the provided trackers naturally, not as a list."},
                        {"role": "user", "content": "SUBJECT TEMPLATE:\n" + subj_prompt + "\n\nBODY TEMPLATE:\n" + body_prompt + "\n\nReturn a polished JSON with `subject` and `body`."},
                    ],
                    temperature=0,
                    max_retries=2,
                )
                pair = (result.subject.strip(), result.body.strip())
            except Exception:
                pair = (subj_prompt, body_prompt)
        else:
            pair = (subj_prompt, body_prompt)

        self.cache.set(key, pair)
        return pair

    # ------------------- Meeting notes -------------------

    def render_meeting_notes(self, slot: MeetingSlot, ctx: DealContext) -> str:
        attendee_names = self._attendee_names(slot, ctx)
        prompt = self._render_template(
            "meeting_notes.j2",
            title=slot.title,
            stage=slot.stage_at_time.value,
            sentiment=slot.sentiment.value,
            company_name=ctx.company.name,
            industry=ctx.company.industry.value,
            attendee_names=attendee_names,
            trackers=list(slot.trackers),
            follow_up=slot.follow_up_action,
            must_reference_prior_email=slot.must_reference_prior_email,
            prior_summary=slot.prior_summary,
            loss_reason=None,
        )
        key = self._cache_key("meeting", prompt)
        cached = self.cache.get(key)
        if cached is not None:
            return cached  # type: ignore[return-value]

        if self._llm_client is not None:
            try:
                result: MeetingNotesText = self._llm_client.chat.completions.create(
                    response_model=MeetingNotesText,
                    messages=[
                        {"role": "system", "content": "You are an account exec writing meeting notes. 4-10 sentences. Reference prior email/meeting where applicable. Industry-specific terms only when natural."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0,
                    max_retries=2,
                )
                text = result.notes.strip()
            except Exception:
                text = prompt
        else:
            text = prompt

        self.cache.set(key, text)
        return text

    # ------------------- Short notes -------------------

    def render_company_note(self, company: Company, theme_a: str, theme_b: str) -> str:
        prompt = self._render_template(
            "company_context_note.j2",
            company_name=company.name,
            industry=company.industry.value,
            growth_stage=company.growth_stage.value,
            employee_count=company.employee_count,
            hq_region=company.hq_region,
            theme_a=theme_a,
            theme_b=theme_b,
        )
        return self._cached_short("company_note", prompt)

    def render_contact_note(self, contact: Contact, company_name: str, prior_interaction: str) -> str:
        prompt = self._render_template(
            "contact_relationship_note.j2",
            full_name=contact.full_name,
            title=contact.title,
            seniority=contact.seniority.value,
            company_name=company_name,
            prior_interaction=prior_interaction,
        )
        return self._cached_short("contact_note", prompt)

    def _cached_short(self, kind: str, prompt: str) -> str:
        key = self._cache_key(kind, prompt)
        cached = self.cache.get(key)
        if cached is not None:
            return cached  # type: ignore[return-value]
        if self._llm_client is not None:
            try:
                r: ShortText = self._llm_client.chat.completions.create(
                    response_model=ShortText,
                    messages=[
                        {"role": "system", "content": "Rewrite the following into 1-2 polished, natural sentences. Keep it factual."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0,
                    max_retries=2,
                )
                text = r.text.strip()
            except Exception:
                text = prompt
        else:
            text = prompt
        self.cache.set(key, text)
        return text

    # ------------------- helpers -------------------

    def _sender_meta(self, slot: EmailSlot, ctx: DealContext) -> tuple[str, str, bool]:
        if slot.direction == Direction.OUTBOUND:
            return ctx.rep.full_name, "Account Executive", False
        sender = next((c for c in ctx.contacts if c.contact_id == slot.sender_id), ctx.contacts[0])
        is_exec = sender.seniority in (Seniority.C_LEVEL, Seniority.VP)
        return sender.full_name, sender.title, is_exec

    def _recipient_names(self, slot: EmailSlot, ctx: DealContext) -> str:
        # map ids to names
        names = []
        by_id = {c.contact_id: c.full_name for c in ctx.contacts}
        by_id[ctx.rep.rep_id] = ctx.rep.full_name
        for rid in slot.recipient_ids:
            names.append(by_id.get(rid, "team").split()[0])
        return ", ".join(names) if names else "team"

    def _attendee_names(self, slot: MeetingSlot, ctx: DealContext) -> list[str]:
        by_id = {c.contact_id: c.full_name for c in ctx.contacts}
        by_id[ctx.rep.rep_id] = ctx.rep.full_name
        return [by_id.get(aid, "Attendee") for aid in slot.attendee_ids]
