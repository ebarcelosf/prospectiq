"""Pydantic v2 models — the contract between Skeleton and Content engines, and the output schema."""
from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


class Industry(StrEnum):
    SAAS = "SaaS"
    HEALTHCARE = "Healthcare"
    FINSERV = "Financial Services"
    MANUFACTURING = "Manufacturing"


class GrowthStage(StrEnum):
    STARTUP = "Startup"
    SCALEUP = "Scaleup"
    ENTERPRISE = "Enterprise"


class Seniority(StrEnum):
    IC = "IC"
    MANAGER = "Manager"
    DIRECTOR = "Director"
    VP = "VP"
    C_LEVEL = "C-Level"


class RepTier(StrEnum):
    TOP = "Top"
    GOOD = "Good"
    AVERAGE = "Average"
    UNDER = "Underperformer"


class DealStage(StrEnum):
    PROSPECTING = "Prospecting"
    QUALIFIED = "Qualified"
    DEMO = "Demo"
    PROPOSAL = "Proposal"
    NEGOTIATION = "Negotiation"
    CLOSED_WON = "Closed-Won"
    CLOSED_LOST = "Closed-Lost"


CLOSED_STAGES = {DealStage.CLOSED_WON, DealStage.CLOSED_LOST}


class Health(StrEnum):
    POSITIVE = "Positive"
    NEUTRAL = "Neutral"
    NEGATIVE = "Negative"


class Sentiment(StrEnum):
    POSITIVE = "Positive"
    NEUTRAL = "Neutral"
    NEGATIVE = "Negative"


class Direction(StrEnum):
    OUTBOUND = "outbound"
    INBOUND = "inbound"


class EmailOutcome(StrEnum):
    REPLIED = "replied"
    IGNORED = "ignored"
    FORWARDED = "forwarded"
    OBJECTION = "objection"
    SCHEDULING_REQUEST = "scheduling-request"


class MeetingOutcome(StrEnum):
    COMPLETED = "completed"
    NO_SHOW = "no-show"
    RESCHEDULED = "rescheduled"
    DECISION_MEETING = "decision-meeting"
    BLOCKED = "blocked"


# ------------------------- Output entities -------------------------


class Company(BaseModel):
    company_id: str
    name: str
    industry: Industry
    employee_count: int = Field(ge=1)
    growth_stage: GrowthStage
    hq_region: str
    annual_revenue_usd: int = Field(ge=0)
    context_note: str


class Contact(BaseModel):
    contact_id: str
    company_id: str
    full_name: str
    title: str
    seniority: Seniority
    email: EmailStr
    relationship_note: str


class SalesRep(BaseModel):
    rep_id: str
    full_name: str
    tier: RepTier
    quarter_deals_closed_target: int = Field(ge=1)


class Deal(BaseModel):
    deal_id: str
    company_id: str
    primary_contact_id: str
    rep_id: str
    stage: DealStage
    health: Health
    value_usd: int = Field(ge=0)
    opened_at: datetime
    expected_close_at: datetime
    closed_at: Optional[datetime] = None
    loss_reason: Optional[str] = None

    @field_validator("loss_reason")
    @classmethod
    def loss_reason_only_for_lost(cls, v, info):
        stage = info.data.get("stage")
        stage_val = stage.value if hasattr(stage, "value") else stage
        if stage_val == DealStage.CLOSED_LOST.value and not v:
            raise ValueError("loss_reason required when stage=Closed-Lost")
        if stage_val != DealStage.CLOSED_LOST.value and v:
            raise ValueError("loss_reason only valid for stage=Closed-Lost")
        return v


class Email(BaseModel):
    email_id: str
    deal_id: str
    thread_id: str
    direction: Direction
    sender_id: str
    recipient_ids: list[str]
    timestamp: datetime
    subject: str
    body: str
    sequence_index: int = Field(ge=0)
    sentiment: Sentiment
    trackers: list[str] = Field(default_factory=list)
    reply_latency_hours: Optional[int] = Field(default=None, ge=0)
    in_reply_to_email_id: Optional[str] = None
    outcome: EmailOutcome


class Meeting(BaseModel):
    meeting_id: str
    deal_id: str
    title: str
    stage_at_time: DealStage
    scheduled_start: datetime
    scheduled_end: datetime
    actual_start: Optional[datetime] = None
    actual_end: Optional[datetime] = None
    attendee_ids: list[str]
    outcome: MeetingOutcome
    notes: str
    sentiment: Sentiment
    trackers: list[str] = Field(default_factory=list)
    follow_up_action: str


# ------------------------- Skeleton slots (internal contract) -------------------------


class EmailSlot(BaseModel):
    """Skeleton-produced plan for one email; Content engine fills subject/body."""
    email_id: str
    deal_id: str
    thread_id: str
    direction: Direction
    sender_id: str
    recipient_ids: list[str]
    timestamp: datetime
    sequence_index: int
    sentiment: Sentiment
    trackers: list[str]
    reply_latency_hours: Optional[int]
    in_reply_to_email_id: Optional[str]
    outcome: EmailOutcome
    stage_at_time: DealStage
    topic_hint: str
    prior_summary: str = ""


class MeetingSlot(BaseModel):
    meeting_id: str
    deal_id: str
    title: str
    stage_at_time: DealStage
    scheduled_start: datetime
    scheduled_end: datetime
    actual_start: Optional[datetime]
    actual_end: Optional[datetime]
    attendee_ids: list[str]
    outcome: MeetingOutcome
    sentiment: Sentiment
    trackers: list[str]
    follow_up_action: str
    must_reference_prior_email: bool
    prior_summary: str = ""


class DealContext(BaseModel):
    """The single contract between Skeleton and Content engines for one deal."""
    deal: Deal
    company: Company
    contacts: list[Contact]
    rep: SalesRep
    email_slots: list[EmailSlot]
    meeting_slots: list[MeetingSlot]


# ------------------------- LLM response models -------------------------


class EmailText(BaseModel):
    subject: str = Field(min_length=3, max_length=200)
    body: str = Field(min_length=20, max_length=2000)


class MeetingNotesText(BaseModel):
    notes: str = Field(min_length=40, max_length=3000)


class ShortText(BaseModel):
    text: str = Field(min_length=10, max_length=400)
