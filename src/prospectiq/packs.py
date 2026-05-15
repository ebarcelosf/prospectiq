"""Industry pack loader — Strategy pattern. Data lives in YAML; behavior polymorphic via class when needed."""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from .models import DealStage, GrowthStage, Industry


class TruncNormParams(BaseModel):
    mu: float
    sigma: float
    low: float
    high: float


class RangeUSD(BaseModel):
    min: int
    max: int


class RolePools(BaseModel):
    exec: list[str] = Field(default_factory=list)
    buyer: list[str] = Field(default_factory=list)
    technical: list[str] = Field(default_factory=list)
    procurement: list[str] = Field(default_factory=list)
    legal: list[str] = Field(default_factory=list)

    def all_roles(self) -> list[str]:
        return [r for bucket in (self.exec, self.buyer, self.technical, self.procurement, self.legal) for r in bucket]


class Trackers(BaseModel):
    compliance: list[str] = Field(default_factory=list)
    technical: list[str] = Field(default_factory=list)
    business: list[str] = Field(default_factory=list)

    def all_trackers(self) -> list[str]:
        return list(dict.fromkeys(self.compliance + self.technical + self.business))


class IndustryPack(BaseModel):
    key: str
    industry: Industry
    deal_cycle_days: dict[GrowthStage, TruncNormParams]
    acv_usd: dict[GrowthStage, RangeUSD]
    base_acv: dict[GrowthStage, int]
    role_pools: RolePools
    trackers: Trackers
    email_topics_by_stage: dict[DealStage, list[str]]
    meeting_titles_by_stage: dict[DealStage, str]
    loss_reasons: list[str]
    hq_locales: list[str] = Field(default_factory=lambda: ["en_US"])

    def topics_for(self, stage: DealStage) -> list[str]:
        return self.email_topics_by_stage.get(stage, self.email_topics_by_stage.get(DealStage.QUALIFIED, ["follow-up"]))

    def meeting_title_for(self, stage: DealStage) -> str:
        return self.meeting_titles_by_stage.get(stage, "Sync")


_PACK_FILE_ALIASES = {
    "saas": "saas",
    "healthcare": "healthcare",
    "health": "healthcare",
    "finserv": "finserv",
    "financial-services": "finserv",
    "financial_services": "finserv",
    "manufacturing": "manufacturing",
    "manuf": "manufacturing",
}


def load_pack(key: str, packs_dir: Path | str = "industry_packs") -> IndustryPack:
    canonical = _PACK_FILE_ALIASES.get(key.lower().strip(), key.lower().strip())
    path = Path(packs_dir) / f"{canonical}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Industry pack not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return IndustryPack.model_validate(data)


def load_packs(keys: list[str], packs_dir: Path | str = "industry_packs") -> list[IndustryPack]:
    return [load_pack(k, packs_dir) for k in keys]
