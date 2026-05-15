"""Shared helpers: deterministic RNG bundle, business-hours sampling, slug/id helpers."""
from __future__ import annotations

import hashlib
import random
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
from scipy.stats import truncnorm


@dataclass
class RNGBundle:
    """All RNGs we use, derived from a single seed for full determinism."""
    seed: int
    py: random.Random
    np: np.random.Generator

    @classmethod
    def from_seed(cls, seed: int) -> "RNGBundle":
        return cls(seed=seed, py=random.Random(seed), np=np.random.default_rng(seed))


def trunc_normal(rng: np.random.Generator, mu: float, sigma: float, low: float, high: float) -> float:
    a = (low - mu) / sigma
    b = (high - mu) / sigma
    return float(truncnorm.rvs(a, b, loc=mu, scale=sigma, random_state=rng))


def rejection_sample_cycle_days(rng: np.random.Generator, mu: float, sigma: float, low: float, high: float,
                                clamp_low: int = 30, clamp_high: int = 90, max_iter: int = 200) -> int:
    """Sample from TruncNorm and reject anything outside [clamp_low, clamp_high]. Bias toward upper end is OK."""
    for _ in range(max_iter):
        v = trunc_normal(rng, mu, sigma, low, high)
        if clamp_low <= v <= clamp_high:
            return int(round(v))
    return int(round(min(max(mu, clamp_low), clamp_high)))


_BUSINESS_START = 9
_BUSINESS_END = 18


def sample_business_datetime(rng: np.random.Generator, base_date: datetime) -> datetime:
    """Return a datetime on `base_date` between 09:00 and 18:00 local-ish (UTC). Mon-Fri only."""
    d = base_date
    # bump to next weekday if weekend
    while d.weekday() >= 5:
        d = d + timedelta(days=1)
    hour = int(rng.integers(_BUSINESS_START, _BUSINESS_END))
    minute = int(rng.integers(0, 60))
    return d.replace(hour=hour, minute=minute, second=0, microsecond=0)


def add_business_hours(dt: datetime, hours: float) -> datetime:
    """Add hours, keeping result inside Mon-Fri 09:00-18:00."""
    cursor = dt
    remaining = float(hours)
    while remaining > 0:
        # if outside business window or weekend, jump to next 09:00
        if cursor.weekday() >= 5 or cursor.hour >= _BUSINESS_END:
            cursor = (cursor + timedelta(days=1)).replace(hour=_BUSINESS_START, minute=0, second=0, microsecond=0)
            while cursor.weekday() >= 5:
                cursor = cursor + timedelta(days=1)
            continue
        if cursor.hour < _BUSINESS_START:
            cursor = cursor.replace(hour=_BUSINESS_START, minute=0, second=0, microsecond=0)
            continue
        room = (_BUSINESS_END - cursor.hour) - cursor.minute / 60.0
        step = min(remaining, room)
        cursor = cursor + timedelta(hours=step)
        remaining -= step
    return cursor


def slugify(value: str) -> str:
    value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    value = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    return value or "company"


def short_hash(text: str, n: int = 8) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def now_anchor(seed: int) -> datetime:
    """A 'now' anchor derived from seed → fully deterministic. We anchor at 2026-04-30 18:00 UTC."""
    # Seed influences nothing here; we keep a fixed anchor so opened_at distributions are reproducible.
    _ = seed
    return datetime(2026, 4, 30, 18, 0, 0, tzinfo=timezone.utc).replace(tzinfo=None)


def utc_iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")
