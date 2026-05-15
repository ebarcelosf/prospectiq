"""Repository pattern — CSV + JSON sinks. Pluggable to Parquet/DuckDB later."""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Iterable

from pydantic import BaseModel


def _to_serializable(v):
    if isinstance(v, datetime):
        return v.isoformat(timespec="seconds")
    return v


def _row_for_csv(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, list):
            out[k] = json.dumps(v, default=str)
        elif isinstance(v, datetime):
            out[k] = v.isoformat(timespec="seconds")
        else:
            out[k] = v
    return out


def write_csv(path: Path, records: Iterable[BaseModel]) -> None:
    rows = [r.model_dump(mode="json") for r in records]
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(_row_for_csv(r))


def write_json(path: Path, records: Iterable[BaseModel]) -> None:
    rows = [r.model_dump(mode="json") for r in records]
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")


def save_all(out_dir: Path, *,
             companies, contacts, sales_reps, deals, emails, meetings,
             formats: list[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    bundles = {
        "companies": companies,
        "contacts": contacts,
        "sales_reps": sales_reps,
        "deals": deals,
        "emails": emails,
        "meetings": meetings,
    }
    for name, records in bundles.items():
        if "csv" in formats:
            write_csv(out_dir / f"{name}.csv", records)
        if "json" in formats:
            write_json(out_dir / f"{name}.json", records)
