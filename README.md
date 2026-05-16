# ProspectIQ — Synthetic B2B Pipeline Data Generator

Implementation of the TSA Technical Challenge. Generates realistic, interconnected demo data for a B2B sales product (companies → contacts → deals → emails → meetings) that satisfies both **structural validation** (FKs, timeline, sentiment ranges, latency) and **qualitative richness** (thread memory, industry trackers, role-aware tone).

> System design: [docs/ProspectIQ_System_Design.pdf](docs/ProspectIQ_System_Design.pdf) (also as `.docx`). Challenge brief: [docs/TSA Technical Challenge (candidates).docx](docs/TSA%20Technical%20Challenge%20%28candidates%29.docx).

## Para o avaliador apressado (4 arquivos)

1. [`src/prospectiq/cli.py`](src/prospectiq/cli.py) — entry point. Wires skeleton → content → validation → quality report.
2. [`src/prospectiq/skeleton.py`](src/prospectiq/skeleton.py) — deterministic engine. Generates every quantitative/categorical field, including the stratified sentiment sampler that prevents range overshoots in deals with few emails.
3. [`src/prospectiq/content.py`](src/prospectiq/content.py) — content engine. Jinja templates by default; Ollama via Instructor when available, with a disk cache that makes re-runs bit-identical.
4. [`src/prospectiq/validation.py`](src/prospectiq/validation.py) — relational integrity, thread continuity, deal-window coherence.

## Setup

```bash
pip install -e .          # core deps
pip install -e .[test]    # adds pytest + hypothesis
pip install -e .[llm]     # adds instructor + ollama (optional)
```

Python ≥ 3.11 (uses `StrEnum`). Windows, macOS, Linux all work.

## Run

```bash
# Full scenario (15 companies, 4 industries, default)
python -m prospectiq generate --seed 42

# Quick demo (2 companies, ~3s)
python -m prospectiq generate --seed 42 --companies 2 --industries saas,healthcare

# With Ollama (auto-falls back to Jinja if not installed)
python -m prospectiq generate --seed 42 --llm --llm-model llama3.1:8b

# Outputs only CSV (skip JSON)
python -m prospectiq generate --seed 42 --formats csv

# Custom industries (subset of: saas, healthcare, finserv, manufacturing)
python -m prospectiq generate --seed 42 --industries saas,manufacturing
```

Or via `make` (Linux/macOS):

```bash
make demo                # 2 companies, ~3s
make run                 # 15 companies, ~10s without LLM
make verify-deterministic   # runs twice and diffs → proves seed reproducibility
make test                # pytest + hypothesis
```

On Windows, use the PowerShell helper:

```powershell
.\run.ps1 demo
.\run.ps1 run
.\run.ps1 verify-deterministic
.\run.ps1 test
```

## Expected outputs

After `make run`, `output/` contains:

| File | Records (15 companies, seed=42) |
|---|---|
| `companies.csv` / `.json` | 15 |
| `contacts.csv` / `.json` | ~60–70 |
| `sales_reps.csv` / `.json` | 11 |
| `deals.csv` / `.json` | ~18–24 (1–2 per company) |
| `emails.csv` / `.json` | ~280–320 |
| `meetings.csv` / `.json` | ~75–85 |
| `quality_report.html` | summary, sentiment-by-health, latency, per-industry tracker coverage |

Re-running with the same `--seed` produces byte-identical CSV/JSON. The cache (`.cache/content/`) makes subsequent re-runs instant even when `--llm` is on.

## How it works (one paragraph)

Two engines communicate through a single contract (`DealContext`). The **skeleton engine** is purely deterministic — Faker + NumPy + Pydantic decide every ID, FK, timestamp, sentiment label, latency, no-show flag, tracker, and stage path. The **content engine** fills only free text: email subject/body, meeting notes, company/contact one-liners. By default it uses Jinja templates (no network, runs in seconds, zero deps). Pass `--llm` and it routes the same template prompts through Ollama via Instructor with `temperature=0`, validates the JSON output with Pydantic, and caches every result on disk keyed by hash. Re-runs with the same seed are bit-identical regardless of whether the LLM was ever invoked. Validation runs at three layers: Pydantic at record construction, cross-column checks over DataFrames (FK resolution, thread continuity, deal-window coherence), and property-based tests with Hypothesis.

## CLI reference

```
python -m prospectiq generate [OPTIONS]

  --seed INT             RNG seed [default: 42]
  --companies INT        Number of companies [default: 15]
  --industries STR       CSV of pack keys [default: saas,healthcare,finserv,manufacturing]
  --out PATH             Output directory [default: output]
  --formats STR          CSV of output formats [default: csv,json]
  --llm / --no-llm       Use Ollama when available [default: --no-llm]
  --llm-model STR        Ollama model id [default: llama3.1:8b]
  --packs-dir PATH       [default: industry_packs]
  --prompts-dir PATH     [default: prompts]
  --cache-dir PATH       [default: .cache/content]
  --quiet                Suppress progress bar
```

Exit code is 1 if any validation check fails (FK, timeline, thread continuity).

## Adding a new industry

Drop a YAML in `industry_packs/`. See `industry_packs/saas.yaml` for the full schema:

```yaml
key: education
industry: Education
deal_cycle_days: { Enterprise: {mu: 110, sigma: 20, low: 60, high: 90} }
acv_usd: { Enterprise: {min: 80000, max: 600000} }
base_acv: { Enterprise: 150000 }
role_pools: { buyer: [Provost, Dean of Students], technical: [Registrar Tech Lead] }
trackers:
  compliance: [FERPA, accessibility, Title IX, IRB, SSO/SAML]
  technical:  [SIS integration, LMS, Banner, Workday Student]
  business:   [retention, time-to-degree]
email_topics_by_stage: { Prospecting: ["enrollment cliff"] }
meeting_titles_by_stage: { Demo: "SIS Workflow Demo" }
loss_reasons: [in-house build, faculty pushback]
```

Then add `education` to `--industries`. No code changes needed unless the industry has bespoke logic (then subclass `IndustryPack`).

## Project layout

```
src/prospectiq/
  cli.py             Typer CLI
  models.py          Pydantic models + StrEnum types (output schema + slots + LLM responses)
  packs.py           IndustryPack loader (Strategy)
  skeleton.py        Skeleton engine — deterministic generation
  content.py         Content engine — Jinja default, Ollama+Instructor optional, diskcache
  threads.py         Running summary + thread builder
  validation.py      Cross-column validators over DataFrames
  quality_report.py  HTML quality report
  repository.py      CSV + JSON sinks (Repository pattern)
  utils.py           RNG bundle, truncnorm + rejection sampling, business-hours helpers
industry_packs/      YAML packs: saas, healthcare, finserv, manufacturing
prompts/             Jinja templates used both as Jinja output and as LLM prompts
tests/               pytest + hypothesis (13 tests)
docs/ProspectIQ_System_Design.pdf  Full design document (also .docx)
docs/TSA Technical Challenge (candidates).docx  Original challenge brief
```

## License & credits

Built for the TSA Technical Challenge (May 2026). Stack is 100% open-source. No network calls unless `--llm` is set and Ollama is installed.
