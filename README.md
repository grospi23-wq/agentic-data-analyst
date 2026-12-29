# Agentic Data Analyst

![CI](https://img.shields.io/github/actions/workflow/status/grospi23-wq/agentic-data-analyst/ci.yml?label=CI&style=flat)
![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)
![Pydantic-AI](https://img.shields.io/badge/Framework-Pydantic--AI-orange)
![Pandas](https://img.shields.io/badge/Data-Pandas-150458)
![SQLite](https://img.shields.io/badge/Memory-aiosqlite-003B57)
![Logfire](https://img.shields.io/badge/Observability-Logfire-red)

A multi-agent data analysis engine for CSV, Excel, and SQL sources that turns raw tables into evidence-backed, native PowerPoint presentations.

Specialized LLM agents plan the analysis, explore hypotheses, and audit findings, while a deterministic computation and validation engine enforces exact arithmetic, join-multiplicity contracts, and read-back-verified slide rendering before publication.

## Demo

*An illustrated walkthrough of the agent workflow and verification safeguards, featuring a slide from a separate system-generated retail report.*

[![Agentic Data Analyst — animated workflow preview](./assets/demo/agentic-data-analyst-preview.gif)](https://github.com/grospi23-wq/agentic-data-analyst/releases/download/demo-v1/Agentic-Data-Analyst.mp4)

**[Download the full 60-second demo (MP4)](https://github.com/grospi23-wq/agentic-data-analyst/releases/download/demo-v1/Agentic-Data-Analyst.mp4)**

### Sample Verified Output (Offline, Reproducible)

Every published number and chart series comes from the deterministic measurement engine (`lib/measurements.py`), not free-form LLM arithmetic. On the repository's public [`tests/golden/datasets/sales_pareto.csv`](tests/golden/datasets/sales_pareto.csv) (200 rows, 4 regions), a Pareto sum measurement over `sales_amount` grouped by `region` produces:

| Rank | Region | Rows (`valid` / `eligible`) | `sales_amount` Sum | Share (%) | Cumulative Share (%) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `North` | 55 / 55 | `31200.07905025009` | `31.199877776803665` | `31.199877776803665` |
| 2 | `West` | 58 / 58 | `26183.963537763782` | `26.183794623557705` | `57.383672400361371` |
| 3 | `East` | 47 / 47 | `22687.102769896367` | `22.686956414133725` | `80.070628814495095` |
| 4 | `South` | 40 / 40 | `19929.499751817` | `19.929371185504905` | `100` |
| **Total** | **All included** | **200 / 200** | **`100000.64510972724`** | **`100`** | — |

*Precision disclosure recorded in output: `binary floating input (17 significant digits)` · Unit: `source column units` · `filter_unknown: 0`, `missing_key_rows: 0`, `omitted_groups: 0`.*

Reproduce this output locally without an API key:

```bash
uv run python -c '
import json
from lib.data_discovery_lib import load_file_discovery
from lib.measurements import MeasurementSpec, calculate

_, frames = load_file_discovery("tests/golden/datasets/sales_pareto.csv")
spec = MeasurementSpec.model_validate({
    "table": "sales_pareto", "method": "sum", "column": "sales_amount",
    "grouping": {"columns": ["region"], "missing": "exclude", "view": "pareto", "limit": 5},
})
print(json.dumps(calculate(spec, frames["sales_pareto"]).model_dump(mode="json"), indent=2))
'
```

## The Problem

LLM-based data analysis tools commonly fail on real business tables because they:

1. **Fabricate or drift on numbers** through approximate float math, unverified Python printouts, or hallucinated prose citations.
2. **Silently inflate aggregates on joins** when many-to-one or many-to-many merges replicate source rows.
3. **Misread messy spreadsheets and CSVs** by coercing identifier codes (`001` -> `1`), swallowing formula errors, or summing Excel totals/footer rows.
4. **Emit static chart images** instead of editable slides with traceable provenance.

## Architecture & Pipeline

The service routes CSV, single-sheet Excel, multi-sheet Excel, and SQL sources through a six-phase pipeline that separates LLM reasoning from deterministic computation, verification, and rendering:

```mermaid
flowchart TD
    Input["CLI (main.py) / Gradio GUI (gui.py)"] --> Service["Service Layer (service_layer.py): 50 MB guard, path resolution, route selection"]
    Service --> P1["Phase 1: Deterministic Preflight & Ingestion (CSV/Excel/SQL discovery, population manifests, SHA-256 frame digests, scoped SQLite memory load)"]
    P1 --> P2["Phase 2: CDO Strategy (LLM Planner: schema metadata, key overlap counts, bounded planning summary; no raw rows)"]
    P2 --> P3["Phase 3: Relational Joins (multi-sheet/SQL only: pre-merge cardinality check, post-merge lineage & fan-out audit)"]
    P3 --> P4["Phase 4: Deterministic Profiling (missingness, exact Tukey 1.5xIQR outliers, Pearson correlations; omits fanned-out columns)"]
    P4 --> P5["Phase 5: Synthesis, Verification & Review Loop (up to 4 attempts)"]

    subgraph P5Loop["Phase 5 Attempt Loop"]
        Analyst["Senior Analyst (LLM): explore via execute_python_analysis, cite verified measure_table claims"]
        Reconcile["Deterministic Compiler & Validator: selection reconciliation, independent claim recomputation, chart/literal checks"]
        Correct["Optional 1-Shot Tool-Free Text Correction (localized citation/literal fixes only)"]
        Critic["Independent Critic Auditor (LLM, no tools): audits compiled report, evidence catalog, checks & blocker resolutions"]
        Analyst --> Reconcile
        Reconcile -->|"Localized text issue"| Correct
        Correct --> Reconcile
        Reconcile -->|"Structurally eligible"| Critic
        Critic -->|"Rejected (retry / localized revision)"| Analyst
    end

    P5 --> P5Loop
    Critic -->|"Approved & blockers resolved"| P55["Phase 5.5: Scoped Memory Persistence (multi-sheet/SQL only)"]
    P55 --> P6["Phase 6: Deterministic Presentation (PresentationSpec -> python-pptx native charts/tables/notes -> read-back validation -> atomic publish)"]
```

### Core Safeguards

- **Exact rational arithmetic:** `lib/measurements.py` and `lib/descriptive_statistics.py` evaluate counts, sums, ratios of sums, grouped rankings, quartiles, Tukey fences, variances, standard deviations, and Pearson correlations using exact `Fraction` arithmetic and verified midpoint square roots.
- **Runtime frame integrity:** Discovery, backend preflight, and deterministic validation share one SHA-256 `frame_digest` over shape, typed axes, dtypes, and values (`lib/frame_integrity.py`), isolating verified measurements from exploratory Python mutations.
- **Contract-bound relational joins:** `lib/joins.py` checks exact directional cardinality before merging, reconciles source-position pairs and column lineage after merging, and automatically excludes repeated-row columns from numeric profiling and fan-out-sensitive source aggregates.
- **Citation-compiled reports & provenance-bound review:** The Analyst selects attempt-scoped evidence references (`[[ev:...]]`), which the compiler expands and independently recomputes before Critic review. Active `severity="block"` findings carry stable IDs and provenance digests across retries.
- **Native, read-back-validated PowerPoint output:** `lib/presentation.py` and `pptx_renderer.py` render editable `python-pptx` slides, native charts, and canonical speaker notes, then reopen the staged `.pptx` and embedded chart workbooks to verify every label, value, and separation bound before atomic publication.
- **Scoped SQLite planning memory:** Multi-sheet and SQL missions can consult prior join hints and quality warnings scoped by dataset fingerprint or explicit `--refresh-family` (`memory_manager.py`).

## Quick Start

### 1. Install

Install Git and [uv](https://docs.astral.sh/uv/). The repository pins Python 3.12. CLI help and GUI startup require no API credentials.

```bash
git clone https://github.com/grospi23-wq/agentic-data-analyst.git
cd agentic-data-analyst
uv sync --locked
uv run python main.py --help
uv run python gui.py
```

### 2. Configure for Live Analysis

Copy `.env.example` to `.env` in the repository root and set your [OpenRouter](https://openrouter.ai/) API key and execution backend:

```env
OPENROUTER_API_KEY=your_key_here
EXECUTION_BACKEND=local
```

> **Security note:** `EXECUTION_BACKEND=local` runs model-generated Python with your host user permissions. It is **not** a security sandbox. Use it only for trusted local development with data you are authorized to share with your configured model provider. Restart the GUI after changing `.env`.

### 3. Run an Analysis

The commands below send requests to the configured model provider and may incur charges. The first uses a CSV included in the repository; for Excel or SQL, pass your own workbook path or SQLAlchemy URL:

```bash
uv run python main.py tests/golden/datasets/sales_pareto.csv
uv run python main.py ./workbook.xlsx
uv run python main.py ./workbook.xlsx --sheet "Q4 Report"
```

See [docs/configuration-and-operations.md](docs/configuration-and-operations.md) for per-role model overrides, `openai/gpt-5.4-mini` reasoning effort settings, output token limits, opt-in Logfire/Gradio telemetry, path resolution, and `--refresh-family` memory scoping.

## Scope and Limitations

- **Local execution is unsandboxed:** Missing or invalid `EXECUTION_BACKEND` stops the mission. The experimental `e2b` backend is currently unavailable; setting `E2B_API_KEY` never enables cloud execution and a failed selection never falls back to local execution.
- **Model-provider data visibility:** Strategy prompts omit discovery sample rows and cell values, but during Phase 5 exploration and grouped measurements the Analyst can receive cell values and group labels through tool results sent to the configured model provider.
- **What verification covers—and does not cover:** `scoped_checks_passed` indicates that scoped deterministic aggregate validation passed; presentation rendering, read-back verification, and publication are tracked as separate outcomes. It does **not** verify qualitative meaning, causal inference, quantities written in words, or whether the analysis discovered the most decision-relevant pattern. See [docs/architecture-and-eval-lessons.md](docs/architecture-and-eval-lessons.md) for concrete findings from independent evaluation.
- **Operational bounds & exit codes:** Input files are capped at 50 MB (`service_layer.py`). CLI exit codes are `0` (completed with presentation), `1` (incomplete execution), `2` (Critic rejection), and `3` (presentation failure).

## Project Structure

| Path | Responsibility |
| --- | --- |
| `main.py`, `gui.py` | CLI and Gradio web entrypoints |
| `service_layer.py` | 50 MB size guard, path resolution, and route selection |
| `missions.py` | Six-phase orchestration for single-sheet, multi-sheet, and SQL missions |
| `agents.py`, `prompt_builders.py`, `prompts/` | Pydantic-AI agent definitions, tool wrappers, and role/domain prompts |
| `schema.py` | Typed contracts (`AnalysisStrategy`, `MultiSheetStrategy`, `AnalystDraft`, `CriticReport`, `MissionResult`) |
| `lib/data_discovery_lib.py`, `lib/csv_ingestion.py`, `lib/population.py` | Schema/semantic discovery, strict CSV typing, and Excel row-population manifests |
| `lib/joins.py`, `lib/frame_integrity.py` | Cardinality-checked relational joins, lineage audits, and SHA-256 frame digests |
| `lib/measurements.py`, `lib/descriptive_statistics.py`, `lib/grouped_measurements.py` | Exact rational measurement engine and Tukey/Pearson primitives |
| `lib/validation.py`, `lib/report_compiler.py`, `lib/revision.py`, `lib/selection.py` | Claim recomputation, citation compilation, selection reconciliation, and blocker continuity |
| `lib/presentation.py`, `lib/evidence_charts.py`, `pptx_renderer.py` | Deterministic `PresentationSpec`, chart precision checks, and read-back-validated `.pptx` rendering |
| `memory_manager.py`, `memory_schema.py` | Scoped async SQLite history (`aiosqlite`) |

## Documentation

| Document | Contents |
| --- | --- |
| [docs/architecture-and-eval-lessons.md](docs/architecture-and-eval-lessons.md) | What deterministic verification catches, what it misses, and how independent evaluation reshaped the roadmap |
| [docs/configuration-and-operations.md](docs/configuration-and-operations.md) | Model/reasoning/token configuration, opt-in telemetry, WSL/Windows path resolution, and scoped SQLite memory |
| [docs/data-ingestion-and-joins.md](docs/data-ingestion-and-joins.md) | CSV type inference and explicit policies, Excel analytical row populations, semantic column discovery, and relational join contracts |
| [docs/verification-and-publication.md](docs/verification-and-publication.md) | Exploratory profiling precision, verified measurement catalog, structured exploration, chart precision guards, validation/Critic contracts, and PPTX publication |
