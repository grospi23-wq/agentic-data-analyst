# 🧠 Agentic Data Analyst: Autonomous Relational Data Engine

![CI](https://img.shields.io/github/actions/workflow/status/grospi23-wq/agentic-data-analyst/ci.yml?label=CI&style=flat)
![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)
![Pydantic-AI](https://img.shields.io/badge/Framework-Pydantic--AI-orange)
![Pandas](https://img.shields.io/badge/Data-Pandas-150458)
![SQLite](https://img.shields.io/badge/Memory-aiosqlite-003B57)
![Logfire](https://img.shields.io/badge/Observability-Logfire-red)

A multi-agent AI system that turns raw business data into evidence-backed PowerPoint presentations.

Specialized agents plan the analysis, investigate the data, and review findings. A deterministic computation engine verifies numerical claims before publication.

## See it in action

*An illustrated walkthrough of the agent workflow and verification safeguards, featuring a slide from a separate system-generated retail report.*

[![Agentic Data Analyst — animated workflow preview](./assets/demo/agentic-data-analyst-preview.gif)](https://github.com/grospi23-wq/agentic-data-analyst/releases/download/demo-v1/Agentic-Data-Analyst.mp4)

**[Download the full 60-second demo (MP4)](https://github.com/grospi23-wq/agentic-data-analyst/releases/download/demo-v1/Agentic-Data-Analyst.mp4)**

**Autonomous analysis. Verifiable results.**

## 🎯 The Problem it Solves
Standard LLM-based analysis often fails on real-world relational data because it:
1. **Hallucinates table relationships** and column names.
2. **Exceeds context windows** by attempting to process raw data rows.
3. **Repeats analytical mistakes** due to a lack of memory between runs.
4. **Produces static, uneditable images** for charts that cannot be adjusted by business users.

## 🏗️ Core Architectural Innovations

### 1. Deterministic Discovery & Join Planning
The `data_discovery_lib` preprocessing layer reports observed key overlap, coverage and multiplicity for candidate joins. Strategy prompts include schema, population and relationship metadata and omit discovery samples. During exploration, the Analyst can receive individual cell values and rows through tool results. Use only data you are authorized to share with the configured model provider.

### 2. Persistent Memory & Schema Fingerprinting
The multi-sheet and SQL planner can consult prior joins and quality warnings from
the same dataset. Each join still requires a fresh contract and audit. The Critic
reviews current evidence independently. Prior warnings never waive a current finding.

### 3. "Trust but Verify" Python Execution
The Analyst can explore tables with `execute_python_analysis`. Publication requires independently checked aggregate claims backed by the local profiler or the fixed `measure_table` tool.

### 4. Dynamic Domain Specialist Routing
The system automatically classifies the dataset into domains such as RETAIL, FINANCE, SPORTS, or HEALTHCARE. This drives a "Specialist Agency" model where the Analyst adopts domain-specific frameworks (e.g., Pareto 80/20, Bimodal Distribution Detection, Paradox Flagging).

### 5. Native PowerPoint Rendering via DTOs
The application resolves the section order into a `PresentationSpec` using reviewed content. It renders native, editable PowerPoint objects with `python-pptx` and checks the saved file before publication.

### 6. Source paths and analyst memory
An exact local path wins. Use `./sales.csv` or an absolute path to require a particular
location. Directory-qualified paths never fall back to a different directory.
On WSL, Windows separators and drive paths such as `C:\Users\Pat\Downloads\sales.csv`
are supported. An existing literal filename containing a backslash takes precedence.

For a missing bare filename, lookup is literal and case-insensitive. It covers the
working directory, project root, their `data` folders, and `Downloads`, `Desktop` and
`Documents` under the local home. Set `WSL_USER` to a single Windows profile name
to include those three folders under `/mnt/c/Users/<name>`. Explicit paths work
without this setting. Working-directory searches skip the Windows profiles tree
when launched at or above `/mnt/c/Users`. Multiple matches require an explicit path.
For SQLite URLs, use standard SQLAlchemy syntax. For a filename containing `?`,
pass the literal path to `execute_sql_mission` or use a percent-encoded SQLite
`file:` URI with `uri=true`. Repeated or invalid SQLite URI modes fail preflight.

Multi-sheet and SQL missions keep using `analyst_memory.db` in the launch directory
by default. Set `ANALYST_MEMORY_DB` to a separate filesystem path to override it.
An explicit `MemoryManager(db_path)` takes precedence. Changing the location leaves
existing history in place. A source overlapping memory or SQLite journal, WAL or
shared-memory files fails preflight, including through symlinks and hard links.

#### Choosing a history scope

By default, a local file must have the same resolved path, source type, structural
signature and ordered analytical frame fingerprints to reuse history. Moving a
file or changing its data starts a separate history. Non-file SQL sources run
without history by default because connection strings can contain secrets and
do not reliably identify a dataset.

To share history across refreshes, pass the same case-sensitive `refresh_family`
to `run_analysis_pipeline`, `execute_multi_sheet_mission` or `execute_sql_mission`.
For example, use `await run_analysis_pipeline(path, refresh_family="retail-west")`,
the CLI option `--refresh-family retail-west`, or the GUI refresh family field.
Choose a distinct name for each dataset and trust boundary. The name replaces
the path and snapshot checks. Source type, sheet and column names, and the Excel
population manifest must still match. Changes in Excel row ranges or counts can
therefore start a new history even with the same family name. Single-sheet routes
do not use memory.

Scoped keys use a versioned digest. The planner receives up to ten recent join
hints and ten recent warnings, with bounded text. Keys, source paths and family
names stay out of the planning request. Free-text findings may contain sensitive
information. Protect the memory database accordingly.

Legacy history stays under its original keys and remains readable via
`await manager.load(legacy_hash)`. Missions never automatically adopt it.
New warnings use the additive `quality_warnings_v2` table. Each final paired
Critic decision counts once, including a rejection without warnings. Retries
and missions without a final review do not count. A finding type and subject
count once per review, keeping the last explanation and original first-seen
time. Accepted and draft records are separate. Legacy provenance is unknown.

`memory_status` and `memory_notices` describe the outcome. The CLI and GUI
display notices alongside the analysis result. If history cannot be opened
or read, the mission continues without reading hints or saving updates.
Individual invalid rows are skipped and the family is read-only for that run.
Write failures roll back the review and are disclosed separately from publication.

Join pruning is manual. `await manager.prune_stale_joins(schema_hash, older_than_days=365)`
requires a positive integer and removes only joins strictly older than that many
elapsed 24-hour periods. Records with unreadable or timezone-free timestamps are retained.

## 🤖 The Multi-Agent Pipeline
The analysis uses the appropriate CDO, the Analyst, an optional text correction and the independent Critic before deterministic presentation generation.
* **Chief Data Officer (CDO):** Defines high-level strategy and join maps (single-sheet and multi-sheet variants).
* **Senior Analyst:** Explores hypotheses with `execute_python_analysis` and cites independently recomputed `measure_table` results for quantitative findings, grouped comparisons and descriptive statistics.
* **Validation and correction** run before independent review. Only localized text defects can trigger a single tool-free correction request.
* **Critic Auditor:** Ruthless evaluator blocking structural failures (math errors, ID misuse, hallucinations).
* **Deterministic Presentation (no model):** Application code orders the reviewed sections (title, hypothesis, report, aggregates, charts, limitations), then renders, re-validates and atomically publishes the PPTX.

## 🚀 Quick Start

### Installation
Install Git and [uv](https://docs.astral.sh/uv/). The project pins Python 3.12.
Run these commands from a terminal. CLI help and GUI startup require no credentials.

```bash
git clone https://github.com/grospi23-wq/agentic-data-analyst.git
cd agentic-data-analyst
uv sync --locked
uv run python main.py --help
uv run python gui.py
```

### Run an analysis
For analysis, copy `.env.example` to `.env` in the project root if you do not already
have one. Set your [OpenRouter](https://openrouter.ai/) API key and choose a backend.
The following setup runs model-generated Python with your user permissions. Use it
only for trusted local development. Restart the GUI after changing settings.

```env
OPENROUTER_API_KEY=your_key_here
EXECUTION_BACKEND=local
```

To opt in to role-level reasoning effort on `openai/gpt-5.4-mini`, set the corresponding
role model and effort variables independently. Both CDO planner routes share CDO settings,
and Correction uses `OPENROUTER_ANALYST_MODEL` while keeping its own effort setting and
2,000-token single-request cap.

```env
OPENROUTER_CDO_MODEL=openai/gpt-5.4-mini
OPENROUTER_CDO_REASONING_EFFORT=medium
OPENROUTER_ANALYST_MODEL=openai/gpt-5.4-mini
OPENROUTER_ANALYST_REASONING_EFFORT=medium
OPENROUTER_CRITIC_MODEL=openai/gpt-5.4-mini
OPENROUTER_CRITIC_REASONING_EFFORT=high
# Leave OPENROUTER_CORRECTION_REASONING_EFFORT unset for provider default, or set none/low.
```

Leave any effort variable unset to keep the provider default (distinct from explicit `none`,
which sends `{"reasoning": {"effort": "none"}}`). Supported explicit values are `none`, `low`,
`medium`, and `high` for CDO and Analyst, `high` only for Critic, and `none` or `low` for
Correction. Empty, malformed, or unsupported values—or enabling reasoning effort with any
other model, including `openrouter/auto`—raise a configuration error.

To opt in to custom per-request maximum output tokens for the Analyst or Critic,
set either or both of these variables to an integer between `1000` and `16000`
(for example, `16000`):

```env
OPENROUTER_ANALYST_MAX_TOKENS=16000
OPENROUTER_CRITIC_MAX_TOKENS=16000
```

Leave them unset to preserve the defaults (`8000` for Analyst and `5000` for Critic).
Empty, malformed, signed, whitespace-padded, or out-of-range values raise a
configuration error. CDO (`8000`) and Correction (`2000`) keep their fixed caps.

The following commands send requests to the configured model provider and may incur
charges. The first uses a CSV included in the repository. For Excel, substitute your
own workbook path and sheet name.

```bash
uv run python main.py tests/golden/datasets/sales_pareto.csv
uv run python main.py ./workbook.xlsx
uv run python main.py ./workbook.xlsx --sheet "Q4 Report"
```

### Optional telemetry
CLI and GUI Logfire export is off by default, even with a token or saved credentials.
Set `LOGFIRE_SEND_TO_LOGFIRE=true` and provide `LOGFIRE_TOKEN` or configured SDK
credentials to enable it. Set `LOGFIRE_SEND_TO_LOGFIRE=if-token-present` to opt in when credentials
are available. Set `LOGFIRE_SEND_TO_LOGFIRE=false` to disable Logfire export.
The application propagates SDK configuration errors. Process settings take
precedence over `.env`.

Gradio usage analytics are disabled unless you set `GRADIO_ANALYTICS_ENABLED=True`.
Separately configured OpenTelemetry exporter endpoints can also receive telemetry.
Leave them unset for local-only logging. Model requests are independent of telemetry.

## Scope and Limitations

For trusted local development, explicitly set `EXECUTION_BACKEND=local` in the process environment or in `.env`. The process environment takes precedence. LocalExecBackend runs model-generated Python with the permissions of the host process. It is not a security sandbox. The agents still use the configured model provider. Missing or invalid backend selection stops the mission. The experimental `e2b` selection is unavailable pending data-transfer, output and session fixes. Existing E2B credentials can remain configured. A key never enables cloud execution and a failed selection never falls back to local execution.

Before calling the planner, each route checks table availability, row counts and a known calculation through the execution backend. The check establishes data access only. Completion reports distinguish execution, Critic decision and score, and creation of a new presentation. CLI exit codes are 0 for completed analysis with a presentation, 1 for incomplete execution, 2 for Critic rejection, and 3 for presentation failure.

## 🛠️ Tech Stack
* **Orchestration:** Pydantic-AI
* **Observability:** Logfire with optional export
* **Database:** aiosqlite (Async SQLite)
* **Data Engine:** Pandas, NumPy
* **Presentation:** python-pptx

## 📁 Project Structure
Key modules:
* **missions.py** — Orchestration layer for single-sheet, multi-sheet, and SQL analysis missions.
* **lib/path_utils.py** — Universal path resolution (WSL/Windows).
* **lib/data_discovery_lib.py** — Metadata/schema discovery for Excel, CSV, and SQL.
* **lib/mission_utils.py** — UI and formatting utilities for missions (e.g. `format_rewrites`, `print_rejection_detail`).
* **schema.py** — Pydantic models (e.g. `CriticReport`, `AnalystOutput`, `MultiSheetStrategy`).
* **memory_manager.py** — Persistent memory and schema fingerprinting.

## 🧠 Engineering Lessons Learned
1. From Notebooks to Production Architecture
The project started as a series of exploratory Jupyter Notebooks. The key challenge was transitioning to a Modular Multi-Agent System. By refactoring logic into discrete services (like service_layer.py and memory_manager.py), we achieved a strict Separation of Concerns, making the system testable and scalable beyond a single script.

2. Analyst tools
The Analyst uses `execute_python_analysis` to explore hypotheses and `measure_table` for typed, reproducible measurements. Exploration alone cannot support a published quantitative claim.

3. Scoped planning history
Unrelated databases can have identical table and column names. The planner uses
dataset-specific history unless the operator explicitly selects a refresh family.

4. Model settings
The CDO, Analyst and Critic default to `openrouter/auto`. Leave the role overrides
unset to use that default. The application sets output token limits by role and
leaves sampling parameters such as temperature to the provider.

## 🗺️ Strategic Roadmap: Path to Production

To evolve this engine into a scalable SaaS product, the following architectural milestones are planned:

* **Production-Scale Task Queue:** Transitioning from synchronous execution to an **Async Job Queue (Celery/Redis)**. This will allow the system to handle datasets far exceeding the current 50MB safety guard by offloading heavy Pandas computations to dedicated workers.
* **CI/CD Evaluation Harness:** Implementing an automated testing suite that runs the agents against "Golden Datasets." This harness will track **Critic Consistency Scores** over time, ensuring that prompt engineering updates do not degrade analytical accuracy.
* **Cloud-Native Data Connectors:** Expanding beyond local files to direct API integrations with **Google Sheets, Notion, and BigQuery**, allowing for real-time analysis of live business data.
* **Human-in-the-Loop (HITL) Checkpoints:** Adding an optional step where users can approve the "Join Map" generated during the Discovery Phase before the Analyst agent begins expensive computation.

### CSV source integrity

The service reads a CSV as one table named after the file stem. It uses Python's
`csv.reader` with UTF-8 (optional BOM), comma separators, double quotes, doubled
quotes for escaping, and LF, CRLF or CR line endings. Quoted fields can contain
commas and line breaks. Embedded line endings and Unicode text are preserved.
The first logical record must supply one nonblank header per column. Header names
are case-sensitive and kept verbatim. Names that coincide after trimming surrounding
whitespace are rejected. Malformed quoting, invalid UTF-8, fields beyond the Python
CSV parser's size limit and nonblank records of the wrong width stop loading.

Every subsequent logical record contributes one ordered row. A blank line outside
quotes supplies one empty field per column. In a one-column file, `x\n1\n\n2\n`
therefore has three data records. A final line terminator adds no row. A quoted
empty field is also empty. Both are missing by default. Literal `NA`, `N/A`,
`NULL`, `None` and `NaN` remain text. Spaces are significant.

#### Type inference and precision

The reader considers every nonmissing field in a column before assigning types.
Quoting controls CSV syntax only. Automatic numeric input uses ASCII digits, an
optional leading minus and an unpadded integer part. Fractions need digits on
both sides of the point. Scientific notation needs a decimal point or a signed
exponent, so `1.2e3` and `1e-3` are numeric while `1E3` stays text. Exponents
use at most four digits. A leading plus, padded integers, `-0`, whitespace,
underscores, Unicode digits, nonfinite tokens, dates and boolean words keep the
column textual. For example, `001` and `1` stay distinct in the same column.

* Integers remain exact, including nullable signed and unsigned 64-bit values.
  Larger integers use Python objects. The verified integer limit is 512 digits.
  Mixed integers and floats retain their individual types. Strict joins reject
  mixed keys. Verified summaries reject mixed columns with integer magnitudes
  above 2^53. Numeric predicates still compare these values directly.
* Fractional and scientific inputs must pass the verified Decimal bounds and
  produce a finite binary64 with `Decimal(str(float(value))) == Decimal(value)`.
  This checks shortest-decimal display compatibility. For example, `0.1` passes
  but has an approximate binary representation. If the input is mathematically
  integral, the float must also store that integer exactly, even for decimal
  or scientific spellings such as `1000000000000000100.0` or `1.0000000000000001e18`.
  Both examples would change by 28 in binary64. Verified summaries disclose
  floating input and use 17 significant digits, including integer-only subgroups.
* One incompatible field keeps the entire column's nonmissing strings intact.
  For plausible numeric input, including precision loss, overflow and underflow,
  discovery records a `numeric_limitations` entry on the sheet. The single-sheet
  profile carries it into evidence, Critic review and the published limitations.
  Exact integers outside native storage can still be measured despite profiling
  limitations. Whole-column validation takes additional time and memory.

#### Explicit CSV policies

Use keyword arguments on `run_analysis_pipeline`, `execute_analysis_mission`,
`load_file_discovery` or `run_dataset_discovery`. For example, to inspect the
actual values locally before running analysis, use the discovery API.

```python
from lib.data_discovery_lib import load_file_discovery
from service_layer import run_analysis_pipeline

options = {
    "csv_schema": {"version": "text", "price": "decimal", "quantity": "integer", "rate": "float"},
    "csv_missing_values": {"price": ["", "N/A"], "version": []},
}
discovery, frames = load_file_discovery("Sales.csv", **options)
# In an async application, use the same options for the analysis.
# result = await run_analysis_pipeline("Sales.csv", **options)
```

Keys must match actual headers. Each missing-token list **replaces** the default
`[""]` for that column before typing. Matching is exact and case-sensitive.
An empty list retains empty strings. Unspecified columns keep automatic inference.

* `text` preserves each nonmissing token. Use it for numeric-looking identifiers,
  version strings, or any significant formatting such as trailing zeros.
* `integer` requires signed or unsigned ASCII integer syntax. Explicit numeric
  declarations allow a leading plus and zero padding. They discard that formatting.
* `float` accepts integer, decimal and scientific forms, including bare exponents.
  It enforces the same finite display and exact integer checks as automatic
  float conversion. An unsafe value stops loading instead of falling back to text.
* `decimal` accepts the same forms and stores homogeneous exact `Decimal` values.
  Choose it for money or high-precision fractional input. Decimal bounds allow
  up to 512 coefficient digits, an absolute stored exponent up to 512 and an
  adjusted exponent below 512. Numeric literals are limited to 1,024 characters.

Explicit conversion errors stop loading. Unknown columns, invalid policies and
CSV options on Excel or SQL sources also fail. Errors omit field contents.

### Analytical row populations

For Excel, the service routes a workbook with multiple worksheets to multi-sheet
analysis unless you supply `target_sheet`. Direct single-sheet calls such as
`execute_analysis_mission(path)` may omit the name only when there is one worksheet.
An unavailable or ambiguous selection stops preflight.

Discovery resolves worksheet membership before strategy, profiling, joins or measurements. A flat
worksheet normally supplies headers in row 1. For a lower header, automatic resolution requires
one agreed, full-width Excel table or AutoFilter starting in column A. Each preceding row must
be blank or contain a single full-width merged text title. A header must be complete, unmerged
and uniquely labelled. Excel header values use the same string names in the frame, metadata,
joins and measurements. Text keeps its spelling. Numbers and dates use the string form of
the value read by openpyxl, independent of Excel display formatting. Labels must be nonblank
and unique both as source values and after conversion to text and trimming surrounding
whitespace. Trimming is for validation only. Formula and error headers are unsupported.
Multiple declared tables and conflicting header positions stop analysis.
Conflicting end rows with an ordinary first-row header retain the rows and disclose uncertainty.

The manifest records the physical header row, selection method and preamble range. Loaded rows
are counted from immediately below the header through the last physically populated row, including
internal blanks and formula cells, even if a result is unavailable. Explicitly stored empty
text counts as a value (`""`), even when it is the only value in the last row. Formatting
alone does not extend the population. CSV counts logical data records. SQL uses all rows in the loaded
result. Their one-based ordinals are local to that load, not persistent entity identifiers.

Excel values come from the saved workbook at independently checked row positions. The loader
does not execute formulas. A selected error cell, formula error or missing formula result
stops preflight with a cell address. Recalculate and save the workbook in a spreadsheet
application, correct errors or explicitly select the intended rows. Excluded rows and
unselected sheets do not contribute observations. Cached zero, false and text results retain
their types. For a formula with a string cache (`t="str"`), an explicit empty `<v/>` stores
the empty string. An absent value element or an empty numeric cache is an unknown result.
Literal text such as `#N/A` remains text. Reports disclose use of saved formula results
because their freshness cannot be verified.

A table with one declared totals row (`totalsRowCount=1`) may have a matching AutoFilter
ending one row earlier. The header and columns must coincide. Automatic selection excludes
the total only when the full table boundary reconciles with the loaded rows or a separately
identified footer. A contradictory visibility flag or a merge crossing the boundary prevents
this deduction. The manifest counts the total as loaded and records its excluded physical
row and reason. A visibility flag, label, formula or shortened filter alone cannot establish
a total. Unresolved declarations keep the ordinary ambiguity rules. Explicit row selections
take precedence, including when they retain a possible total. Review retained totals before
aggregating to avoid double counting.

An automatic footer exclusion requires a full-width, header-aligned table or AutoFilter range,
agreement among declarations, a fully blank separator immediately after the range, and a distinct
footer layout. Each occupied suffix row must contain text in a full-width horizontal merge, or
use the same explicit footer-only style as a merged anchor in the same column. Any ordinary
continuation preserves the entire suffix. Missing identifiers, sparse records and duplicates are
retained. A repeated header or possible totals row is not removed by its content alone. Every
automatic footer exclusion remains uncertain: a merged text row could describe a real record.
The reviewed limitations include the included, excluded and originally loaded counts and the
number excluded for each structural reason.

For an explicit selection use the service API, for example
`await run_analysis_pipeline(path, population_overrides={"Sales": [(2, 46), (50, 51)]})`.
Ranges are inclusive physical Excel row numbers. An empty list selects zero rows for that sheet.
For an ambiguous preamble, supply `header_overrides={"Sales": 3}` to the same API. A user-selected
header must be a supported header and agree with declared header positions. Selected data ranges
must lie strictly below it. Overlapping, out-of-bounds and unknown-sheet selections fail. Other
sheets use automatic resolution.

The mission result's `populations` maps each source to its loaded, included and excluded counts,
included ranges, exclusions with reasons, resolution method and boundary uncertainty. A separate
check reads physical row positions back with the imported values. Backend preflight checks ordered
frame fingerprints as well as counts. Discovery, local backend preflight and deterministic
validation use one runtime digest over frame shape, typed ordered axes, column dtypes and values.
It uses length-prefixed encoding and SHA-256. Fingerprints stay local and contribute
to the default snapshot key. The reviewed report and presentation carry application-owned
population caveats. Physical membership alone establishes neither business meaning nor uniqueness.
Excel memory keys include the versioned population policy and manifest, isolating earlier
schema-only history and different row selections.

### Semantic column discovery

Planning metadata keeps four questions separate.

* `value_family` describes nonmissing observations. Numeric, Boolean, temporal, text, mixed,
  other and empty are separate families. Storage dtype remains available. Nullable Boolean
  columns from Excel and SQL retain pandas nullable `boolean` storage rather than falling back
  to `object`.
* `profile` describes exploratory numeric profiling support (`numeric` or `none`). Numeric
  eligibility aligns with verified numeric rules: finite real numbers only, with Boolean,
  temporal, complex, empty and non-finite columns excluded (`none`). Quiet `Decimal("NaN")` is
  treated as missing consistently across discovery, profiling and measurements.
  `outlier_eligible` requires mathematically non-trivial Tukey 1.5×IQR support (at least 4
  valid observations and 2 distinct values, i.e., non-constant) rather than an arbitrary
  cardinality cutoff.
  Eligibility cannot guarantee a meaningful business statistic.
  `numeric_measurement` requires an observed value and full input validation by the verified
  numeric engine. For example, a precise Decimal or a Python integer outside native storage
  can support verified arithmetic even when numerical profiling is unavailable.
* `inferred_role` suggests a possible identifier, code or measure, or leaves the role
  undetermined. `name_hint` uses case-insensitive final tokens separated by punctuation,
  whitespace or camel case. ID and key hints include PK, FK, UUID and GUID. Code is a
  separate hint. Num, no and number are ambiguous. Original labels are preserved.
* `nonmissing_count` and `distinct_count` describe the inspected rows. For supported numeric
  inputs, `unit_step` records +1 or −1 for at least three consecutive whole values in
  nonmissing observation order. Distinctness and order never establish an identifier.

Both strategy routes receive these signals without sample rows or values. Lean mode uses
compact JSON. The standalone SQL preview inspects up to 500 rows per table. SQL missions
derive metadata and candidates anew from the full loaded tables. Strategy exclusions apply to numerical
profiles only. Missingness and its evidence cover every column of each profiled table.
Established identifiers and nominal codes require appropriate key, grouping or coverage
analysis. Arithmetic needs independent justification from units, grain and meaning.

### Relational joins and measurement grain

Each Excel or SQL join requires ordered key columns, direction, join type, expected cardinality,
analytical purpose, output grain and preservation requirement. Discovery overlap and historical
configurations are suggestions. Before merging, the application counts non-null keys in both
complete analytical inputs and requires an exact match to the declared directional cardinality.
Uniqueness is an observation about this snapshot, including when an input is empty. It does
not establish a database constraint or a business relationship.

Use `"on_column": "id"` for a single shared name. Alternatively, supply one or more ordered
pairs, for example `"key_pairs": [{"left":"term","right":"period"},{"left":"slot","right":"hour"}]`.
Each column may appear once on its own side. Components are compared in order, in their
native type families. Uniqueness, matches and predicted multiplicity refer to complete tuples.
A missing component makes the whole key unmatched. Empty strings, zero and leading zeros keep their source meaning.
Differently named keys are retained on both sides. A same-name paired key shares one output
column, including on right-only rows. Other overlapping labels receive the existing `_x` and
`_y` suffixes. A suffix collision rejects the plan. Every retained label has a source-role mapping.
For each common key the expected number of pairs is the product of the two key frequencies.
An inner join emits these pairs. A left join also emits one row per unmatched left row, including
nulls. An outer join additionally emits one row per unmatched right row. No records are
deduplicated. Input order and identifiers are retained within each source, with right-only rows
last. Incompatible and mixed key types are rejected. A profiling copy can treat mixed native
integers and floats as numeric measures when the integers are exactly representable. The join
continues to use the original typed values.

A left-row or right-row grain requires that no row on that side repeats and every output row
has a member on that side. Select all-left, all-right or both to require complete preservation.
A row-pair grain permits expansion. Many-to-many additionally requires an explicit rationale
and plan-specific output ceiling, and the Critic reviews that rationale. Application ceilings
are 2,000,000 combined input rows per step, 1,000,000 output rows per step, 64 original source
roles per step and 10,000,000 estimated cells across the plan, including provenance columns.
The input row count times the number of key components is also capped at 10,000,000 per step.
These are allocation guards, not byte-level memory guarantees.

Source-position pairs, their uniqueness and per-input multiplicities are reconciled against
the prediction. The resulting columns are checked against their original values. Chained joins
carry the original row positions and column origins forward under directional roles. Only
aggregate provenance and schema labels leave the application. An unsuccessful step discards
the entire plan's pending output. The result exposes completed audits in `join_audits` or the
rejected proposal in `join_failure`, with a prediction when available, audits for discarded earlier
steps and the names of later steps that were never executed.

Derived tables have their own integrity fingerprints. A checked aggregate on a derived table
must explicitly use `population="joined_rows"`. Source counts and source-level measures belong
on the source table. No source sums, distinct-entity claims or semantic interpretations become
verified through a merge. The report and presentation disclose joined grain, unmatched inputs
and potential repetition of source measures. Only reconciled joins with at least one match and
an eligible, Critic-approved report can be written to memory. The join record format is unchanged;
every stored configuration, including legacy records, needs a new contract and audit on reuse.
Legacy single-name memory keys remain SQLite TEXT. Other ordered pairs use JSON encoded as a
SQLite BLOB. This keeps even a literal column named like the serialized JSON distinct.

#### Relationship discovery

Shared names qualify through naming or low-distinctness hints from either side. Discovery
also considers related names such as `Depots.id` and `Loads.depot_code`. Matching ignores
case unless labels collide within a table, in which case shared names must match exactly.
The application retains the original labels. Identifier hints receive priority. A shared
name or even full overlap cannot establish business meaning. Strategy can still specify
composite keys. Discovery examines single keys only.

For compatible key types, discovery counts each non-null key on both sides and reports
positive overlap. `shared_keys` counts distinct matched keys. `matched_pairs` sums the products
of the two key frequencies. Per-side counts report inspected rows, nulls, distinct keys,
duplicated keys, matched rows, unmatched rows including nulls, and source rows repeated by
multiple matches. No key values are sent to the planner. Partial SQL previews report
`sampled` evidence and leave cardinality and join type unknown. Complete observations use
all non-null keys for cardinality, even those outside the overlap.

An inner hint requires complete one-to-one coverage in both directions. A conditional left
hint places the repeating side on the left to preserve that population. The other side may
lose rows or repeat measures. Partial one-to-one coverage and many-to-many matches require
an independent decision. Execution checks the contract and resource limits again.

Per discovery call, two name indexes each allow 10,000 pair comparisons. The shortlist
allows 256 shared-name candidates and 64 cross-name candidates, using up to eight sorted
identifier stems per table for cross-name matching. Each pair and the summary cache are
bounded at two million input rows. The cumulative comparison budget is ten million input
key observations, counting both sides again on reuse. Discovery reports truncation through
`relationship_limitations`. Missing suggestions cannot establish absence of a relationship.

### Exploratory profiling and precision

SQL driver Decimal values and native 64-bit integers remain intact in source frames, join keys,
fingerprints and evidence. The profiler reuses the verified Tukey quartile/fence primitives
(`lib/descriptive_statistics.py`) over valid non-missing observations:

* **Outliers:** Quartiles, strict 1.5×IQR fences (`v < Q1 − 1.5 IQR` or `v > Q3 + 1.5 IQR`),
  outlier counts and denominators (`outlier_count / valid_count`) match `measure_table`
  exactly across integers (including values beyond ±2^53), finite floats, mixed integer/float
  columns and supported Decimals. Quartiles preserve their native scale without fixed
  two-decimal truncation, and `OutlierReport` rejects `NaN`/`Inf`. Explicit
  `outlier_columns` / `target_columns_for_outliers` requests are respected directly, while
  default profiling skips columns where Tukey 1.5×IQR cannot flag outliers (`< 4` valid values
  or constant).
* **Pearson correlations:** Boolean, temporal, complex, empty and non-finite columns are
  excluded. Well-conditioned complete native float/safe-integer pairs use fast vectorized
  computation; Decimal, large-integer (`|x| > 2^53`), near-constant integer or float,
  missing-value and extreme-magnitude (`1e160`, `1e-165`) pairs subtract the paired minimum in
  exact precision before scaling into `[0, 1]` and evaluating `statistics.correlation`. Tiny
  ULP rounding overshoot (`<= 16 * float_info.epsilon` past `±1`) falls back to the verified
  exact rational `signed_squared_pearson` + `square_root` engine rather than blindly clamping,
  while larger out-of-bounds or non-finite results are omitted with explicit reasons. `SheetAnalysisPlan.run_correlation_matrix=False`
  opts a sheet out of correlations while preserving missingness and outlier profiling.
* **Explicit omissions and join lineage:** Non-finite columns, out-of-range or non-round-tripping
  Decimals, mixed Decimals, integers exceeding native 64-bit storage and incompatible requested
  columns produce explicit `numeric_limitations` entries instead of silent coercion or misleading
  values. Quiet `Decimal("NaN")` is treated as missing; signaling `Decimal("sNaN")` stops import.
  When profiling a joined table, source columns whose `JoinAudit` lineage has repeated rows
  (`repeated_rows > 0`) are automatically omitted from numerical profiling with an explicit
  fan-out limitation, while missingness continues to cover every column of the table.

### Validation and publication

Each synthesis attempt starts with an isolated copy of the loaded tables. An application-generated
attempt ID scopes evidence. The application compiles the Analyst draft and independently
checks required measurements, citations, source integrity, charts and profile availability.
A clean draft goes directly to the Critic. Structural failures leave the Critic decision
unavailable and block publication. The isolated retry path carries forward mandatory
measurement contracts and invalid requests even when the associated finding disappears.

Before a retry invokes the Analyst, the application deterministically replays required
measurement contracts from prior attempts against the current attempt's verified frames.
Each replayed measurement receives a fresh attempt-scoped evidence record, and the mission
result records replay outcomes in `measurement_replay`. Historical evidence IDs and references
are never carried over as valid citations; a retry must cite current attempt references.

Before compilation, deterministic selection reconciliation repairs bookkeeping between
`selected_evidence` and cited references: it adds exact, current, eligible references already
cited in the draft and prunes unreferenced profiler selections whose values independently
recompute from the trusted frames. Reconciliation never edits text, never removes measurement
evidence, and abstains completely—leaving the draft unchanged for validation—if any reference
is malformed, ambiguous, historical or ineligible.

When a compiled candidate fails only narrative coverage and every omitted claim is already
bound to an answered analytical obligation, the application deterministically appends a
`Supplementary evidence` list citing those claims and re-validates the complete report.
Only remaining literal digits in report text and missing narrative coverage of already selected
evidence qualify for targeted correction. Every issue must qualify. The correction agent gets
just the affected lines, relevant measurements, required citations and a draft digest. It can
replace only those lines and append a finding for each omitted citation. The application
preserves existing citation order, all selections, charts, unsupported items and mandatory
limitations. The agent has no analytical tools. The SDK allows one request per synthesis
attempt with output and HTTP retries disabled. Every corrected candidate is compiled and
checked again. A failed correction cannot trigger a second correction in the same attempt.

The mission result exposes `revision_history`. It records correction outcomes and compares
successive drafts, including fresh attempts. Findings are nonempty narrative lines. Exact
moves are ignored, repeated lines are counted, and a rewrite appears as a removal and an
addition. For comparisons across attempts, equivalent evidence is matched by specification,
source fingerprint and display unit. Historical IDs never authorize citations. These changes
describe text and evidence, without certifying semantic equivalence.

The Critic receives the eligible report, aggregate evidence, profile context and revision
history. The application binds its decision to a digest of the exact report, attempt,
revision history, evidence and checks. Later drafts require a fresh review. Every structured
`severity="block"` finding from a valid paired Critic decision is tracked across recovery
attempts with stable application-owned finding IDs—whether recovery takes a single-use localized
post-Critic revision or full Analyst recovery (including analytical, mixed, or non-localizable
findings). Deduplication uses conservative lossless identity (preserving case, whitespace,
Unicode and business literals) consistently across targeted and full recovery. Every subsequent
eligible Critic review receives all outstanding blockers bound to the current validated report
and evidence, and publication fails closed unless every active blocker receives a valid,
complete, non-stale explicit `BlockingFindingResolution` with applicable evidence checks
satisfied. Active blockers and shared requirements are also bound by deterministic provenance
digests onto each attempt so an omitted, incomplete, or substituted resolution request cannot
clear blockers or bypass publication gating. Resolution accounting enforces
structural completeness and current-review binding, while semantic validity of a correction or
reasoned reassessment of a prior finding remains an audited Critic judgment. Critic scores
must be finite numbers in [0, 1]. A block finding or structural failure forces rejection.
The analytical score is capped at 0.30 for a block finding, 0.50 for other rejections
and 0.85 for approval with warnings. Lower scores are preserved. There is no minimum
score for approval.

The Critic can separately rate up to ten insights with distinct, nonblank IDs.
The application weights statistical strength at 40%, novelty at 30% and decision
leverage at 30%. Scores below 0.30 are low, scores above 0.60 are high and both
boundaries are moderate. Tiers and the mean use exact weighted values computed
from the decimal representations of the validated components. JSON scores are
floats and can round to a boundary. Use `value_tier` for classification.
Low-value IDs follow report order. An empty list has no mean (`null`, displayed
as `N/A`). Business value does not determine approval, publication or join history.

The measurement tool measures the reconciled source frame or an audited joined-row frame. With
`measure_table(table, measurement=...)`, inspect the specification and result in the returned
`claim`. Select the issued `report_refs` string for the finding. The application builds the
claim directly from the current ledger during compilation.
Failed, invalid and undefined responses return `spec`, `result` and `allowed_corrections` at the top level and a null `claim`.
The local profiler issues separate typed records for each table `row_count`, each eligible
column `missing_count` and—when the eligible population is nonempty—each column
`missing_percent`. Each typed profiler or measurement record has one current `report_ref`
with its own unit and scale (suffixed `:count` or `:percent` citations are rejected on typed
records); zero eligible rows omit `missing_percent`. Existing calls with just a table or
missing column retain the legacy count/percentage contract and two-decimal percentage display,
issuing separate `:count` and `:percent` references for the same record (with only `:count`
when eligible rows are zero). Each typed record carries a validated specification and result,
preserving stored precision through JSON, review and publication while distinguishing
display-rounded percentage text from stored precision. Analyst prompts receive a compact
`Current evidence:` projection grouping profiler records by table and column; canonical audit
records and Critic review payloads retain full evidence metadata.

* Basic methods are row_count, filtered_count, missing_count, nonmissing_count, missing_percent,
  event_count, event_rate, sum, mean, median, min and max. Filters are an AND of up to eight
  predicates. Comparisons use typed text, boolean, integer, decimal, float, date or datetime operands.
  Integer and float operands work on integer, float and mixed integer/float columns.
  Comparisons use the stored binary value of a float and preserve every integer digit,
  even beyond ±2^53. Other types require a matching operand type. Membership accepts
  up to sixteen literals of a single type.
  Ordered comparisons accept numbers, dates and datetimes. Only explicit missingness predicates match missing
  values. An unknown conjunction excludes the row and is counted separately; false dominates unknown.
* Use `date` for calendar dates such as `2026-12-22` and `datetime` for timestamps such as
  `2026-12-22T09:30:00` or `2026-12-22T09:30:00+02:00`. The source and operands must
  match in type and timezone awareness. Aware timestamps compare by UTC instant.
  Date-like text stays text. A date does not match a timestamp at midnight.
* The result records source and eligible rows, valid and missing/unknown observations, and
  a numerator and denominator when relevant. Missing percent uses all eligible rows. Event
  counts count observed positives. Known-outcome rates divide positives by known outcomes;
  all-eligible rates require every eligible outcome to be known. Rates are percentages.
  Empty counts are zero. Zero denominators and numeric summaries without valid values are undefined.
* Each numeric input column supports integers, floats, a mixture of the two, or Decimal
  values alone. Booleans and text are never numeric observations. Validation covers the
  full source column before filtering, grouping or dropping incomplete pairs. A mixed
  column with an integer magnitude above 2^53 is rejected for summaries, even if that
  integer happens to fit binary64. Pure integer columns retain their full precision.
  These rules leave source values, typed group keys and strict join keys unchanged.
* Arithmetic uses exact fractions of the stored integers, Decimals and binary floats.
  Even medians average the middle two. For integer and Decimal input, terminating results
  retain all digits and nonterminating results use 34 significant decimal digits, half-even.
  A nonmissing float anywhere in a numeric input column marks the result as floating
  input, even for an integer-only subgroup. These results use 17 significant decimal
  digits, half-even. Counts and rates based on counts retain their own precision rules.
  NaN is missing. Numeric summaries and typed comparisons reject infinite inputs.
  Signaling Decimal NaNs are unsupported.
  Integer/Decimal inputs support up to 512 digits with bounded decimal exponents; result
  strings have at most 1,100 characters. Unit labels distinguish rows, percent and unspecified
  source-column units. Source-level sums, means and medians on fanned-out columns must use
  the original source. No entity deduplication is inferred.
  These guarantees apply to the values supplied by the reader or database driver. A float
  column cannot recover original decimal digits or lexical identifiers already lost during import.
* The application binds the canonical method, filters, event predicate and denominator to the
  attempt and frame fingerprint, and independently recomputes the entire result for review.
  When an otherwise valid request lacks an event denominator, ratio missing-data or group missing-key policy, the
  tool returns the explicit allowed completions. It also recognizes a single group column,
  a single filter supplied without its list wrapper, and exact comparison-operator aliases
  (`equals`, `==`, `=`, `!=`, `<>`, `<`, `<=`, `>`, `>=`) in filters and events. A matching subsequent call binds
  the original request ID to the chosen contract, including across retries. A mandatory
  call requires a mandatory correction. Every established mandatory contract must be repeated
  and independently verified in the publishing attempt. Failed mandatory requests referencing
  absent or ambiguous columns on an intact reconciled frame terminate without futile retries.
  Guessed methods, operands or renamed columns
  cannot discharge unresolved obligations. Mark optional exploration before the request.

#### Verified ratios of sums

Use `ratio_of_sums` for two distinct additive columns on the same population. For example,
the following request compares the fraction of capacity used by two teams, expressed as a
percentage. Supply the table separately to `measure_table`.

```json
{
  "method": "ratio_of_sums",
  "numerator_column": "used_hours",
  "denominator_column": "available_hours",
  "missing_policy": "complete_pairs",
  "ratio_scale": "percent",
  "grouping": {
    "columns": ["team"],
    "missing": "exclude",
    "comparison": {
      "operation": "percentage_points",
      "baseline": [{"kind": "text", "value": "A"}],
      "target": [{"kind": "text", "value": "B"}]
    }
  }
}
```

Omit `grouping` for one population. After filtering and applying the group-key policy, each
group uses the **same rows for both sums**. Choose both policies explicitly.

* `missing_policy="complete_pairs"` drops a row from both sums if either operand is missing.
  `all_eligible` requires complete data throughout the eligible group. The result counts
  complete and incomplete pairs. Its `ratio` field records the two paired sums with precision,
  counts missing on either side (each includes rows missing both), their overlap and counts
  of zero and negative denominator observations among complete pairs. The legacy row-count
  numerator and denominator stay null.
* `ratio_scale="ratio"` divides the numerator sum by the denominator sum. `percent` multiplies
  that quotient by 100. For pairs (1, 2) and (4, 18) the result is 5/20 or 25%.
  Each paired sum carries its own column's precision. Either column can give the ratio
  floating-input precision. Both sums, ranks and comparisons use unrounded rational values.
* At least one complete pair and a strictly positive denominator sum are required in
  **every** group, including omitted ranks. A negative paired denominator makes the result
  undefined even if the total is positive. Zero denominator rows retain their numerators.
  Numerators may be signed and percentages are unbounded. Verify units, additive meaning,
  the relevance of zero amounts and missing-data bias before interpreting a ratio.
* Joined measurements require a reconciled join and one unambiguous, unrepeated source
  for each operand across the entire audited output, before filtering. Use the original
  source when either operand has been replicated. A valid join cannot establish business meaning.
* Use the rank view and chart series `measure`. Ratios cannot supply contributions, Pareto
  shares or pie slices. Differences on the percent scale use percentage points. Relative
  change requires a positive baseline on either scale. Recompute a pooled ratio over the
  combined rows instead of averaging group ratios.

#### Group measurements and comparisons

For a frequency distribution, measure `row_count` with a grouping. For example, use
`{"method":"row_count","grouping":{"columns":["route"],"missing":"include","limit":5}}`.
The same grouping supports counts, event rates, ratios of sums, basic numeric summaries
and Pearson rankings. Specify one to three ordered grouping columns. Keys preserve type
and missingness. Calendar dates and
timestamps retain their grain; aware timestamps normalize to UTC. Null group keys form
observed groups under `include`. Under `exclude`, any missing component excludes that row
from every group and the share denominator. The report counts affected rows under both policies.
Eligibility filters apply before partitioning. Group valid and unknown counts, event numerators
and denominators refer to that group; aggregate counts cover all included groups.

The default `view="rank"` orders all observed groups by unrounded measure descending.
Competition ranks skip positions after exact ties. Canonical typed keys deterministically
break display ties. `limit` selects 1–20 rows (default 7) and the result counts omitted groups.
An absent population or an undefined group prevents a verified ranking. Distinct business
entities are never inferred. Use original tables for fan-out-sensitive source measures.

Grouped Pearson supports ranking only. The exact signed square `r * abs(r)` preserves
coefficient order and ties before square-root rounding. Each group needs at least two
complete pairs and variation in both columns. Differences and relative changes between
correlations are outside the rational group comparison contract.

One undefined result can satisfy a mandatory measurement as a limitation. An unfiltered
`ratio_of_sums` ranking with `complete_pairs` must have no explicit comparison, missing
keys or omitted groups. At least one group must be defined. Each undefined group must have
complete pairs with every paired denominator equal to zero. The application independently
recomputes the full result and includes the affected keys and reason in the reviewed limitations.
The result remains unavailable for claims, charts and partial rankings. Other undefined
mandatory results block publication. The Critic reviews the original CDO questions and
hypotheses alongside the report and must reject unresolved material questions.

For `contribution` and `pareto`, shares divide each group by the sum across **all included
groups**, including omitted ranks. These views accept additive counts or sums of nonnegative
observations, with a strictly positive total. Pareto additionally reports the running share
in rank order. Means, medians and rates have no additive shares. Missing amounts contribute
no observed value; a group without valid amounts has an undefined sum.

A `grouping.comparison` names a baseline and target as arrays of typed keys, plus one
operation. Both operands are reproduced with the same frame, grain, target, method, event
definition, filters and denominator policy. Both group results are returned, even outside
the display limit. `difference` is target minus baseline, `absolute_difference` its magnitude,
`relative_change` is 100 times the signed difference divided by a strictly positive baseline.
Differences on the percent scale use percentage points. `percentage_points` requires that scale.
Absent groups and undefined comparisons block mandatory checks. Cross-table comparisons of
arbitrary statistics and currency conversions require independent semantic justification and
are outside the verified comparison contract.

#### Descriptive statistics

| Method | Definition and scope |
| --- | --- |
| `variance_population`, `variance_sample` | Sum of squared deviations from the exact mean divided by n or n−1. Units are squared source units. Sample statistics need at least two valid observations. |
| `std_population`, `std_sample` | Positive square root of the corresponding variance in the original units. A constant supported population has zero dispersion. |
| `q1`, `median`, `q3`, `iqr` | Inclusive linear interpolation at zero-based position (n−1)p for p = 0.25, 0.5 or 0.75. IQR is Q3−Q1. A singleton has equal quartiles. |
| `outlier_count`, `outlier_rate` | Count observations strictly below Q1−1.5 IQR or above Q3+1.5 IQR. The rate is a percentage of valid observations. Equality with a fence is in range. Empty input has no fences. |
| `pearson` | Supply `column` and `second_column`. Use paired complete observations, exact centered cross products and the square root of the product of centered sums of squares. Constant columns and fewer than two pairs are undefined. The result includes paired n. |

These methods describe the selected observations. Sampling representativeness, statistical
significance and causation require additional evidence. The verified methods do not estimate
p-values. Raw units and their business meaning require source context. Missing observations
are counted, and the same full-column numeric compatibility and precision rules apply.
All centering, interpolation, fence comparisons and group ordering use rational arithmetic.
Rational square roots use integer square tests. Irrational roots are rounded by comparing
squared candidate midpoints with the exact rational, once, half-even at 34 significant digits
(17 for binary floating inputs). This bounds the error by half a unit in the last reported
place. Stored results and recomputed results must match exactly, including counts and precision.
The exploratory profiler retains its separate projection and limitation policy.

#### Structured exploration and charts

Use `execute_python_analysis(code, structured=true)` in the local mission backend. End with
the expression to inspect. Return an aggregated DataFrame, dictionary, list, numeric scalar
or short summary. A DataFrame includes its shape, up to 8 rows and 6 columns in positional
order. Use `reset_index()` when the index carries category labels. Lists and dictionaries
show up to 12 entries; traversal stops past depth 4 or after visiting 96 nodes. Strings
are limited to 160 characters. Integer and finite Decimal values use tagged strings to
preserve precision. Unsupported objects and nonfinite values are marked. The serialized
summary has a 7,168-byte ceiling; oversize output requests a narrower summary. Truncation
is explicit. The evidence catalog stores status, without copying structured payloads.
The model provider can receive the bounded result, including raw cell values if the
expression returns source rows. Size limits do not anonymize or aggregate the data.
Local Python runs with the host process permissions and is suitable for trusted code.
Use synthetic or authorized data and return only the aggregate needed for the question.
Exploration can investigate methods beyond the deterministic catalog. Publication requires
a supported claim from the trusted, independently recomputed measurement path.

For a chart supply `chart_type` and one to seven distinct selected `evidence_refs`. For one grouped claim
choose `group_series` of `measure`, `share` or `cumulative`. The application builds all
points from the reviewed evidence. To chart top-N, set the measurement limit to at most
seven. The renderer checks both the native cache and the editable workbook. Bars support
rankings, pies require every part of a verified nonnegative additive whole, and cumulative
Pareto lines retain the full denominator. Category lines require complete, regularly spaced
numeric or calendar categories; cumulative lines use rank order. A lone scalar uses a bar.
Legacy proposals with explicit points retain their exact evidence-matching checks.

Graphical values use the spreadsheet's 15 significant decimal digits, rounded half-even,
then finite normal binary64 (or zero). Integer values must survive exactly. The relative
conversion error cap of 5.1×10⁻¹⁵ accounts for decimal rounding and binary representation.
Every pairwise gap must also survive within one thousandth of its verified size, below
one pixel over a thousand-pixel span. This rejects collapsed categories and distorted
contrasts even when each individual value is close. Full verified text keeps its canonical
precision, and chart slides disclose the graphical precision. Unrepresentable values
remain suitable for text. Pie and line proposals with incompatible semantics fail validation.

The Analyst returns an `AnalystDraft`. List each chosen reference
once in `selected_evidence` and cite it in the narrative, for example `[[ev:7KM4T3NW2H6QX5RP]]`.
The hypothesis and material limitations can cite the same selections. References derive from
the complete issued evidence ID and remain stable across edits within that attempt. A retry
requires fresh references. Ambiguous, unavailable, historical or positional citations block publication.

The compiler converts each candidate once into the existing `AnalystOutput` contract.
Only this internal report uses numbered markers and chart positions. The Critic decision binds
the selection order, full evidence IDs, compiled report and independent checks. The application
expands each marker into the measured population, value and supporting counts. Unresolved material claims,
unavailable required profiles, unreferenced numeric literals in report text, and mismatched chart points
block publication. Each chart point must match a claim's canonical label and value. The Critic sees
both the proposed chart and its publication version with an application-generated caption.
Presentation order is deterministic and application-owned (no model call): title, hypothesis, report,
aggregates, charts in original order, limitations. The application inserts the reviewed narrative,
hypothesis, caveats and Critic warnings, with a separate section for recomputed aggregates. It reopens
the staged presentation and compares slide text, notes and native charts before atomic publication.
Only an eligible attempt can contribute a successful join to memory. Paired quality warnings from
an ineligible draft retain a warning designation.

`scoped_checks_passed` describes these aggregate checks only. Qualitative meaning, claim completeness,
population selection, causal inference and the rest of the prose depend on source semantics and
review. Quantities written in words are free text. Critic approval does not independently verify
these statements or certify join quality. Unresolved material claims belong in `unsupported_claims`
and prevent publication.
