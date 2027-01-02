# Configuration and Operations

This reference covers environment configuration, model and token controls, optional telemetry, source path resolution, and scoped SQLite planning memory.

## Environment Configuration

Copy `.env.example` to `.env` in the project root. Process environment variables take precedence over `.env`. Restart the Gradio GUI (`gui.py`) after changing settings.

### Required for Live Analysis

```env
OPENROUTER_API_KEY=your_key_here
EXECUTION_BACKEND=local
```

- `EXECUTION_BACKEND=local` runs model-generated Python with the permissions of the host process. It is **not** a security sandbox; use it only for trusted local development.
- Missing or invalid backend selection stops the mission.
- The experimental `e2b` backend is unavailable pending data-transfer, output, and session fixes. Existing `E2B_API_KEY` credentials may remain configured, but a key never enables cloud execution and a failed selection never falls back to local execution.
- Before calling the planner, each route verifies table availability, row counts, ordered frame fingerprints, and a known calculation through the execution backend.

### Role Models and Reasoning Effort

The relational CDO (multi-sheet and SQL only), Analyst, and Critic default to `openrouter/auto`. Leave the role overrides unset to keep that default. Single-table CSV and Excel analyses default to autonomous Analyst planning without a CDO call. The application sets output token limits by role and leaves sampling parameters such as temperature to the provider.

To opt in to role-level reasoning effort, set the corresponding role model (to an explicit `provider/model` ID, not `openrouter/auto`) and effort variables independently. Analyst, Critic, and relational CDO can use different models and effort levels independently; Correction uses `OPENROUTER_ANALYST_MODEL` while keeping its own effort setting and fixed 2,000-token single-request cap:

```env
OPENROUTER_CDO_MODEL=openai/gpt-5.4-mini
OPENROUTER_CDO_REASONING_EFFORT=medium
OPENROUTER_ANALYST_MODEL=openai/gpt-5.4
OPENROUTER_ANALYST_REASONING_EFFORT=medium
OPENROUTER_CRITIC_MODEL=openai/gpt-5.4-mini
OPENROUTER_CRITIC_REASONING_EFFORT=high
# Leave OPENROUTER_CORRECTION_REASONING_EFFORT unset for provider default, or set none/low.
```

- Leave any effort variable unset to keep the provider default (distinct from explicit `none`, which sends `{"reasoning": {"effort": "none"}}`).
- Supported explicit values:
  - Relational CDO, Analyst, and Critic: `none`, `low`, `medium`, `high`
  - Correction: `none`, `low`
- Empty, malformed, or unsupported values—or enabling reasoning effort without an explicit `provider/model` ID (such as `openrouter/auto`)—raise a configuration error.

### Per-Request Maximum Output Tokens

To opt in to custom per-request maximum output tokens for the Analyst or Critic, set either or both variables to an integer between `1000` and `16000`:

```env
OPENROUTER_ANALYST_MAX_TOKENS=16000
OPENROUTER_CRITIC_MAX_TOKENS=16000
```

- Leave them unset to preserve the defaults (`8000` for Analyst and `5000` for Critic).
- Empty, malformed, signed, whitespace-padded, or out-of-range values raise a configuration error.
- CDO (`8000`) and Correction (`2000`) keep their fixed caps.

### Optional Telemetry

CLI and GUI Logfire export is **off by default**, even when a token or saved credentials are present:

- Set `LOGFIRE_SEND_TO_LOGFIRE=true` and provide `LOGFIRE_TOKEN` or configured SDK credentials to enable export.
- Set `LOGFIRE_SEND_TO_LOGFIRE=if-token-present` to opt in when credentials are available.
- Set `LOGFIRE_SEND_TO_LOGFIRE=false` to keep export disabled.
- SDK configuration errors propagate. Process settings take precedence over `.env`.
- Gradio usage analytics are disabled unless `GRADIO_ANALYTICS_ENABLED=True` is set.
- Separately configured OpenTelemetry exporter endpoints can also receive telemetry; leave them unset for local-only logging. Model requests are independent of telemetry.

### CLI Exit Codes

`main.py` distinguishes execution, Critic decision and score, and presentation creation:

| Exit Code | Meaning |
| --- | --- |
| `0` | Analysis completed and new presentation generated |
| `1` | Incomplete execution (preflight, configuration, or runtime failure) |
| `2` | Critic rejection |
| `3` | Presentation rendering or read-back validation failure |

## Source Path Resolution

`lib/path_utils.py` resolves file and SQL sources with explicit-path priority:

- An exact local path wins. Use `./sales.csv` or an absolute path to require a particular location. Directory-qualified paths never fall back to a different directory.
- On WSL, Windows separators and drive paths such as `C:\Users\Pat\Downloads\sales.csv` are supported. An existing literal filename containing a backslash takes precedence.
- For a missing bare filename, lookup is literal and case-insensitive across the working directory, project root, their `data` folders, and `Downloads`, `Desktop`, and `Documents` under the local home.
- Set `WSL_USER` to a single Windows profile name to include those three folders under `/mnt/c/Users/<name>`. Explicit paths work without this setting. Working-directory searches skip the Windows profiles tree when launched at or above `/mnt/c/Users`.
- Multiple matches require an explicit path.
- For SQLite URLs, use standard SQLAlchemy syntax. For a filename containing `?`, pass the literal path to `execute_sql_mission` or use a percent-encoded SQLite `file:` URI with `uri=true`. Repeated or invalid SQLite URI modes fail preflight.

## Scoped Analyst Memory

Multi-sheet Excel and SQL missions can consult prior joins and quality warnings stored in SQLite (`memory_manager.py`, `memory_schema.py`). Single-sheet routes do not use memory.

### Database Location and Safety

- Multi-sheet and SQL missions default to `analyst_memory.db` in the launch directory.
- Set `ANALYST_MEMORY_DB` to a separate filesystem path to override it. An explicit `MemoryManager(db_path)` takes precedence. Changing the location leaves existing history in place.
- A source overlapping the memory database or its SQLite journal, WAL, or shared-memory sidecars fails preflight, including through symlinks and hard links.

### Choosing a History Scope

- **Default (snapshot-scoped):** A local file must have the same resolved path, source type, structural signature, and ordered analytical frame fingerprints to reuse history. Moving a file or changing its data starts a separate history.
- **Non-file SQL sources:** Run without history by default because connection strings can contain secrets and do not reliably identify a dataset.
- **Opt-in refresh family:** Pass the same case-sensitive `refresh_family` to `run_analysis_pipeline`, `execute_multi_sheet_mission`, or `execute_sql_mission`—for example `await run_analysis_pipeline(path, refresh_family="retail-west")`, the CLI flag `--refresh-family retail-west`, or the GUI refresh family field.
  - Choose a distinct name for each dataset and trust boundary.
  - `refresh_family` replaces path and snapshot checks, but source type, sheet and column names, and the Excel population manifest must still match (so changes in Excel row ranges or counts can still start a new history).

### Privacy, Provenance, and Failure Containment

- Scoped keys use a versioned digest. The planner receives up to 10 recent join hints and 10 recent warnings with bounded text. Keys, source paths, and family names stay out of the planning request. Free-text findings may still contain sensitive information; protect the memory database accordingly.
- Each join still requires a fresh contract and audit on reuse; prior warnings never waive a current Critic finding.
- Legacy history stays under its original keys and remains readable via `await manager.load(legacy_hash)`. Missions never automatically adopt legacy history.
- New warnings use the additive `quality_warnings_v2` table. Each final paired Critic decision counts once, including a rejection without warnings. Retries and missions without a final review do not count. A finding type and subject count once per review, keeping the last explanation and original first-seen time. Accepted and draft records are separate; legacy provenance is unknown.
- `memory_status` and `memory_notices` describe the outcome and are displayed in the CLI and GUI. If history cannot be opened or read, the mission continues without reading hints or saving updates. Individual invalid rows are skipped and the family is read-only for that run. Write failures roll back the review and are disclosed separately from publication.
- Join pruning is manual: `await manager.prune_stale_joins(schema_hash, older_than_days=365)` requires a positive integer and removes only joins strictly older than that many elapsed 24-hour periods. Records with unreadable or timezone-free timestamps are retained.
