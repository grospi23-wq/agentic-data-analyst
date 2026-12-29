# Architecture and Evaluation Lessons

This document summarizes what the current deterministic verification architecture catches, where it falls short on open-ended analytical discovery, and how independent evaluation reshaped the development roadmap.

> **Evidence boundary:** Historical benchmark figures below come from an earlier baseline (`bb3c43c9`) and a closed planning-only screen. Subsequent commits added planning, evidence-check, and blocker-continuity improvements that passed offline tests and CI, but **no equivalent post-fix end-to-end benchmark has been run yet**. Historical results should not be read as current end-to-end performance.

## What Deterministic Verification Catches

The pinned engine (`lib/measurements.py`, `lib/joins.py`, `lib/population.py`, `lib/validation.py`, `pptx_renderer.py`) reliably prevents a broad class of LLM data-analysis failures:

- **Arithmetic and precision errors:** Exact `Fraction` arithmetic, exact midpoint square roots, and strict CSV typing stop silent float drift, truncated large integers, and corrupted leading-zero identifiers (`001` vs `1`).
- **Unverified or fabricated citations:** Narrative claims must cite attempt-scoped `[[ev:...]]` references backed by independently recomputed measurements over SHA-256-fingerprinted frames. Unreferenced numeric literals in report prose and mismatched chart points fail validation before publication.
- **Join fan-out distortion:** Relational merges require exact pre-merge cardinality contracts and post-merge source-position reconciliation. Columns from repeated source rows are automatically excluded from numeric profiling and fan-out-sensitive source sums.
- **Spreadsheet boundary errors:** Excel ingestion checks physical row positions, refuses formula errors or missing cached results, and records explicit population manifests for headers, totals rows, and footers.
- **Dropped review blockers:** Active `severity="block"` findings from the Critic are tracked with stable IDs and provenance digests across retries so a follow-up draft cannot silently bypass an unresolved blocker.
- **Chart and slide drift:** Staged `.pptx` files and their embedded chart workbooks are reopened and verified against reviewed claims and graphical separation bounds before atomic publication.

## What Deterministic Verification Misses

Verification proves that *reported aggregates match the loaded frames under the stated specification*. It does **not** guarantee analytical usefulness or sound discovery:

1. **Blind up-front planning:** The CDO planner runs before profiling and sees only schema metadata, key overlap counts, and bounded non-label summaries—no raw rows, category labels, or outcome-by-group distributions. Its hypotheses and primary questions become mandatory obligations that the Analyst cannot retire even when exploration reveals a more consequential pattern.
2. **Narrow verified measurement catalog:** `lib/measurements.py` covers 23 bounded aggregate methods. Exploratory Python (`execute_python_analysis`) can inspect other patterns, but its outputs cannot be cited directly in published claims. Insights requiring calendar bucketing, distinct-entity counts, row-level derived expressions, multivariate controls, or statistical tests are difficult or impossible to publish cleanly.
3. **Tool-less Critic decoupled from business value:** The Critic has no data-inspection tools and sees only compiled claims, profile summaries, and audit payloads. Its analytical validity score (`score`) is intentionally separate from Track 2 insight value (`overall_value_score`), so a mathematically clean but superficial report can earn a high internal score while missing the core business story.
4. **Prose-level inferential leaps:** Quantities written in words, causal claims, and unwarranted leaps from an aggregate statistic to a stronger conclusion still depend on semantic review rather than deterministic checks.

## How Independent Evaluation Changed the Plan

Two independent evaluation findings exposed the gap between internal verification and analytical discovery:

### 1. Historical End-to-End Benchmark (Run 19, Baseline `bb3c43c9`)

On an earlier end-to-end retail evaluation against baseline `bb3c43c9`:

- **Internal verification:** `34/34` measurements passed deterministic verification and the internal Critic scored the report **`0.96`**.
- **Independent evaluation:** The same report scored **`6/18`** with **`0/8`** reference discovery coverage. In one finding, an aggregate correlation was used to infer stability of an individual ratio.

These scores measure different properties: internal verification confirmed that the reported numbers were accurately computed, while independent review showed that accurate arithmetic alone did not produce useful discovery or prevent an inferential leap. Later commits addressed specific planning, evidence-check, and blocker-continuity issues (verified by offline unit tests and CI), but current end-to-end performance remains unmeasured until a fresh baseline run is executed.

### 2. Controlled Planning Screen (Closed — Declined)

To test whether giving the CDO planner explicit domain definitions would reliably produce the intended target population and required contrast, a 12-call controlled planning screen was run and scored once under a locked rubric before reveal:

- **Focal conditions:** Every focal condition passed `0/2`.
- **Neutral controls:** Passed `2/2` without definitions and `0/2` with definitions.
- **Decision:** **Decline.** Definitions informed comparisons between states, but did not reliably cause the planner to establish the intended population exclusion and required contrast.

Because this was a planning-only screen, it does not establish downstream execution effectiveness, causality, or general performance. This planning screen informed our decision to defer additional formal planning requirements and establish an end-to-end evaluation baseline first. The experiment did not directly test whether additional requirements would improve analytical discovery.

## Resulting Roadmap

Based on these findings, an unpublished draft layer of formal answer-requirement checks was retired rather than merged, and development pivoted to a leaner, evidence-led sequence:

1. **Preserve the deterministic core:** Keep the verified measurement engine, join/population audits, and read-back-validated PowerPoint renderer intact.
2. **Build a lean evaluation baseline:** Define a small, transparent evaluation set (analytical integrity, discovery quality, business usefulness) with expectations frozen before running the unchanged system end-to-end.
3. **Separate technical cleanup from architecture changes:** Assess unused scaffolding and dependencies independently after documenting and baselining the current system.
4. **Let measured failure modes drive targeted changes:** Prioritize the smallest change supported by baseline evidence—such as an exploratory digest, user business question or glossary input, targeted measurement-catalog extensions, or giving the Critic access to supporting evidence—without weakening independent verification.
