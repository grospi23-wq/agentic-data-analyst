# Verification, Measurements, and Publication

This reference documents exploratory profiling precision, the deterministic measurement engine, structured exploration, chart precision guards, validation/Critic contracts, and deterministic PowerPoint publication.

## Exploratory Profiling and Precision

`generated_modules/data_profiler.py` preserves SQL driver `Decimal` values and native 64-bit integers and reuses the verified Tukey quartile/fence primitives from `lib/descriptive_statistics.py`:

- **Outliers:** Quartiles, strict 1.5xIQR fences (`v < Q1 - 1.5 IQR` or `v > Q3 + 1.5 IQR`), outlier counts, and denominators (`outlier_count / valid_count`) match `measure_table` exactly across integers (including beyond `±2^53`), finite floats, mixed integer/float columns, and supported Decimals. Quartiles preserve native scale without fixed two-decimal truncation, and `OutlierReport` rejects `NaN`/`Inf`. Explicit `outlier_columns` / `target_columns_for_outliers` requests are respected; default profiling skips columns where Tukey 1.5xIQR cannot flag outliers (`< 4` valid values or constant).
- **Pearson correlations:** Boolean, temporal, complex, empty, and non-finite columns are excluded. Well-conditioned complete native float/safe-integer pairs use vectorized computation; Decimal, large-integer (`|x| > 2^53`), near-constant, missing-value, and extreme-magnitude (`1e160`, `1e-165`) pairs shift by the paired minimum in exact precision before scaling into `[0, 1]` and evaluating `statistics.correlation`. Tiny ULP rounding overshoot (`<= 16 * float_info.epsilon` past `±1`) falls back to exact rational `signed_squared_pearson` + `square_root` rather than blindly clamping; larger out-of-bounds or non-finite results are omitted with explicit reasons. `SheetAnalysisPlan.run_correlation_matrix=False` opts a sheet out of correlations while preserving missingness and outlier profiling.
- **Explicit omissions and join lineage:** Non-finite columns, out-of-range or non-round-tripping Decimals, mixed Decimals, integers exceeding native 64-bit storage, and incompatible requested columns emit explicit `numeric_limitations`. Quiet `Decimal("NaN")` is missing; signaling `Decimal("sNaN")` stops import. On joined tables, source columns whose `JoinAudit` lineage has repeated rows (`repeated_rows > 0`) are automatically omitted from numerical profiling with an explicit fan-out limitation, while missingness still covers every column.

## Deterministic Measurement Engine (`measure_table`)

`lib/measurements.py`, `lib/descriptive_statistics.py`, and `lib/grouped_measurements.py` evaluate bounded measurement specifications directly over reconciled source frames or audited joined-row frames.

- Successful `measure_table(table, measurement=...)` calls return a `claim` with canonical specification, result, and issued `report_refs`. Failed, invalid, and undefined responses are non-blocking and return `spec`, `result`, and `reason` at the top level with `claim=None`.
- The local profiler issues separate typed records for each table `row_count`, each eligible column `missing_count`, and (when eligible rows > 0) each column `missing_percent`. Each typed record has one current `report_ref` (suffixed `:count`/`:percent` citations are rejected on typed records). Legacy table/missing-column calls retain `:count`/`:percent` references and two-decimal percentage display. Analyst prompts receive a compact `Current evidence:` projection; canonical audit records and Critic payloads retain full metadata.

### Basic Methods, Filters, and Numeric Precision

- **Basic methods:** `row_count`, `filtered_count`, `missing_count`, `nonmissing_count`, `missing_percent`, `event_count`, `event_rate`, `sum`, `mean`, `median`, `min`, `max`.
- **Filters:** AND of up to 8 predicates using typed `text`, `boolean`, `integer`, `decimal`, `float`, `date`, or `datetime` operands. Integer and float operands work on integer, float, and mixed integer/float columns (using stored binary float values and preserving every integer digit even beyond `±2^53`). Other types require a matching operand type. Membership (`in`) accepts up to 16 literals of a single type. Ordered comparisons accept numbers, dates, and datetimes. Only explicit missingness predicates match missing values. Unknown conjunctions exclude the row and are counted separately (`false` dominates `unknown`).
- **Temporal operands:** `date` (`2026-12-22`) and `datetime` (`2026-12-22T09:30:00`, `2026-12-22T09:30:00+02:00`) must match source type and timezone awareness. Aware timestamps compare by UTC instant. Date-like text stays text; a date does not match a midnight timestamp.
- **Counts and rates:** Results record source and eligible rows, valid and missing/unknown observations, and numerator/denominator when relevant. Missing percent uses all eligible rows; known-outcome event rates divide positives by known outcomes; all-eligible rates require every eligible outcome to be known. Empty counts are zero; zero denominators and numeric summaries without valid values are undefined.
- **Column compatibility & exact arithmetic:** Numeric columns support integers, floats, integer/float mixtures, or Decimals alone (validated across the full source column before filtering/grouping). Mixed columns containing integers with magnitude above `2^53` are rejected for summaries; pure integer columns keep full precision. Arithmetic uses exact `Fraction` values: terminating integer/Decimal results keep all digits, nonterminating exact results use 34 significant decimal digits (half-even), and any nonmissing float in an input column marks floating-input precision (17 significant digits, half-even, including integer-only subgroups). `NaN` is missing; infinite inputs and signaling Decimal NaNs are rejected. Integer/Decimal inputs support up to 512 digits; result strings are capped at 1,100 characters.
- **Verification binding & non-blocking exploration:** The application binds canonical specs to the attempt and frame fingerprint and independently recomputes every published claim against trusted frames. Exploratory `measure_table` calls do not create irreversible obligations or trigger mandatory replay; failed, invalid, and undefined calls return clear diagnostics and remain non-blocking while surfacing in Critic `measurement_audit` (with invalid attempts preserving only allowlisted structural metadata—recognized method and trusted schema columns—and stripping raw operands and untrusted table or column names). Explicit CDO obligations (`H_business`, `H_cross_sheet`, `Q1..Qn`) and `unsupported_claims` remain strictly enforced.

### Verified Ratios of Sums (`ratio_of_sums`)

Use `ratio_of_sums` for two distinct additive columns on the same population:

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

- Each group uses the **same rows for both sums**. `missing_policy="complete_pairs"` drops rows missing either operand; `all_eligible` requires complete data across the eligible group.
- `ratio_scale="ratio"` computes `num_sum / den_sum`; `percent` multiplies by 100. Sums, ranks, and comparisons use unrounded rational values.
- Every group (including omitted ranks) requires at least one complete pair and a strictly positive denominator sum; any negative paired denominator makes the result undefined even if the sum is positive. Zero-denominator rows retain their numerators; numerators may be signed and percentages are unbounded.
- Joined `ratio_of_sums` requires a reconciled join and one unambiguous, unrepeated source for each operand across the audited output before filtering.
- Ratios support `view="rank"` and chart series `measure` (not `contribution`, `pareto`, or pie slices). Differences on the percent scale use `percentage_points`; `relative_change` requires a positive baseline. Recompute pooled ratios over combined rows rather than averaging group ratios.

### Grouped Measurements and Comparisons

- Specify 1–3 ordered grouping columns (`missing="include"` forms observed null groups; `missing="exclude"` drops rows with any missing key component from groups and share denominators). Eligibility filters apply before partitioning.
- Default `view="rank"` orders all observed groups by unrounded measure descending with competition ranks and deterministic canonical typed-key tie-breaking. `limit` selects 1–20 rows (default 7) and records `omitted_groups`.
- Grouped Pearson supports ranking only, ordered by exact signed square `r * abs(r)` before square-root rounding (each group requires at least 2 complete pairs and variation in both columns).
- Undefined `ratio_of_sums` results (such as groups with zero or negative denominators) are never citable as numeric claims, charts, or partial rankings; they are non-blocking at the deterministic gate and are surfaced to the Critic in `measurement_audit.failed_or_undefined` so the Critic can block unsupported use or missing material limitations.
- `contribution` and `pareto` views divide each group by the sum across **all included groups** (including omitted ranks) and require additive counts or sums of nonnegative observations with a strictly positive total.
- `grouping.comparison` compares `baseline` and `target` typed-key tuples under identical contract parameters using `difference`, `absolute_difference`, `relative_change` (requires strictly positive baseline), or `percentage_points` (percent scale only). Both group results are returned even outside the display limit.

### Descriptive Statistics

| Method | Definition and Scope |
| --- | --- |
| `variance_population`, `variance_sample` | Sum of squared deviations from exact mean divided by `n` or `n - 1` (squared source units; sample requires `n >= 2`). |
| `std_population`, `std_sample` | Positive square root of variance in original units (constant population has zero dispersion). |
| `q1`, `median`, `q3`, `iqr` | Inclusive linear interpolation at zero-based position `(n - 1) * p` for `p = 0.25, 0.5, 0.75`; `IQR = Q3 - Q1`. |
| `outlier_count`, `outlier_rate` | Observations strictly below `Q1 - 1.5 IQR` or above `Q3 + 1.5 IQR` (equality with a fence is in range; rate is % of valid observations). |
| `pearson` | Paired complete observations (`column`, `second_column`), exact centered cross products and square root of product of centered sums of squares (undefined for constant columns or `< 2` pairs). |

All centering, interpolation, fence comparisons, and group ordering use rational arithmetic; irrational square roots are rounded once half-even (34 significant digits for exact inputs, 17 for floats) by comparing squared candidate midpoints with the exact rational, bounding error by 0.5 ULP. These methods describe observed rows only and do not estimate p-values, representativeness, or causation.

## Structured Exploration and Charts

- `execute_python_analysis(code, structured=True)` returns bounded summaries (DataFrames up to 8 rows x 6 columns, lists/dicts up to 12 entries, max depth 4 / 96 nodes, strings up to 160 chars, tagged strings for exact integers/Decimals, 7,168-byte total ceiling). Size limits do not anonymize data, and exploratory outputs cannot directly support published quantitative claims.
- Chart proposals (`lib/evidence_charts.py`) supply `chart_type` and 1–7 distinct selected `evidence_refs` (for grouped claims, `group_series` in `measure`, `share`, `cumulative`). Bars support rankings (or a lone scalar); pies require every part of a verified nonnegative additive whole; category lines require complete, regularly spaced numeric or calendar categories; cumulative Pareto lines retain the full denominator in rank order.
- Graphical values use 15 significant decimal digits (half-even) converted to finite normal binary64 (or zero). Integers must survive exactly, relative conversion error is capped at `5.1e-15`, and every pairwise gap must survive within `1/1000` of its verified size. Full verified text retains canonical precision, and chart slides disclose graphical precision.

## Validation, Correction, Critic Review, and Publication

1. **Isolated attempts & provenance:** Each synthesis attempt starts from an isolated deep copy of loaded tables with an attempt-scoped ID; historical evidence IDs are never valid citations. Prior-attempt measurements are retained in immutable `evidence_history` snapshots bound by the attempt digest without mandatory replay.
2. **Selection reconciliation (`lib/selection.py`):** Repairs pure bookkeeping between `selected_evidence` and cited `[[ev:...]]` references (adding cited current eligible refs and pruning unreferenced recomputable profiler selections) without editing text or removing measurement evidence. Abstains completely if any reference is malformed, ambiguous, historical, or ineligible.
3. **Compilation & deterministic checks (`lib/report_compiler.py`, `lib/validation.py`):** Resolves `[[ev:...]]` markers into `AnalystOutput`, expands measured populations/values/counts, recomputes every claim, and verifies explicit obligations, `unsupported_claims`, chart points, and literal digits. If only narrative coverage fails and every omitted claim is bound to an answered obligation, deterministic `Supplementary evidence` is appended and re-validated.
4. **Optional 1-shot text correction:** Only localized remaining literal digits and missing narrative coverage qualify for the tool-free `correction_agent` (1 request per attempt, output/HTTP retries disabled, preserving citation order, selections, charts, unsupported claims, and limitations). Every corrected draft is re-compiled and re-checked.
5. **Revision history & Critic binding:** `revision_history` tracks draft diffs across corrections and attempts. The Critic receives a compact digest-bound projection (`lib/critic_review.py`) containing the eligible compiled report, `cited_claims`, `ranking_comparison_cues`, mission-wide `measurement_audit` (`uncited_computed`, `failed_or_undefined`, and sanitized `invalid_attempts` across current and prior attempts), profile context, proposed presentation preview, evidence checks, and revision history. Pure Critic protocol faults on otherwise clean approvals qualify for one bounded Critic-only protocol retry on the unchanged candidate.
6. **Blocker continuity & scoring:** Every `severity="block"` finding from a paired Critic decision gets a stable application-owned ID (`BF1..BFn`) tracked across localized and full retries via lossless identity and provenance digests. Publication fails closed unless every active blocker receives a valid, complete, non-stale `BlockingFindingResolution`. Critic scores must be finite in `[0, 1]`, capped at `0.30` for block findings, `0.50` for other rejections, and `0.85` for approval with warnings (no minimum score for approval). Track 2 `insight_scores` weight statistical strength 40%, novelty 30%, and decision leverage 30% using exact decimal arithmetic (`< 0.30` low, `> 0.60` high, boundaries moderate) and do not gate publication or join memory.
7. **Deterministic presentation (`lib/presentation.py`, `pptx_renderer.py`):** Orders reviewed sections deterministically (title, hypothesis, report, aggregates, charts in original order, limitations), renders native `python-pptx` objects and speaker notes to a staging directory, reopens the staged `.pptx` and embedded chart workbooks to verify text/notes/charts, and atomically publishes to `outputs/`.

`scoped_checks_passed` covers these aggregate checks only; qualitative meaning, claim completeness, population selection, causal inference, and quantities written in words depend on source semantics and review. Unresolved material claims belong in `unsupported_claims` and prevent publication.
