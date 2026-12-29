# Data Ingestion, Populations, Discovery, and Joins

This reference documents how the engine ingests CSV, Excel, and SQL sources, resolves analytical row populations, generates semantic planning metadata, and audits relational joins.

## CSV Source Integrity

`lib/csv_ingestion.py` reads a CSV as one table named after the file stem using Python's `csv.reader` with UTF-8 (optional BOM), comma separators, double quotes, doubled quotes for escaping, and LF, CRLF, or CR line endings:

- Quoted fields can contain commas and line breaks; embedded line endings and Unicode text are preserved.
- The first logical record must supply one nonblank header per column. Header names are case-sensitive and kept verbatim. Names that coincide after trimming surrounding whitespace are rejected.
- Malformed quoting, invalid UTF-8, fields beyond the Python CSV parser's size limit, and nonblank records of the wrong width stop loading.
- Every subsequent logical record contributes one ordered row. A blank line outside quotes supplies one empty field per column (so in a one-column file, `x\n1\n\n2\n` has three data records). A final line terminator adds no row.
- Empty unquoted fields and quoted empty fields (`""`) are missing by default. Literal `NA`, `N/A`, `NULL`, `None`, and `NaN` remain text. Spaces are significant.

### Type Inference and Precision

The reader evaluates every nonmissing field in a column before assigning types. Quoting controls CSV syntax only:

- Automatic numeric input uses ASCII digits, an optional leading minus, and an unpadded integer part. Fractions need digits on both sides of the point. Scientific notation needs a decimal point or a signed exponent (`1.2e3` and `1e-3` are numeric; `1E3` stays text). Exponents use at most four digits.
- Leading plus, zero-padded integers, `-0`, whitespace, underscores, Unicode digits, nonfinite tokens, dates, and boolean words keep the column textual (`001` and `1` stay distinct).
- Integers remain exact, including nullable signed and unsigned 64-bit values; larger integers use Python objects (verified integer limit: 512 digits). Mixed integers and floats retain their individual types; strict joins reject mixed keys, and verified summaries reject mixed columns with integer magnitudes above `2^53`. Numeric predicates still compare these values directly.
- Fractional and scientific inputs must pass verified Decimal bounds and produce a finite binary64 with `Decimal(str(float(value))) == Decimal(value)`. If an input is mathematically integral, the float must store that integer exactly—even for decimal or scientific spellings such as `1000000000000000100.0` or `1.0000000000000001e18` (both would change by 28 in binary64). Verified summaries disclose floating input and use 17 significant digits, including for integer-only subgroups.
- One incompatible field keeps the entire column's nonmissing strings intact. For plausible numeric input (including precision loss, overflow, and underflow), discovery records a `numeric_limitations` entry on the sheet, which single-sheet profiling carries into evidence, Critic review, and published limitations. Whole-column validation requires additional time and memory.

### Explicit CSV Policies

Pass `csv_schema` and/or `csv_missing_values` to `run_analysis_pipeline`, `execute_analysis_mission`, `load_file_discovery`, or `run_dataset_discovery`:

```python
from lib.data_discovery_lib import load_file_discovery
from service_layer import run_analysis_pipeline

options = {
    "csv_schema": {"version": "text", "price": "decimal", "quantity": "integer", "rate": "float"},
    "csv_missing_values": {"price": ["", "N/A"], "version": []},
}
discovery, frames = load_file_discovery("Sales.csv", **options)
# In an async application, pass the same options to the analysis pipeline:
# result = await run_analysis_pipeline("Sales.csv", **options)
```

- Keys must match actual headers. Each missing-token list **replaces** the default `[""]` for that column before typing. Matching is exact and case-sensitive; an empty list retains empty strings. Unspecified columns keep automatic inference.
- `text`: preserves each nonmissing token (use for numeric-looking IDs, version strings, or significant formatting such as trailing zeros).
- `integer`: requires signed or unsigned ASCII integer syntax; explicit declarations allow leading plus and zero padding and discard that formatting.
- `float`: accepts integer, decimal, and scientific forms (including bare exponents) and enforces the same finite display and exact integer checks as automatic float conversion. Unsafe values stop loading rather than falling back to text.
- `decimal`: accepts the same forms and stores homogeneous exact `Decimal` values (up to 512 coefficient digits, absolute stored exponent up to 512, adjusted exponent below 512, literal length up to 1,024 characters).
- Explicit conversion errors stop loading. Unknown columns, invalid policies, and CSV options passed on Excel or SQL sources also fail. Errors omit field contents.

## Analytical Row Populations (Excel, CSV, SQL)

For Excel (`lib/population.py`), a workbook with multiple worksheets routes to multi-sheet analysis unless `target_sheet` is supplied. Direct single-sheet calls (`execute_analysis_mission(path)`) may omit `target_sheet` only when there is one worksheet. Unavailable or ambiguous selections stop preflight.

### Header Resolution and Row Counting

- A flat worksheet normally supplies headers in row 1. Automatic lower-header resolution requires one agreed, full-width Excel table or AutoFilter starting in column A, with every preceding row blank or containing a single full-width merged text title.
- Headers must be complete, unmerged, nonblank, and uniquely labelled both as source values and after text conversion and whitespace trimming (trimming is for validation only). Formula and error headers are unsupported. Multiple declared tables or conflicting header positions stop analysis; conflicting end rows with an ordinary row-1 header retain the rows and disclose uncertainty.
- Excel header values use the string form read by `openpyxl` (independent of Excel display formatting) across frames, metadata, joins, and measurements.
- Loaded rows count from immediately below the header through the last physically populated row, including internal blanks and formula cells even if a result is unavailable. Explicitly stored empty text (`""`) counts as a value; formatting alone does not extend the population. CSV counts logical data records; SQL uses all rows in the loaded result. One-based ordinals are local to that load, not persistent entity identifiers.

### Saved Formula Results, Totals Rows, and Footers

- The loader does **not** execute formulas; Excel values come from saved workbook caches at independently checked row positions.
- A selected error cell, formula error, or missing formula result stops preflight with a cell address. Cached zero, false, and text results retain their types; a formula with string cache (`t="str"`) and explicit empty `<v/>` stores `""`, whereas an absent value element or empty numeric cache is an unknown result. Literal text such as `#N/A` remains text. Reports disclose use of saved formula results because freshness cannot be verified.
- **Totals rows:** A table with one declared totals row (`totalsRowCount=1`) and a matching AutoFilter ending one row earlier (same header and columns) automatically excludes the total only when the full table boundary reconciles with loaded rows or a separately identified footer, without contradictory visibility flags or boundary-crossing merges. A visibility flag, label, formula, or shortened filter alone cannot establish a total. Explicit row selections take precedence.
- **Footers:** Automatic footer exclusion requires a full-width, header-aligned table or AutoFilter range, agreement among declarations, a fully blank separator immediately after the range, and a distinct footer layout (full-width merged text or matching explicit footer-only style). Any ordinary continuation preserves the entire suffix; missing identifiers, sparse records, and duplicates are retained. Every automatic footer exclusion remains disclosed as uncertain.

### Explicit Overrides and Runtime Frame Fingerprints

For explicit Excel selection, pass `population_overrides` (inclusive physical Excel row numbers; an empty list selects zero rows) and/or `header_overrides` to the service API:

```python
result = await run_analysis_pipeline(
    path,
    population_overrides={"Sales": [(2, 46), (50, 51)]},
    header_overrides={"Sales": 3},
)
```

- A user-selected header must be valid and agree with declared header positions; selected data ranges must lie strictly below it. Overlapping, out-of-bounds, and unknown-sheet selections fail. Unspecified sheets use automatic resolution.
- `MissionResult["populations"]` maps each source to loaded, included, and excluded counts, included ranges, exclusions with reasons, resolution method, and boundary uncertainty.
- Discovery, local backend preflight, and deterministic validation share one SHA-256 runtime digest (`lib/frame_integrity.py`) over frame shape, typed ordered axes, column dtypes, and values using length-prefixed encoding. Fingerprints stay local and contribute to the default memory snapshot key; Excel memory keys also include the versioned population policy and manifest.

## Semantic Column Discovery

Planning metadata separates four independent signals (`lib/data_discovery_lib.py`):

- **`value_family`:** Describes nonmissing observations (`numeric`, `boolean`, `temporal`, `text`, `mixed`, `other`, `empty`). Storage dtype remains available; nullable Boolean columns from Excel and SQL retain pandas nullable `boolean` storage.
- **`profile`:** Exploratory numeric profiling support (`numeric` or `none`), restricted to finite real numbers (excluding Boolean, temporal, complex, empty, and non-finite columns). Quiet `Decimal("NaN")` is treated as missing across discovery, profiling, and measurements. `outlier_eligible` requires mathematically non-trivial Tukey 1.5xIQR support (at least 4 valid observations and 2 distinct values). `numeric_measurement` requires an observed value and full validation by the verified numeric engine (for example, exact Decimals or Python integers outside native 64-bit storage can still support verified arithmetic).
- **`inferred_role`:** Suggests a possible identifier, code, or measure, or leaves the role undetermined. `name_hint` inspects case-insensitive final tokens separated by punctuation, whitespace, or camel case (ID/key hints include `PK`, `FK`, `UUID`, `GUID`; `code` is separate; `num`/`no`/`number` are ambiguous). Original labels are preserved.
- **`nonmissing_count`, `distinct_count`, and `unit_step`:** Describe inspected rows; `unit_step` records `+1` or `-1` for at least three consecutive whole values in nonmissing observation order. Distinctness and order never establish an identifier.

Both strategy routes receive these signals without sample rows or values (lean mode uses compact JSON). Standalone SQL previews inspect up to 500 rows per table; SQL missions derive metadata and join candidates anew from full loaded tables. Strategy exclusions apply to numerical profiles only; missingness covers every column.

## Relational Joins and Measurement Grain

`lib/joins.py` enforces explicit join contracts for multi-sheet Excel and SQL missions:

- Every join specifies ordered key columns, direction, join type (`inner`, `left`, `outer`), expected cardinality, analytical purpose, output grain, and preservation requirement. Discovery overlap and historical configurations are suggestions only.
- Use `"on_column": "id"` for a single shared name, or `"key_pairs": [{"left": "term", "right": "period"}, {"left": "slot", "right": "hour"}]` for composite/renamed keys (each column may appear once per side). Components compare in order in native type families; a missing component makes the whole tuple unmatched. Empty strings, zero, and leading zeros retain source meaning. Incompatible or mixed key types are rejected.
- Before merging, the engine counts non-null keys across both complete analytical inputs and requires an exact match to declared directional cardinality. Uniqueness is an observation about the current snapshot, not a database constraint.
- Same-name paired keys share one output column (including on right-only rows); differently named keys are retained on both sides; other overlapping labels receive `_x` and `_y` suffixes (suffix collisions reject the plan). No records are deduplicated; input order and identifiers are retained within each source, with right-only rows last.
- `left_row` / `right_row` grains prohibit repetition on that side and require every output row to have a member on that side. `row_pair` permits expansion; many-to-many additionally requires an explicit rationale and plan-specific output ceiling reviewed by the Critic.
- **Allocation ceilings:** 2,000,000 combined input rows per step, 1,000,000 output rows per step, 64 original source roles per step, 10,000,000 estimated cells across the plan (including provenance columns), and 10,000,000 for `input_rows * key_components` per step. These are allocation guards, not byte-level memory guarantees.
- Source-position pairs, uniqueness, per-input multiplicities, and resulting column values are reconciled post-merge. An unsuccessful step discards the entire plan's pending output; `join_audits` and `join_failure` expose completed audits, rejected proposals, and unexecuted steps.
- Derived tables receive their own `frame_digest`. Checked aggregates on a derived table must specify `population="joined_rows"`; source counts and fan-out-sensitive source measures belong on the source table. Only reconciled joins with at least one match and an eligible, Critic-approved report are written to memory (single-name keys as SQLite `TEXT`, other ordered pairs as JSON `BLOB`).

### Relationship Discovery Bounds

- Shared names qualify through naming or low-distinctness hints; cross-name matching also checks related stems such as `Depots.id` and `Loads.depot_code` (case-insensitive unless labels collide within a table). Discovery examines single keys only; strategy can still specify composite keys.
- Discovery reports `shared_keys`, `matched_pairs`, and per-side row/null/distinct/duplicate/matched/unmatched/repeated counts without sending key values to the planner. Partial SQL previews report `sampled` evidence and leave cardinality/join type unknown.
- An inner hint requires complete 1:1 coverage in both directions; a conditional left hint places the repeating side on the left. Partial 1:1 and many-to-many matches require an independent decision.
- **Discovery budgets:** 10,000 pair comparisons per name index, 256 shared-name and 64 cross-name shortlist candidates (up to 8 sorted identifier stems per table), 2,000,000 input rows per pair/cache entry, and 10,000,000 cumulative input key observations per discovery call. Truncation is disclosed via `relationship_limitations`.
