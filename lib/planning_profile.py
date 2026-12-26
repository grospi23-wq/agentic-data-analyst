"""Bounded, read-only, privacy-preserving preliminary planning summary for CDO strategy.

Computes compact, non-citable aggregate signals from reconciled source frames before
CDO strategy generation, reusing existing discovery facts without mutating frames,
running joins, modifying schema identities, writing memory, or exposing category labels,
row samples, raw extrema, private paths, cell lists, small-cell details, or row masks.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
import json
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd

from lib.data_discovery_lib import ColumnMetadata, GlobalDiscoveryMap, SheetMetadata
from lib.measurements import native

# Named, deterministic, testable resource limits applied across a mission.
MAX_GROUP_DISPLAY_LIMIT = 20
MAX_PLANNING_TABLES = 20
MAX_DIMENSIONS_PER_TABLE = 12
MAX_NUMERIC_COLUMNS_PER_TABLE = 16
MAX_DIMENSION_PAIRS_PER_TABLE = 15
MAX_MISSINGNESS_TARGETS_PER_TABLE = 8
MAX_MISSINGNESS_PAIRS_PER_TABLE = 16
MAX_JOINT_GRID_CELLS = MAX_GROUP_DISPLAY_LIMIT * MAX_GROUP_DISPLAY_LIMIT  # 400
MAX_PLANNING_CELLS = 500_000
MAX_PLANNING_BYTES = 12_288
MIN_DISCLOSURE_COUNT = 2

SIGNAL_NAMES = frozenset({"concentration", "missingness_by_group", "category_mix", "numeric_shape"})
PLANNING_NOTICE = (
    "Read-only preliminary planning hints computed per original table. "
    "Non-citable and not verified evidence. High category-mix distance or missingness shift "
    "prioritizes checking subgroup mix or coverage, never proves reversal, causation, or significance; "
    "zero distance does not exclude effect differences. An omitted signal is unknown."
)


@dataclass(frozen=True)
class PlanningLimits:
    """Named, deterministic bounds and aggregate-disclosure controls."""
    max_tables: int = MAX_PLANNING_TABLES
    max_group_display_limit: int = MAX_GROUP_DISPLAY_LIMIT
    max_dimensions_per_table: int = MAX_DIMENSIONS_PER_TABLE
    max_numeric_columns_per_table: int = MAX_NUMERIC_COLUMNS_PER_TABLE
    max_dimension_pairs_per_table: int = MAX_DIMENSION_PAIRS_PER_TABLE
    max_missingness_targets_per_table: int = MAX_MISSINGNESS_TARGETS_PER_TABLE
    max_missingness_pairs_per_table: int = MAX_MISSINGNESS_PAIRS_PER_TABLE
    max_joint_grid_cells: int = MAX_JOINT_GRID_CELLS
    max_total_cells: int = MAX_PLANNING_CELLS
    max_serialized_bytes: int = MAX_PLANNING_BYTES
    min_disclosure_count: int = MIN_DISCLOSURE_COUNT
    restricted_signals: frozenset[str] = frozenset()


DEFAULT_PLANNING_LIMITS = PlanningLimits()


@dataclass(frozen=True)
class PlanningWorkStats:
    """Local execution work counters for diagnostics and resource-bound tests."""
    tables_scanned: int
    dimensions_scanned: int
    dimension_pairs_scanned: int
    missingness_pairs_scanned: int
    numeric_columns_scanned: int
    cells_scanned: int
    serialized_bytes: int
    omissions_count: int


@dataclass(frozen=True)
class PlanningSummaryResult:
    """Serialized planning hints plus local-only work statistics (stats never enter prompts)."""
    payload: dict[str, Any]
    stats: PlanningWorkStats


def _is_unique_column(df: pd.DataFrame, col_name: str) -> bool:
    if col_name not in df.columns:
        return False
    return isinstance(df.columns.get_loc(col_name), Integral)


def _extract_dimension_keys(series: pd.Series, family: str) -> list[str | bool | None] | None:
    """Extract canonical local keys for homogeneous text or Boolean columns without mutating series."""
    out: list[str | bool | None] = []
    for raw in series:
        if raw is None or raw is pd.NA or raw is pd.NaT:
            out.append(None)
            continue
        if isinstance(raw, (float, np.floating)) and np.isnan(raw):
            out.append(None)
            continue
        if family == "boolean":
            if isinstance(raw, (bool, np.bool_)):
                out.append(bool(raw))
            else:
                return None
        elif family == "text":
            if isinstance(raw, str):
                out.append(raw)
            else:
                return None
        else:
            return None
    return out


def _round_fraction(value: Fraction, places: int = 4) -> float:
    return round(float(value), places)


def _compute_tvd(
    keys_a: list[str | bool | None],
    keys_b: list[str | bool | None],
) -> tuple[Fraction | None, int, int, int, int]:
    """Compute exact TVD between observed joint distribution and product of marginals over the full grid.

    Returns (tvd_fraction_or_none, both_present, missing_either, missing_a, missing_b).
    Empty combinations (i, j) with n_ij = 0 are included over all observed marginals on rows where
    both keys are present.
    """
    joint: Counter[tuple[str | bool, str | bool]] = Counter()
    marg_a: Counter[str | bool] = Counter()
    marg_b: Counter[str | bool] = Counter()
    both_present = missing_either = missing_a = missing_b = 0

    for a, b in zip(keys_a, keys_b, strict=True):
        a_miss = a is None
        b_miss = b is None
        if a_miss:
            missing_a += 1
        if b_miss:
            missing_b += 1
        if a_miss or b_miss:
            missing_either += 1
            continue
        both_present += 1
        marg_a[a] += 1
        marg_b[b] += 1
        joint[(a, b)] += 1

    if both_present == 0:
        return None, 0, missing_either, missing_a, missing_b

    n = both_present
    total_abs = 0
    for ka, na in marg_a.items():
        for kb, nb in marg_b.items():
            nij = joint.get((ka, kb), 0)
            total_abs += abs(n * nij - na * nb)
    return Fraction(total_abs, 2 * n * n), both_present, missing_either, missing_a, missing_b


def _serialize_bytes(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def _enforce_byte_budget(payload: dict[str, Any], max_bytes: int) -> dict[str, Any]:
    """Deterministically trim lower-priority sections so the mission payload never exceeds max_bytes."""
    if _serialize_bytes(payload) <= max_bytes:
        return payload

    omissions = list(payload.get("omissions", []))
    note = f"Planning summary truncated to respect max_serialized_bytes ({max_bytes})."

    def mark_truncated() -> None:
        if note not in omissions:
            omissions.append(note)
        payload["omissions"] = omissions

    # 1. Trim per-table secondary arrays from back to front across tables (reverse table order).
    tables = payload.get("tables", [])
    for section in ("missingness_by_group", "numeric_shape", "dimensions", "category_mix"):
        for table_entry in reversed(tables):
            items = table_entry.get(section)
            if not isinstance(items, list) or not items:
                continue
            while items and _serialize_bytes(payload) > max_bytes:
                items.pop()
                mark_truncated()
            if not items:
                table_entry.pop(section, None)
            if _serialize_bytes(payload) <= max_bytes:
                return payload

    # 2. Trim whole trailing tables if still over budget.
    while tables and _serialize_bytes(payload) > max_bytes:
        tables.pop()
        mark_truncated()

    # 3. Trim table-level omission strings if still over budget.
    for table_entry in reversed(tables):
        t_om = table_entry.get("omissions")
        while isinstance(t_om, list) and t_om and _serialize_bytes(payload) > max_bytes:
            t_om.pop()
            mark_truncated()
        if isinstance(t_om, list) and not t_om:
            table_entry.pop("omissions", None)

    # 4. Trim top-level omissions (keeping the truncation note) if still over budget.
    while len(omissions) > 1 and _serialize_bytes(payload) > max_bytes:
        if omissions[0] != note:
            omissions.pop(0)
        else:
            omissions.pop()
        payload["omissions"] = omissions

    # 5. Final fail-safe for extreme tiny custom byte budgets in tests.
    if _serialize_bytes(payload) > max_bytes:
        payload.pop("tables", None)
        if _serialize_bytes(payload) > max_bytes:
            minimal = {"citable": False, "truncated": True}
            if _serialize_bytes(minimal) <= max_bytes:
                return minimal
            return {}
    return payload


def build_planning_summary_with_stats(
    discovery: GlobalDiscoveryMap,
    dfs: Mapping[str, pd.DataFrame],
    *,
    limits: PlanningLimits = DEFAULT_PLANNING_LIMITS,
) -> PlanningSummaryResult:
    """Build compact read-only planning hints per original table under deterministic resource bounds."""
    cells_remaining = limits.max_total_cells
    cells_scanned = 0
    tables_scanned = 0
    dimensions_scanned = 0
    dimension_pairs_scanned = 0
    missingness_pairs_scanned = 0
    numeric_columns_scanned = 0

    mission_omissions: list[str] = []
    table_entries: list[dict[str, Any]] = []

    def consume_cells(needed: int) -> bool:
        nonlocal cells_remaining, cells_scanned
        if needed > cells_remaining:
            return False
        cells_remaining -= needed
        cells_scanned += needed
        return True

    restricted = limits.restricted_signals
    if restricted:
        names = ", ".join(sorted(restricted & SIGNAL_NAMES))
        if names:
            mission_omissions.append(
                f"Aggregate disclosure restricted for signal(s): {names}; omitted signals are unknown."
            )

    all_table_names = sorted(discovery.sheets.keys())
    if len(all_table_names) > limits.max_tables:
        skipped = len(all_table_names) - limits.max_tables
        mission_omissions.append(
            f"Skipped {skipped} table(s) under max_tables limit ({limits.max_tables})."
        )
    selected_table_names = all_table_names[:limits.max_tables]

    for table_name in selected_table_names:
        meta: SheetMetadata = discovery.sheets[table_name]
        df = dfs.get(table_name)
        table_omissions: list[str] = []
        unsupported_types: dict[str, int] = Counter()

        if df is None:
            table_omissions.append("Source frame unavailable for planning summary.")
            table_entries.append({
                "table": table_name,
                "row_count": meta.row_count,
                "inspected_rows": meta.inspected_rows,
                "scope": "complete" if meta.inspected_rows == meta.row_count else "sampled",
                "omissions": table_omissions,
            })
            continue

        tables_scanned += 1
        n_rows = len(df)
        scope = "complete" if (meta.inspected_rows == meta.row_count == n_rows) else "sampled"
        if scope == "sampled":
            table_omissions.append(
                f"Sample scope: inspected {meta.inspected_rows} of {meta.row_count} rows."
            )

        # Partition columns using existing discovery facts (no guesses about business roles).
        dim_candidates: list[ColumnMetadata] = []
        numeric_candidates: list[ColumnMetadata] = []
        missing_targets: list[ColumnMetadata] = []

        for col in meta.columns:
            if not _is_unique_column(df, col.name):
                unsupported_types["ambiguous_or_absent"] += 1
                continue
            if col.value_family in {"mixed", "other", "temporal", "empty"}:
                unsupported_types[col.value_family] += 1
            elif col.value_family in {"text", "boolean"}:
                if (
                    2 <= col.distinct_count <= limits.max_group_display_limit
                    and col.nonmissing_count > col.distinct_count
                ):
                    dim_candidates.append(col)
                elif col.distinct_count > limits.max_group_display_limit:
                    unsupported_types["high_cardinality_dimension"] += 1
                elif col.nonmissing_count <= col.distinct_count and col.nonmissing_count > 0:
                    unsupported_types["unique_or_non_repeated_dimension"] += 1
                else:
                    unsupported_types["constant_dimension"] += 1
            elif col.value_family == "numeric":
                if col.numeric_measurement:
                    numeric_candidates.append(col)
                else:
                    unsupported_types["non_measurable_numeric"] += 1

            base_rows = meta.inspected_rows if meta.inspected_rows > 0 else n_rows
            missing_count = max(0, base_rows - col.nonmissing_count)
            if 0 < missing_count < base_rows:
                missing_targets.append(col)

        # Deterministic priority: most compact repeated grouping dimensions first.
        dim_candidates.sort(key=lambda c: (c.distinct_count, c.name))
        if len(dim_candidates) > limits.max_dimensions_per_table:
            table_omissions.append(
                f"Skipped {len(dim_candidates) - limits.max_dimensions_per_table} candidate dimension(s) "
                f"under max_dimensions_per_table ({limits.max_dimensions_per_table})."
            )
            dim_candidates = dim_candidates[:limits.max_dimensions_per_table]

        numeric_candidates.sort(key=lambda c: c.name)
        if len(numeric_candidates) > limits.max_numeric_columns_per_table:
            table_omissions.append(
                f"Skipped {len(numeric_candidates) - limits.max_numeric_columns_per_table} numeric column(s) "
                f"under max_numeric_columns_per_table ({limits.max_numeric_columns_per_table})."
            )
            numeric_candidates = numeric_candidates[:limits.max_numeric_columns_per_table]

        missing_targets.sort(key=lambda c: (-(n_rows - c.nonmissing_count), c.name))
        if len(missing_targets) > limits.max_missingness_targets_per_table:
            table_omissions.append(
                f"Skipped {len(missing_targets) - limits.max_missingness_targets_per_table} missingness target(s) "
                f"under max_missingness_targets_per_table ({limits.max_missingness_targets_per_table})."
            )
            missing_targets = missing_targets[:limits.max_missingness_targets_per_table]

        # 1. Extract local keys for candidate dimensions and compute concentration signals.
        dim_entries: list[dict[str, Any]] = []
        extracted_dims: dict[str, tuple[ColumnMetadata, list[str | bool | None], Counter[str | bool]]] = {}
        cell_budget_hit = False

        for col in dim_candidates:
            if not consume_cells(n_rows):
                cell_budget_hit = True
                break
            keys = _extract_dimension_keys(df[col.name], col.value_family)
            if keys is None:
                unsupported_types["heterogeneous_values"] += 1
                continue
            dimensions_scanned += 1
            counts: Counter[str | bool] = Counter(k for k in keys if k is not None)
            nonmissing = sum(counts.values())
            missing = n_rows - nonmissing
            extracted_dims[col.name] = (col, keys, counts)

            entry: dict[str, Any] = {
                "column": col.name,
                "value_family": col.value_family,
                "nonmissing_count": nonmissing,
                "missing_count": missing,
                "distinct_count": len(counts),
            }
            if "concentration" not in restricted and nonmissing >= limits.min_disclosure_count and len(counts) >= 2:
                min_group = min(counts.values())
                if min_group >= limits.min_disclosure_count:
                    top_count = max(counts.values())
                    hhi = sum(Fraction(c * c, nonmissing * nonmissing) for c in counts.values())
                    entry["top_share"] = _round_fraction(Fraction(top_count, nonmissing))
                    entry["concentration_hhi"] = _round_fraction(hhi)
                else:
                    table_omissions.append(
                        f"Concentration omitted for {col.name} under small-cell disclosure threshold."
                    )
            dim_entries.append(entry)

        # 2. Category-mix signals (TVD) on bounded pairs of extracted candidate dimensions.
        mix_entries: list[dict[str, Any]] = []
        if "category_mix" not in restricted and len(extracted_dims) >= 2 and not cell_budget_hit:
            candidate_pairs: list[tuple[int, int, str, str]] = []
            dim_names = list(extracted_dims.keys())
            skipped_grid = 0
            for a_name, b_name in combinations(dim_names, 2):
                ka = len(extracted_dims[a_name][2])
                kb = len(extracted_dims[b_name][2])
                grid = ka * kb
                if grid > limits.max_joint_grid_cells:
                    skipped_grid += 1
                    continue
                # Prioritize pairs guaranteed to fit inside the 20-group display contract.
                priority = 0 if grid <= limits.max_group_display_limit else 1
                pair_sorted = (a_name, b_name) if a_name < b_name else (b_name, a_name)
                candidate_pairs.append((priority, grid, pair_sorted[0], pair_sorted[1]))
            if skipped_grid:
                table_omissions.append(
                    f"Skipped {skipped_grid} dimension pair(s) exceeding max_joint_grid_cells "
                    f"({limits.max_joint_grid_cells})."
                )
            candidate_pairs.sort()
            if len(candidate_pairs) > limits.max_dimension_pairs_per_table:
                table_omissions.append(
                    f"Skipped {len(candidate_pairs) - limits.max_dimension_pairs_per_table} dimension pair(s) "
                    f"under max_dimension_pairs_per_table ({limits.max_dimension_pairs_per_table})."
                )
                candidate_pairs = candidate_pairs[:limits.max_dimension_pairs_per_table]

            for _, grid, col_a, col_b in candidate_pairs:
                if not consume_cells(n_rows):
                    cell_budget_hit = True
                    break
                dimension_pairs_scanned += 1
                _, keys_a, _ = extracted_dims[col_a]
                _, keys_b, _ = extracted_dims[col_b]
                tvd_exact, both_present, missing_either, missing_a, missing_b = _compute_tvd(keys_a, keys_b)
                coverage = _round_fraction(Fraction(both_present, n_rows)) if n_rows > 0 else 0.0
                pair_entry: dict[str, Any] = {
                    "columns": [col_a, col_b],
                    "both_present_rows": both_present,
                    "coverage_rate": coverage,
                    "missing_either_key_rows": missing_either,
                    "missing_first_key_rows": missing_a,
                    "missing_second_key_rows": missing_b,
                    "complete_group_output_feasible": grid <= limits.max_group_display_limit,
                }
                if tvd_exact is None:
                    pair_entry["available"] = False
                    pair_entry["tvd"] = None
                elif both_present < limits.min_disclosure_count:
                    pair_entry["available"] = False
                    pair_entry["tvd"] = None
                    table_omissions.append(
                        f"Category-mix TVD suppressed for ({col_a}, {col_b}) under small-cell disclosure threshold."
                    )
                else:
                    pair_entry["available"] = True
                    pair_entry["tvd"] = _round_fraction(tvd_exact)
                mix_entries.append(pair_entry)

            # Sort pairs deterministically: highest TVD first (unavailable last), then column names.
            mix_entries.sort(
                key=lambda item: (
                    0 if item["available"] else 1,
                    -(item["tvd"] if item["tvd"] is not None else -1.0),
                    item["columns"][0],
                    item["columns"][1],
                )
            )

        # 3. Changes in missingness across candidate dimension groups.
        missingness_entries: list[dict[str, Any]] = []
        if "missingness_by_group" not in restricted and extracted_dims and missing_targets and not cell_budget_hit:
            miss_masks: dict[str, list[bool]] = {}
            for target in missing_targets:
                if not consume_cells(n_rows):
                    cell_budget_hit = True
                    break
                miss_masks[target.name] = df[target.name].isna().tolist()

            miss_pair_candidates = [
                (dim_name, target.name)
                for dim_name in extracted_dims
                for target in missing_targets
                if target.name != dim_name and target.name in miss_masks
            ]
            if len(miss_pair_candidates) > limits.max_missingness_pairs_per_table:
                table_omissions.append(
                    f"Skipped {len(miss_pair_candidates) - limits.max_missingness_pairs_per_table} "
                    f"missingness-by-group check(s) under max_missingness_pairs_per_table "
                    f"({limits.max_missingness_pairs_per_table})."
                )
                miss_pair_candidates = miss_pair_candidates[:limits.max_missingness_pairs_per_table]

            for dim_name, target_name in miss_pair_candidates:
                if not consume_cells(n_rows):
                    cell_budget_hit = True
                    break
                _, keys_d, counts_d = extracted_dims[dim_name]
                if len(counts_d) < 2:
                    continue
                if min(counts_d.values()) < limits.min_disclosure_count:
                    table_omissions.append(
                        f"Missingness-by-group omitted for ({dim_name}, {target_name}) "
                        "under small-cell disclosure threshold."
                    )
                    continue
                missingness_pairs_scanned += 1
                t_missing = miss_masks[target_name]
                group_total: Counter[str | bool] = Counter()
                group_miss: Counter[str | bool] = Counter()
                eligible = 0
                eligible_miss = 0
                for key, is_miss in zip(keys_d, t_missing, strict=True):
                    if key is None:
                        continue
                    eligible += 1
                    group_total[key] += 1
                    if is_miss:
                        eligible_miss += 1
                        group_miss[key] += 1
                if eligible == 0 or len(group_total) < 2:
                    continue
                rates = [Fraction(group_miss[k], cnt) for k, cnt in group_total.items()]
                rate_range = max(rates) - min(rates)
                if rate_range > 0:
                    missingness_entries.append({
                        "dimension": dim_name,
                        "target_column": target_name,
                        "eligible_rows": eligible,
                        "missing_dimension_rows": n_rows - eligible,
                        "overall_missing_rate": _round_fraction(Fraction(eligible_miss, eligible)),
                        "group_missing_rate_range": _round_fraction(rate_range),
                    })
            missingness_entries.sort(
                key=lambda item: (
                    -item["group_missing_rate_range"],
                    item["dimension"],
                    item["target_column"],
                )
            )

        # 4. Safe aggregate shape indicators for numeric columns (no raw extrema or values).
        numeric_entries: list[dict[str, Any]] = []
        if "numeric_shape" not in restricted and numeric_candidates and not cell_budget_hit:
            for col in numeric_candidates:
                if not consume_cells(n_rows):
                    cell_budget_hit = True
                    break
                numeric_columns_scanned += 1
                has_zero = False
                has_negative = False
                has_positive = False
                valid = 0
                unsupported_obs = False
                for raw in df[col.name]:
                    try:
                        kind, val = native(raw)
                    except Exception:
                        unsupported_obs = True
                        break
                    if kind is None:
                        continue
                    if kind not in {"integer", "float", "decimal"}:
                        unsupported_obs = True
                        break
                    valid += 1
                    if val == 0:
                        has_zero = True
                    elif val < 0:
                        has_negative = True
                    else:
                        has_positive = True
                if unsupported_obs:
                    unsupported_types["non_measurable_numeric"] += 1
                    continue
                num_entry: dict[str, Any] = {
                    "column": col.name,
                    "nonmissing_count": valid,
                    "missing_count": n_rows - valid,
                    "profile": col.profile,
                    "outlier_eligible": col.outlier_eligible,
                    "constant": col.distinct_count <= 1,
                }
                if valid >= limits.min_disclosure_count:
                    num_entry.update({
                        "has_zero": has_zero,
                        "has_negative": has_negative,
                        "has_positive": has_positive,
                        "all_nonnegative": not has_negative,
                        "ratio_denominator_feasible": (not has_negative) and has_positive,
                    })
                elif valid > 0:
                    table_omissions.append(
                        f"Numeric sign indicators omitted for {col.name} under small-cell disclosure threshold."
                    )
                numeric_entries.append(num_entry)

        if cell_budget_hit:
            table_omissions.append(
                f"Remaining scans stopped under mission max_total_cells limit ({limits.max_total_cells})."
            )

        table_entry: dict[str, Any] = {
            "table": table_name,
            "row_count": meta.row_count,
            "inspected_rows": meta.inspected_rows,
            "scope": scope,
        }
        if dim_entries:
            table_entry["dimensions"] = dim_entries
        if mix_entries:
            table_entry["category_mix"] = mix_entries
        if missingness_entries:
            table_entry["missingness_by_group"] = missingness_entries
        if numeric_entries:
            table_entry["numeric_shape"] = numeric_entries
        if unsupported_types:
            table_entry["unsupported_or_skipped_columns"] = dict(sorted(unsupported_types.items()))
        if table_omissions:
            table_entry["omissions"] = table_omissions
        table_entries.append(table_entry)

        if cell_budget_hit:
            remaining_tables = len(selected_table_names) - tables_scanned
            if remaining_tables > 0:
                mission_omissions.append(
                    f"Skipped {remaining_tables} remaining table(s) under max_total_cells limit "
                    f"({limits.max_total_cells})."
                )
            break

    payload: dict[str, Any] = {
        "citable": False,
        "notice": PLANNING_NOTICE,
        "tables": table_entries,
    }
    if mission_omissions:
        payload["omissions"] = mission_omissions

    payload = _enforce_byte_budget(payload, limits.max_serialized_bytes)
    serialized_bytes = _serialize_bytes(payload)
    total_omissions = len(payload.get("omissions", [])) + sum(
        len(t.get("omissions", [])) for t in payload.get("tables", []) if isinstance(t, dict)
    )
    stats = PlanningWorkStats(
        tables_scanned=tables_scanned,
        dimensions_scanned=dimensions_scanned,
        dimension_pairs_scanned=dimension_pairs_scanned,
        missingness_pairs_scanned=missingness_pairs_scanned,
        numeric_columns_scanned=numeric_columns_scanned,
        cells_scanned=cells_scanned,
        serialized_bytes=serialized_bytes,
        omissions_count=total_omissions,
    )
    return PlanningSummaryResult(payload=payload, stats=stats)


def build_planning_summary(
    discovery: GlobalDiscoveryMap,
    dfs: Mapping[str, pd.DataFrame],
    *,
    limits: PlanningLimits = DEFAULT_PLANNING_LIMITS,
) -> dict[str, Any]:
    """Return the compact, read-only, non-citable planning hints payload."""
    return build_planning_summary_with_stats(discovery, dfs, limits=limits).payload


__all__ = [
    "DEFAULT_PLANNING_LIMITS",
    "MAX_DIMENSION_PAIRS_PER_TABLE",
    "MAX_DIMENSIONS_PER_TABLE",
    "MAX_GROUP_DISPLAY_LIMIT",
    "MAX_JOINT_GRID_CELLS",
    "MAX_MISSINGNESS_PAIRS_PER_TABLE",
    "MAX_MISSINGNESS_TARGETS_PER_TABLE",
    "MAX_NUMERIC_COLUMNS_PER_TABLE",
    "MAX_PLANNING_BYTES",
    "MAX_PLANNING_CELLS",
    "MAX_PLANNING_TABLES",
    "MIN_DISCLOSURE_COUNT",
    "PLANNING_NOTICE",
    "PlanningLimits",
    "PlanningSummaryResult",
    "PlanningWorkStats",
    "SIGNAL_NAMES",
    "build_planning_summary",
    "build_planning_summary_with_stats",
]
