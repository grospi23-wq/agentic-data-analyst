"""Audit ordered equijoins on complete analytical frames."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from lib.frame_integrity import frame_digest

Cardinality = Literal["one_to_one", "one_to_many", "many_to_one", "many_to_many"]
MAX_INPUT_ROWS = 2_000_000
MAX_OUTPUT_ROWS = 1_000_000
MAX_PLAN_CELLS = 10_000_000
MAX_LINEAGE_ROLES = 64


class JoinError(ValueError):
    """Operator-facing join failure without source values."""

    rejection: JoinRejection | None = None


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class KeyPair(FrozenModel):
    left: str = Field(min_length=1)
    right: str = Field(min_length=1)


class JoinKeys(BaseModel):
    on_column: str | None = Field(default=None, min_length=1)
    key_pairs: tuple[KeyPair, ...] | None = None

    @model_validator(mode="after")
    def validate_keys(self):
        if (self.on_column is None) == (self.key_pairs is None):
            raise ValueError("Specify exactly one of on_column and key_pairs.")
        if self.key_pairs is not None:
            pairs = self.key_pairs
            if not pairs or len({p.left for p in pairs}) != len(pairs) or len({p.right for p in pairs}) != len(pairs):
                raise ValueError("Key pairs must be nonempty and use each column only once per side.")
        return self

    @property
    def pairs(self) -> tuple[KeyPair, ...]:
        if self.key_pairs is not None:
            return self.key_pairs
        assert self.on_column is not None
        return (KeyPair(left=self.on_column, right=self.on_column),)


class JoinInstruction(JoinKeys, FrozenModel):
    left_sheet: str
    right_sheet: str
    join_type: Literal["inner", "left", "outer"]
    result_name: str = Field(min_length=1)
    expected_cardinality: Cardinality
    purpose: str = Field(min_length=1)
    output_grain: Literal["left_row", "right_row", "row_pair"]
    preserve: Literal["join_semantics", "all_left", "all_right", "both"]
    expansion_justification: str | None = None
    max_output_rows: int | None = Field(default=None, ge=0, strict=True)

    @model_validator(mode="after")
    def require_contract(self):
        if not self.purpose.strip() or not self.result_name.strip():
            raise ValueError("A join needs an analytical purpose and a result name.")
        if self.expected_cardinality == "many_to_many" and (
            self.output_grain != "row_pair" or not (self.expansion_justification or "").strip()
            or self.max_output_rows is None
        ):
            raise ValueError("Many-to-many requires row-pair grain, an expansion rationale and a row bound.")
        return self


class SideAudit(FrozenModel):
    input_rows: int
    non_null_rows: int
    distinct_keys: int
    duplicate_keys: int
    excess_key_rows: int
    null_rows: int
    matched_rows: int
    unmatched_non_null_rows: int
    represented_rows: int
    repeated_rows: int
    max_copies: int

    @computed_field
    @property
    def unmatched_rows(self) -> int:
        return self.input_rows - self.matched_rows


class ColumnOrigin(FrozenModel):
    source_column: str
    output_column: str


class SourceMultiplicity(FrozenModel):
    source: str
    role: str
    columns: tuple[ColumnOrigin, ...]
    input_rows: int
    represented_rows: int
    repeated_rows: int
    max_copies: int


class JoinPrediction(FrozenModel):
    contract: JoinInstruction
    actual_cardinality: Cardinality
    left: SideAudit
    right: SideAudit
    matched_pairs: int
    expected_rows: int


class JoinRejection(FrozenModel):
    contract: JoinInstruction
    reason: str
    prediction: JoinPrediction | None
    actual_rows: int | None
    left_input_rows: int | None
    right_input_rows: int | None
    discarded_audits: tuple[JoinAudit, ...]
    unattempted_results: tuple[str, ...]


class JoinAudit(JoinPrediction):
    actual_rows: int
    lineage: tuple[SourceMultiplicity, ...]

    def limitations(self) -> list[str]:
        c = self.contract
        lines = [f"{c.result_name}: {self.actual_rows} joined rows; grain: {c.output_grain}.",
                 f"{c.left_sheet} to {c.right_sheet}: observed {self.actual_cardinality}. "
                 "Business relationship unverified."]
        for role, side in (("Left", self.left), ("Right", self.right)):
            if side.null_rows or side.unmatched_non_null_rows:
                lines.append(f"{role}: {side.null_rows} null keys, {side.unmatched_non_null_rows} unmatched non-null rows; "
                             f"{side.represented_rows} of {side.input_rows} input rows represented.")
        for root in self.lineage:
            if root.repeated_rows:
                lines.append(f"{root.source} ({root.role}): {root.repeated_rows} source rows repeated, "
                             f"up to {root.max_copies} copies. Calculate source-level measures on the source table.")
        return lines


@dataclass
class _Lineage:
    source: str
    role: str
    size: int
    positions: np.ndarray
    columns: tuple[tuple, ...]


@dataclass
class JoinBatch:
    audits: dict[str, JoinAudit]
    fingerprints: dict[str, str]


def join_plan_cells(rows, left, right, common_key_count, roles):
    return max(1, rows) * (len(left.columns) + len(right.columns) - common_key_count + roles + 2)


def key_cardinality(left_duplicates: bool, right_duplicates: bool) -> Cardinality:
    """Classify both non-null key populations, including keys outside the overlap."""
    if left_duplicates:
        return "many_to_many" if right_duplicates else "many_to_one"
    return "one_to_many" if right_duplicates else "one_to_one"


def join_key_type(series):
    non_null = series.dropna()
    kind = pd.api.types.infer_dtype(non_null.to_numpy(dtype=object), skipna=False)
    if len(non_null) and kind not in {"integer", "string", "floating", "boolean", "bytes", "decimal",
                                     "date", "datetime", "datetime64", "timedelta", "timedelta64"}:
        raise JoinError("Unsupported or mixed join key types.")
    return kind if len(non_null) else None


def _key_vector(frame, columns):
    if len(columns) == 1:
        return frame[columns[0]]
    components = frame[columns]
    complete = components.notna().all(axis=1).to_numpy()
    keys = np.full(len(frame), None, dtype=object)
    keys[complete] = np.fromiter(components.loc[complete].itertuples(index=False, name=None), dtype=object)
    return pd.Series(keys, index=frame.index, dtype=object)


def _side(series, own, other, keep):
    valid = series.notna().to_numpy()
    matches = np.zeros(len(series), dtype=np.int64)
    matches[valid] = [other.get(key, 0) for key in series[valid]]
    matched = int(np.count_nonzero(matches))
    copies = np.maximum(matches, 1) if keep else matches
    non_null = sum(own.values())
    return SideAudit(input_rows=len(series), non_null_rows=non_null, distinct_keys=len(own),
                     duplicate_keys=sum(n > 1 for n in own.values()), excess_key_rows=non_null - len(own),
                     null_rows=len(series) - non_null, matched_rows=matched,
                     unmatched_non_null_rows=non_null - matched, represented_rows=int(np.count_nonzero(copies)),
                     repeated_rows=int(np.count_nonzero(copies > 1)), max_copies=int(copies.max(initial=0))), copies


def _match_positions(left, right, how):
    # Only non-null original keys participate. Payloads never enter the pandas merge.
    def keyed(series, label):
        positions = np.flatnonzero(series.notna().to_numpy())
        return pd.DataFrame({"key": series.iloc[positions].to_numpy(dtype=object), label: positions})

    matches = keyed(left, "l").merge(keyed(right, "r"), on="key", how="inner", sort=False)
    lpos, rpos = matches.l.to_numpy(dtype=np.int64), matches.r.to_numpy(dtype=np.int64)
    if how in {"left", "outer"}:
        missing = np.setdiff1d(np.arange(len(left)), lpos)
        lpos, rpos = np.r_[lpos, missing], np.r_[rpos, np.full(len(missing), -1, dtype=np.int64)]
    if how == "outer":
        missing = np.setdiff1d(np.arange(len(right)), rpos)
        lpos, rpos = np.r_[lpos, np.full(len(missing), -1, dtype=np.int64)], np.r_[rpos, missing]
    order = np.lexsort((rpos, np.where(lpos >= 0, lpos, len(left))))
    return lpos[order], rpos[order]


def _verify_pairs(left, right, pairs, lpos, rpos, lc, rc, predicted):
    if len(lpos) != predicted or len(rpos) != predicted:
        raise JoinError("Join output size differs from the independent prediction.")
    for positions, expected in ((lpos, lc), (rpos, rc)):
        if (np.any(positions < -1) or np.any(positions >= len(expected))
                or not np.array_equal(np.bincount(positions[positions >= 0], minlength=len(expected)), expected)):
            raise JoinError("Join output membership differs from predicted source multiplicities.")
    paired = (lpos >= 0) & (rpos >= 0)
    if np.any((lpos < 0) & (rpos < 0)) or pd.DataFrame({"l": lpos, "r": rpos}).duplicated().any():
        raise JoinError("Join output contains an invalid or duplicate source-row pair.")
    # Independently read the native components, including keys retained under different output names.
    for pair in pairs:
        a = left[pair.left].iloc[lpos[paired]].reset_index(drop=True)
        b = right[pair.right].iloc[rpos[paired]].reset_index(drop=True)
        if a.isna().any() or b.isna().any() or not a.astype(object).eq(b.astype(object)).all():
            raise JoinError("Join output contains an invalid source-row pair.")


def _take(series, positions):
    # Missing outer rows must never round integer identifiers or monetary values through float.
    if np.any(positions < 0) and isinstance(series.dtype, np.dtype):
        if series.dtype.kind in "iu":
            prefix = "UInt" if series.dtype.kind == "u" else "Int"
            series = series.astype(f"{prefix}{8 * series.dtype.itemsize}")
        elif series.dtype.kind == "b":
            series = series.astype("boolean")
    return series.array.take(positions, allow_fill=True)


def _materialize(left, right, common_keys, lpos, rpos):
    shared = set(left.columns).intersection(right.columns) - common_keys
    columns = {}
    for frame, positions, suffix in ((left, lpos, "_x"), (right, rpos, "_y")):
        for col in frame:
            if col in common_keys and suffix == "_y":
                continue
            label = f"{col}{suffix}" if col in shared else col
            if label in columns:
                raise JoinError("Join column suffixes would overwrite an output column.")
            if col in common_keys and np.any(lpos < 0):
                a, b = left[col], right[col]
                if a.dtype != b.dtype:
                    a, b = a.astype(object), b.astype(object)
                keys = pd.concat([a, b], ignore_index=True)
                columns[label] = keys.array.take(np.where(lpos >= 0, lpos, len(left) + rpos))
            else:
                columns[label] = _take(frame[col], positions)
    return pd.DataFrame(columns)


def _verify_payload(output, left, right, common_keys, lpos, rpos):
    """Read back each materialized column against the independently reconciled row pairs."""
    shared = set(left.columns).intersection(right.columns) - common_keys
    expected_columns = [f"{col}_x" if col in shared else col for col in left]
    expected_columns += [f"{col}_y" if col in shared else col for col in right if col not in common_keys]
    if list(output.columns) != expected_columns:
        raise JoinError("Materialized join columns differ from the source schemas.")
    for source, positions, suffix in ((left, lpos, "_x"), (right, rpos, "_y")):
        present = positions >= 0
        for col in source:
            label = f"{col}{suffix}" if col in shared else col
            values = output[label]
            if col not in common_keys and values.loc[~present].notna().any():
                raise JoinError("An unmatched output row acquired a source value.")
            actual = values.loc[present].reset_index(drop=True)
            expected = source[col].iloc[positions[present]].reset_index(drop=True)
            if not actual.isna().equals(expected.isna()):
                raise JoinError("Materialized values differ from source-row membership.")
            valid = expected.notna()
            if not actual[valid].astype(object).equals(expected[valid].astype(object)):
                raise JoinError("Materialized values differ from source-row membership.")


def _predict(frames, c):
    if c.result_name in frames:
        raise JoinError("The join result name collides with an existing table.")
    if c.left_sheet not in frames or c.right_sheet not in frames:
        raise JoinError("A requested join input is unavailable.")
    left, right = frames[c.left_sheet], frames[c.right_sheet]
    pairs = c.pairs
    if (not left.columns.is_unique or not right.columns.is_unique
            or any(p.left not in left or p.right not in right for p in pairs)):
        raise JoinError("Each join input needs the named key columns and unique column labels.")
    if len(left) + len(right) > MAX_INPUT_ROWS:
        raise JoinError("Join inputs exceed the application row bound.")
    if (len(left) + len(right)) * len(pairs) > MAX_PLAN_CELLS:
        raise JoinError("Join key components exceed the application resource bound.")
    for pair in pairs:
        ak, bk = join_key_type(left[pair.left]), join_key_type(right[pair.right])
        if ak and bk and ak != bk:
            raise JoinError("Incompatible join key types; identifiers were not converted.")
    a = _key_vector(left, [p.left for p in pairs])
    b = _key_vector(right, [p.right for p in pairs])
    ac, bc = Counter(a.dropna().tolist()), Counter(b.dropna().tolist())
    actual = key_cardinality(any(n > 1 for n in ac.values()), any(n > 1 for n in bc.values()))
    matched_pairs = sum(n * bc.get(k, 0) for k, n in ac.items())
    la, lc = _side(a, ac, bc, c.join_type != "inner")
    ra, rc = _side(b, bc, ac, c.join_type == "outer")
    left_only = la.represented_rows - la.matched_rows
    right_only = ra.represented_rows - ra.matched_rows
    predicted = matched_pairs + left_only + right_only
    prediction = JoinPrediction(contract=c, actual_cardinality=actual, left=la, right=ra,
                                matched_pairs=matched_pairs, expected_rows=predicted)
    return prediction, (a, b), lc, rc


def _execute(frames, roots, prediction, keys, lc, rc, remaining_cells, observed):
    c = prediction.contract
    left, right = frames[c.left_sheet], frames[c.right_sheet]
    common_keys = {p.left for p in c.pairs if p.left == p.right}
    la, ra = prediction.left, prediction.right
    predicted = prediction.expected_rows
    left_only = la.represented_rows - la.matched_rows
    right_only = ra.represented_rows - ra.matched_rows
    if prediction.actual_cardinality != c.expected_cardinality:
        raise JoinError(f"Expected {c.expected_cardinality} but observed {prediction.actual_cardinality} on non-null keys.")
    for role, audit, other_only in (("left", la, right_only), ("right", ra, left_only)):
        if c.preserve in {"both", "all_" + role} and audit.represented_rows != audit.input_rows:
            raise JoinError("The join would violate required population preservation.")
        if c.output_grain == role + "_row" and (other_only or audit.max_copies > 1):
            raise JoinError("The join would violate its declared output grain.")
    roles = sum(len(roots[name]) if name in roots else 1 for name in (c.left_sheet, c.right_sheet))
    cells = join_plan_cells(predicted, left, right, len(common_keys), roles)
    if (predicted > MAX_OUTPUT_ROWS or cells > remaining_cells or roles > MAX_LINEAGE_ROLES
            or (c.max_output_rows is not None and predicted > c.max_output_rows)):
        raise JoinError("Predicted join expansion exceeds the plan or application resource bound.")
    a, b = keys
    lpos, rpos = _match_positions(a, b, c.join_type)
    observed["rows"] = len(lpos)
    _verify_pairs(left, right, c.pairs, lpos, rpos, lc, rc, predicted)
    output = _materialize(left, right, common_keys, lpos, rpos)
    observed["rows"] = len(output)
    if len(output) != predicted:
        raise JoinError("Materialized join size differs from the prediction.")

    _verify_payload(output, left, right, common_keys, lpos, rpos)

    lineage, summaries = [], []
    overlaps = set(left.columns).intersection(right.columns) - common_keys
    for name, role, suffix, positions in ((c.left_sheet, "left", "_x", lpos), (c.right_sheet, "right", "_y", rpos)):
        parents = roots.get(name)
        if parents is None:
            identity = tuple((col, col) for col in frames[name].columns)
            parents = [_Lineage(name, "", len(frames[name]), np.arange(len(frames[name])), identity)]
        for parent in parents:
            origin = np.full(predicted, -1, dtype=np.int64)
            present = positions >= 0
            origin[present] = parent.positions[positions[present]]
            counts = np.bincount(origin[origin >= 0], minlength=parent.size)
            path = role + ("/" + parent.role if parent.role else "")
            columns = tuple((source, f"{col}{suffix}" if col in overlaps else col) for source, col in parent.columns)
            lineage.append(_Lineage(parent.source, path, parent.size, origin, columns))
            summaries.append(SourceMultiplicity(source=parent.source, role=path, input_rows=parent.size,
                             columns=tuple(ColumnOrigin(source_column=str(src), output_column=str(out)) for src, out in columns),
                             represented_rows=int(np.count_nonzero(counts)), repeated_rows=int(np.count_nonzero(counts > 1)),
                             max_copies=int(counts.max(initial=0))))
    audit = JoinAudit(**dict(prediction), actual_rows=len(output), lineage=tuple(summaries))
    return output, audit, lineage, cells


def run_join_plan(dfs, instructions):
    """Publish derived frames to the mission namespace only after the entire plan reconciles."""
    working, derived, roots, audits, fingerprints = dict(dfs), {}, {}, {}, {}
    budget = MAX_PLAN_CELLS
    for index, instruction in enumerate(instructions):
        c = JoinInstruction.model_validate(instruction.model_dump())
        prediction, observed = None, {}
        try:
            prediction, keys, lc, rc = _predict(working, c)
            output, audit, lineage, cost = _execute(working, roots, prediction, keys, lc, rc, budget, observed)
            fingerprint = frame_digest(output)
        except (ValueError, TypeError, OverflowError, KeyError) as exc:
            reason = str(exc) if isinstance(exc, JoinError) else "Join data could not be safely reconciled."
            failure = JoinError(reason)
            failure.rejection = JoinRejection(contract=c, reason=reason, prediction=prediction,
                actual_rows=observed.get("rows"),
                left_input_rows=len(working[c.left_sheet]) if c.left_sheet in working else None,
                right_input_rows=len(working[c.right_sheet]) if c.right_sheet in working else None,
                discarded_audits=tuple(audits.values()),
                unattempted_results=tuple(step.result_name for step in instructions[index + 1:]))
            raise failure from None
        name = c.result_name
        budget -= cost
        working[name] = derived[name] = output
        roots[name] = lineage
        fingerprints[name] = fingerprint
        audits[name] = audit
    dfs.update(derived)
    return JoinBatch(audits, fingerprints)
