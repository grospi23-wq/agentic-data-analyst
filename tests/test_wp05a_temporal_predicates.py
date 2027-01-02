"""WP05A regression tests: strict CalendarKey temporal predicates, nanosecond precision,
empty typed columns, mixed temporal types, NaT three-valued logic, and WP04/publication compatibility."""

from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

import agents
import missions
from execution_backend import LocalExecBackend
from lib.data_discovery_lib import load_file_discovery
from lib.evidence_charts import publication_chart
from lib.frame_integrity import frame_digest
from lib.joins import JoinInstruction, run_join_plan
from lib.measurements import (
    CalendarKey, MeasurementError, MeasurementSpec, Predicate,
    calculate, column_operand_kind, supports_numeric_measurement,
)
from lib.population import Population
from lib.report_compiler import compile_report
from lib.validation import (
    _safe_spec_label, check_claims, immutable_blocker, obligations_for,
)
from schema import AnalystDraft, DraftChart, DraftObligation
from test_mission_reliability import draft_for, obligations_for_prompt, run_route, runtime, sources  # noqa: F401
from test_scalar_measurements import context, measure, pred, report_for


# ---------------------------------------------------------------------------
# 1. CalendarKey & Predicate validation contracts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind,raw,expected", [
    ("date", "2024-01-15", "2024-01-15"),
    ("datetime", "2024-01-15T10:20:30", "2024-01-15T10:20:30"),
    ("datetime", "2024-01-15T10:20:30.5", "2024-01-15T10:20:30.500000"),
    ("datetime", "2024-01-15T10:20:30.000000000", "2024-01-15T10:20:30"),
    ("datetime", "2024-01-15T10:20:30.123456789", "2024-01-15T10:20:30.123456789"),
    ("datetime", "2024-01-15T10:20:30.123456789+02:00", "2024-01-15T08:20:30.123456789+00:00"),
    ("datetime", "2024-01-15T08:20:30Z", "2024-01-15T08:20:30+00:00"),
    ("datetime", "0001-01-01T00:00:00Z", "0001-01-01T00:00:00+00:00"),
    ("datetime", "0001-01-01T00:00:00-02:00", "0001-01-01T02:00:00+00:00"),
    ("datetime", "1000-01-01T00:00:00+02:00", "0999-12-31T22:00:00+00:00"),
    ("datetime", "9999-12-31T23:00:00+02:00", "9999-12-31T21:00:00+00:00"),
    ("datetime", "9999-12-31T23:00:00Z", "9999-12-31T23:00:00+00:00"),
])
def test_calendar_key_canonicalization_preserves_nanoseconds_and_utc(kind, raw, expected):
    key = CalendarKey(kind=kind, value=raw)
    assert key.value == expected
    assert CalendarKey.model_validate_json(key.model_dump_json()) == key
    if kind == "datetime" and "789" in raw:
        assert key.native().nanosecond == 789


@pytest.mark.parametrize("kind,bad_value", [
    ("date", "20240115"),
    ("date", "2024-W03-1"),
    ("date", "2024-02-30"),
    ("date", "2024-01-15T00:00:00"),
    ("datetime", "2024-01-15"),
    ("datetime", "2024-01-15 10:20:30"),
    ("datetime", "2024-01-15T10:20:30+24:00"),
    ("datetime", "2024-01-15T10:20:30+00:60"),
    ("datetime", "0000-01-01T00:00:00"),
    ("datetime", "0000-12-31T23:00:00-02:00"),
    ("datetime", "0001-01-01T00:00:00+02:00"),
    ("datetime", "9999-12-31T23:00:00-02:00"),
    ("datetime", "1600-01-01T00:00:00.123456789"),
])
def test_calendar_key_rejects_non_iso_or_invalid_values(kind, bad_value):
    with pytest.raises(ValidationError):
        CalendarKey(kind=kind, value=bad_value)


def test_predicate_deduplicates_calendar_in_set_and_rejects_incompatible_operands():
    p = Predicate.model_validate({
        "column": "ts",
        "op": "in",
        "operands": [
            {"kind": "datetime", "value": "2024-01-15T10:20:30.500+02:00"},
            {"kind": "datetime", "value": "2024-01-15T08:20:30.500000000Z"},
        ],
    })
    assert len(p.operands) == 1
    assert p.operands[0].value == "2024-01-15T08:20:30.500000+00:00"

    # Mixed date and datetime in one membership set -> invalid.
    with pytest.raises(ValidationError, match="homogeneous"):
        Predicate.model_validate({
            "column": "ts",
            "op": "in",
            "operands": [
                {"kind": "date", "value": "2024-01-15"},
                {"kind": "datetime", "value": "2024-01-15T00:00:00"},
            ],
        })

    # Mixed naive and tz-aware datetime in one membership set -> invalid.
    with pytest.raises(ValidationError, match="timezone awareness"):
        Predicate.model_validate({
            "column": "ts",
            "op": "in",
            "operands": [
                {"kind": "datetime", "value": "2024-01-15T00:00:00"},
                {"kind": "datetime", "value": "2024-01-15T00:00:00Z"},
            ],
        })

    # Ordered text and boolean remain rejected.
    for kind, val in (("text", "2024-01-15"), ("boolean", "true")):
        with pytest.raises(ValidationError, match="numeric or calendar"):
            Predicate.model_validate({"column": "c", "op": "ge", "operands": [{"kind": kind, "value": val}]})


def test_measurement_spec_round_trip_and_safe_label_with_temporal_predicates():
    spec = MeasurementSpec.model_validate({
        "table": "Orders",
        "method": "sum",
        "column": "amount",
        "filters": [
            pred("order_date", "ge", "date", "2024-01-01"),
            pred("updated_at", "lt", "datetime", "2024-06-01T00:00:00+02:00"),
        ],
    })
    restored = MeasurementSpec.model_validate_json(spec.model_dump_json())
    assert restored == spec
    assert 'order_date ge date("2024-01-01")' in spec.label()
    assert 'updated_at lt datetime("2024-05-31T22:00:00+00:00")' in spec.label()
    # Value-free safe label never leaks literal dates or timestamps.
    safe = _safe_spec_label(spec)
    assert "2024" not in safe and "order_date ge" in safe and "updated_at lt" in safe


# ---------------------------------------------------------------------------
# 2. Core temporal predicate evaluation, nanosecond precision, tz & NaT logic
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("op,vals,expected", [
    ("eq", ["2024-06-20"], "1"),
    ("ne", ["2024-06-20"], "2"),
    ("lt", ["2024-06-20"], "1"),
    ("le", ["2024-06-20"], "2"),
    ("gt", ["2024-06-20"], "1"),
    ("ge", ["2024-06-20"], "2"),
    ("in", ["2024-01-15", "2024-12-01"], "2"),
])
def test_date_column_all_operators_and_three_valued_missingness(op, vals, expected):
    frame = pd.DataFrame({
        "d": pd.Series([date(2024, 1, 15), date(2024, 6, 20), None, date(2024, 12, 1)], dtype=object),
        "amount": [10, 20, 30, 40],
    })
    spec = MeasurementSpec.model_validate({
        "table": "Orders", "method": "filtered_count",
        "filters": [pred("d", op, "date", *vals)],
    })
    res = calculate(spec, frame)
    assert res.value == expected and res.filter_unknown == 1 and res.source_rows == 4


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_datetime64_units_and_nat_filtering(unit):
    series = pd.Series(pd.to_datetime(["2024-01-15T10:00:00", "2024-06-20T12:00:00", None]), dtype=f"datetime64[{unit}]")
    frame = pd.DataFrame({"ts": series, "amount": [10, 25, 99]})
    spec = MeasurementSpec.model_validate({
        "table": "Orders", "method": "sum", "column": "amount",
        "filters": [pred("ts", "ge", "datetime", "2024-06-01T00:00:00")],
    })
    res = calculate(spec, frame)
    assert res.value == "25" and res.eligible == 1 and res.filter_unknown == 1


def test_nanosecond_precision_naive_and_tz_aware():
    # Naive nanosecond timestamps differing by 1 nanosecond.
    naive_frame = pd.DataFrame({
        "ts": pd.to_datetime([
            "2024-01-15T10:20:30.000000000",
            "2024-01-15T10:20:30.123456788",
            "2024-01-15T10:20:30.123456789",
            None,
        ]),
        "v": [1, 2, 4, 8],
    })
    assert calculate(MeasurementSpec.model_validate({
        "table": "T", "method": "sum", "column": "v",
        "filters": [pred("ts", "eq", "datetime", "2024-01-15T10:20:30")],
    }), naive_frame).value == "1"
    assert calculate(MeasurementSpec.model_validate({
        "table": "T", "method": "sum", "column": "v",
        "filters": [pred("ts", "eq", "datetime", "2024-01-15T10:20:30.123456789")],
    }), naive_frame).value == "4"
    assert calculate(MeasurementSpec.model_validate({
        "table": "T", "method": "sum", "column": "v",
        "filters": [pred("ts", "gt", "datetime", "2024-01-15T10:20:30.123456788")],
    }), naive_frame).value == "4"
    assert calculate(MeasurementSpec.model_validate({
        "table": "T", "method": "sum", "column": "v",
        "filters": [pred("ts", "in", "datetime", "2024-01-15T10:20:30", "2024-01-15T10:20:30.123456788")],
    }), naive_frame).value == "3"

    # Timezone-aware nanosecond timestamps across America/New_York and +02:00 / Z operands.
    ny_series = pd.to_datetime([
        "2024-01-15T05:20:30.123456788-05:00",  # 10:20:30.123456788Z
        "2024-01-15T05:20:30.123456789-05:00",  # 10:20:30.123456789Z
        None,
    ]).tz_convert("America/New_York")
    tz_frame = pd.DataFrame({"ts": ny_series, "v": [10, 20, 30]})
    res = calculate(MeasurementSpec.model_validate({
        "table": "T", "method": "sum", "column": "v",
        "filters": [pred("ts", "eq", "datetime", "2024-01-15T12:20:30.123456789+02:00")],
    }), tz_frame)
    assert res.value == "20" and res.filter_unknown == 1

    # Object column with mixed valid UTC offsets (all tz-aware) + np.datetime64 / Python datetime.
    obj_frame = pd.DataFrame({
        "ts": pd.Series([
            datetime(2024, 1, 15, 10, 0, 0, tzinfo=timezone.utc),
            datetime(2024, 1, 15, 12, 0, 0, tzinfo=timezone(timedelta(hours=2))),
            pd.NaT,
        ], dtype=object),
    })
    res_obj = calculate(MeasurementSpec.model_validate({
        "table": "T", "method": "filtered_count",
        "filters": [pred("ts", "eq", "datetime", "2024-01-15T10:00:00Z")],
    }), obj_frame)
    assert res_obj.value == "2" and res_obj.filter_unknown == 1


def test_three_valued_and_and_temporal_event_rates():
    frame = pd.DataFrame({
        "shipped": pd.Series([pd.Timestamp("2024-01-10"), pd.NaT, pd.Timestamp("2024-01-25"), pd.NaT]),
        "region": ["North", "North", "South", "South"],
    })
    # Three-valued AND: row 3 has region='South' (False) & shipped (unknown) => False, NOT unknown.
    # Row 1 has region='North' (True) & shipped (unknown) => unknown (filter_unknown == 1).
    filtered = calculate(MeasurementSpec.model_validate({
        "table": "Shipments", "method": "filtered_count",
        "filters": [
            pred("region", "eq", "text", "North"),
            pred("shipped", "le", "datetime", "2024-01-15T00:00:00"),
        ],
    }), frame)
    assert filtered.value == "1" and filtered.filter_unknown == 1

    # Event rate with temporal event predicate: known denominator succeeds; all_eligible is undefined due to NaT.
    known = calculate(MeasurementSpec.model_validate({
        "table": "Shipments", "method": "event_rate",
        "event": pred("shipped", "le", "datetime", "2024-01-15T00:00:00"),
        "denominator_policy": "known",
    }), frame)
    assert known.defined and known.value == "50" and (known.numerator, known.denominator, known.unknown) == (1, 2, 2)

    all_elig = calculate(MeasurementSpec.model_validate({
        "table": "Shipments", "method": "event_rate",
        "event": pred("shipped", "le", "datetime", "2024-01-15T00:00:00"),
        "denominator_policy": "all_eligible",
    }), frame)
    assert not all_elig.defined and all_elig.unknown == 2

    # Object column containing np.datetime64('NaT') works with both value predicates and is_missing.
    obj_nat = pd.DataFrame({"ts": pd.Series([np.datetime64("2024-01-10T00:00:00", "ns"), np.datetime64("NaT", "ns")], dtype=object)})
    assert calculate(MeasurementSpec.model_validate({
        "table": "T", "method": "filtered_count",
        "filters": [pred("ts", "is_missing")],
    }), obj_nat).value == "1"
    res_nat = calculate(MeasurementSpec.model_validate({
        "table": "T", "method": "filtered_count",
        "filters": [pred("ts", "ge", "datetime", "2024-01-01T00:00:00")],
    }), obj_nat)
    assert res_nat.value == "1" and res_nat.filter_unknown == 1


# ---------------------------------------------------------------------------
# 3. Empty and all-NaT typed temporal columns
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("series", [
    pd.Series([], dtype="datetime64[ns]"),
    pd.Series([pd.NaT], dtype="datetime64[ns]"),
    pd.Series([], dtype="datetime64[us]"),
])
def test_empty_and_all_nat_naive_datetime64_validates_strictly(series):
    frame = pd.DataFrame({"ts": series})
    # Matching naive datetime predicate succeeds.
    ok = calculate(MeasurementSpec.model_validate({
        "table": "T", "method": "filtered_count",
        "filters": [pred("ts", "ge", "datetime", "2024-01-01T00:00:00")],
    }), frame)
    assert ok.value == "0" and ok.filter_unknown == len(series)

    # Mismatched kinds (date, text, integer) fail closed even on 0 rows / all-NaT.
    for bad_pred in (
        pred("ts", "eq", "date", "2024-01-01"),
        pred("ts", "eq", "text", "2024-01-01"),
        pred("ts", "eq", "integer", "1"),
    ):
        with pytest.raises(MeasurementError, match="requires datetime operands"):
            calculate(MeasurementSpec.model_validate({"table": "T", "method": "filtered_count", "filters": [bad_pred]}), frame)

    # Mismatched timezone awareness (tz-aware operand on naive column) fails closed.
    with pytest.raises(MeasurementError, match="timezone-naive"):
        calculate(MeasurementSpec.model_validate({
            "table": "T", "method": "filtered_count",
            "filters": [pred("ts", "ge", "datetime", "2024-01-01T00:00:00Z")],
        }), frame)


@pytest.mark.parametrize("series", [
    pd.Series([], dtype="datetime64[ns, UTC]"),
    pd.Series([pd.NaT], dtype="datetime64[us, America/New_York]"),
])
def test_empty_and_all_nat_tz_aware_datetime64_validates_strictly(series):
    frame = pd.DataFrame({"ts": series})
    ok = calculate(MeasurementSpec.model_validate({
        "table": "T", "method": "filtered_count",
        "filters": [pred("ts", "ge", "datetime", "2024-01-01T00:00:00+02:00")],
    }), frame)
    assert ok.value == "0" and ok.filter_unknown == len(series)

    with pytest.raises(MeasurementError, match="timezone-aware"):
        calculate(MeasurementSpec.model_validate({
            "table": "T", "method": "filtered_count",
            "filters": [pred("ts", "ge", "datetime", "2024-01-01T00:00:00")],
        }), frame)


@pytest.mark.parametrize("series", [
    pd.Series([], dtype="timedelta64[ns]"),
    pd.Series([pd.Timedelta(days=1)], dtype="timedelta64[ns]"),
    pd.Series([], dtype="period[D]"),
    pd.Series(pd.period_range("2024-01", periods=2, freq="M")),
])
def test_unsupported_temporal_dtypes_reject_value_predicates_but_allow_missingness(series):
    frame = pd.DataFrame({"span": series})
    assert calculate(MeasurementSpec.model_validate({
        "table": "T", "method": "filtered_count",
        "filters": [pred("span", "is_missing")],
    }), frame).defined

    with pytest.raises(MeasurementError, match="does not support"):
        calculate(MeasurementSpec.model_validate({
            "table": "T", "method": "filtered_count",
            "filters": [pred("span", "eq", "datetime", "2024-01-01T00:00:00")],
        }), frame)


# ---------------------------------------------------------------------------
# 4. Strict boundaries: no implicit string parsing, no tz guessing, mixed fail closed
# ---------------------------------------------------------------------------

def test_strict_type_and_timezone_boundaries_and_no_string_parsing():
    # CSV/text ISO date strings must NOT be implicitly parsed for date/datetime predicates.
    text_frame = pd.DataFrame({"d_str": pd.Series(["2024-01-15", "2024-06-20"], dtype="str")})
    for kind, val in (("date", "2024-01-15"), ("datetime", "2024-01-15T00:00:00")):
        with pytest.raises(MeasurementError, match="requires text operands"):
            calculate(MeasurementSpec.model_validate({
                "table": "T", "method": "filtered_count",
                "filters": [pred("d_str", "eq", kind, val)],
            }), text_frame)

    # date column rejects datetime predicate; datetime column rejects date predicate.
    date_frame = pd.DataFrame({"d": pd.Series([date(2024, 1, 15)], dtype=object)})
    with pytest.raises(MeasurementError, match="requires date operands"):
        calculate(MeasurementSpec.model_validate({
            "table": "T", "method": "filtered_count",
            "filters": [pred("d", "eq", "datetime", "2024-01-15T00:00:00")],
        }), date_frame)

    dt_frame = pd.DataFrame({"ts": pd.to_datetime(["2024-01-15T00:00:00"])})
    with pytest.raises(MeasurementError, match="requires datetime operands"):
        calculate(MeasurementSpec.model_validate({
            "table": "T", "method": "filtered_count",
            "filters": [pred("ts", "eq", "date", "2024-01-15")],
        }), dt_frame)

    # Object column with tz-aware datetime rejects naive predicate, and vice versa.
    aware_obj = pd.DataFrame({"ts": pd.Series([datetime(2024, 1, 15, 0, 0, tzinfo=timezone.utc)], dtype=object)})
    with pytest.raises(MeasurementError, match="timezone-aware"):
        calculate(MeasurementSpec.model_validate({
            "table": "T", "method": "filtered_count",
            "filters": [pred("ts", "eq", "datetime", "2024-01-15T00:00:00")],
        }), aware_obj)

    naive_obj = pd.DataFrame({"ts": pd.Series([datetime(2024, 1, 15, 0, 0)], dtype=object)})
    with pytest.raises(MeasurementError, match="timezone-naive"):
        calculate(MeasurementSpec.model_validate({
            "table": "T", "method": "filtered_count",
            "filters": [pred("ts", "eq", "datetime", "2024-01-15T00:00:00Z")],
        }), naive_obj)

    # Numeric measurement support remains False for temporal columns.
    assert not supports_numeric_measurement(dt_frame["ts"])
    assert not supports_numeric_measurement(date_frame["d"])


@pytest.mark.parametrize("values,predicate", [
    ([date(2024, 1, 1), datetime(2024, 1, 2, 0, 0)], pred("col", "ge", "date", "2024-01-01")),
    ([date(2024, 1, 1), datetime(2024, 1, 2, 0, 0)], pred("col", "ge", "datetime", "2024-01-01T00:00:00")),
    ([datetime(2024, 1, 1, 0, 0), datetime(2024, 1, 2, 0, 0, tzinfo=timezone.utc)], pred("col", "ge", "datetime", "2024-01-01T00:00:00")),
    ([datetime(2024, 1, 1, 0, 0), datetime(2024, 1, 2, 0, 0, tzinfo=timezone.utc)], pred("col", "ge", "datetime", "2024-01-01T00:00:00Z")),
    ([date(2024, 1, 1), "2024-01-02"], pred("col", "eq", "date", "2024-01-01")),
    ([datetime(2024, 1, 1, 0, 0), time(10, 0)], pred("col", "ge", "datetime", "2024-01-01T00:00:00")),
    ([datetime(2024, 1, 1, 0, 0), timedelta(days=1)], pred("col", "ge", "datetime", "2024-01-01T00:00:00")),
])
def test_mixed_temporal_columns_fail_closed_even_outside_filtered_cohort(values, predicate):
    frame = pd.DataFrame({"flag": [True, False], "col": pd.Series(values, dtype=object)})
    with pytest.raises(MeasurementError):
        calculate(MeasurementSpec.model_validate({
            "table": "T", "method": "filtered_count", "filters": [predicate],
        }), frame)

    # Full-frame event validation catches the offending row even when filters exclude it.
    with pytest.raises(MeasurementError):
        calculate(MeasurementSpec.model_validate({
            "table": "T", "method": "event_count",
            "filters": [pred("flag", "eq", "boolean", "true")],
            "event": predicate,
        }), frame)


# ---------------------------------------------------------------------------
# 5. Schema context & WP04 recovery / classification / publication compatibility
# ---------------------------------------------------------------------------

def test_column_operand_kind_and_schema_context_distinguish_temporal_kinds(tmp_path):
    wb = tmp_path / "events.xlsx"
    pd.DataFrame({
        "order_ts": pd.to_datetime(["2024-01-15", "2024-06-20"]),
        "amount": [10, 20],
    }).to_excel(wb, sheet_name="Orders", index=False)
    discovery, frames = load_file_discovery(wb)
    ctx_text = missions._schema_context(frames, {}, discovery)
    assert "order_ts (datetime)" in ctx_text

    assert column_operand_kind(pd.Series([date(2024, 1, 1), None], dtype=object)) == "date"
    assert column_operand_kind(pd.Series([], dtype="datetime64[ns]")) == "datetime"
    assert column_operand_kind(pd.Series([], dtype="datetime64[ns, UTC]")) == "datetime (tz-aware)"
    assert column_operand_kind(pd.Series([date(2024, 1, 1), datetime(2024, 1, 2, 0, 0)], dtype=object)) == "mixed-temporal"
    assert column_operand_kind(pd.Series([datetime(2024, 1, 1), datetime(2024, 1, 2, tzinfo=timezone.utc)], dtype=object)) == "mixed-temporal"
    assert column_operand_kind(pd.Series([], dtype="timedelta64[ns]")) == "temporal"
    assert column_operand_kind(pd.Series([], dtype="period[D]")) == "temporal"


async def test_wp04a_lossless_recovery_and_wp04b_classification_with_temporal_predicates():
    secret_ts = "2024-07-04T11:22:33"
    orders = pd.DataFrame({
        "id": [1, 2],
        "order_ts": pd.to_datetime(["2024-01-15T00:00:00", secret_ts]),
    })
    items = pd.DataFrame({
        "id": [1, 1, 2],
        "paid": [10, 20, 50],
        "delivered": pd.to_datetime(["2024-01-20T00:00:00", None, "2024-07-10T00:00:00"]),
    })
    frames = {"Orders": orders, "Items": items}
    join = JoinInstruction(
        left_sheet="Orders", right_sheet="Items", on_column="id", join_type="inner",
        expected_cardinality="one_to_many", result_name="OrderItems",
        purpose="Associate items with order timestamps.", output_grain="right_row", preserve="all_right",
    )
    deps = missions._execution_context({k: v.copy() for k, v in frames.items()}, LocalExecBackend())
    for name, df in frames.items():
        deps.evidence.source_fingerprints[name] = frame_digest(df)
        deps.evidence.populations[name] = Population.loaded("csv", len(df))
    batch = run_join_plan(frames, [join])
    deps.evidence.join_audits.update(batch.audits)
    deps.evidence.source_fingerprints.update(batch.fingerprints)
    deps.dfs["OrderItems"] = frames["OrderItems"].copy()
    deps.bind_measurements(frames, deps.evidence)
    ctx = SimpleNamespace(deps=deps, frames=frames)

    # Invalid temporal contract on joined table returns clear diagnostic without blocking subsequent valid measurement.
    bad = json.loads(await agents.measure_table(ctx, "OrderItems", measurement={
        "method": "event_rate",
        "filters": {"column": "order_ts", "op": "ge", "operands": {"kind": "datetime", "value": "2024-01-01T00:00:00"}},
        "event": {"column": "delivered", "op": "le", "operands": {"kind": "datetime", "value": "2024-02-01T00:00:00"}},
    }))
    assert bad["status"] == "invalid" and bad["reason"]
    fixed = json.loads(await agents.measure_table(ctx, "OrderItems", measurement={
        "method": "event_rate",
        "population": "joined_rows",
        "denominator_policy": "known",
        "filters": [pred("order_ts", "ge", "datetime", "2024-01-01T00:00:00")],
        "event": pred("delivered", "le", "datetime", "2024-02-01T00:00:00"),
    }))
    assert fixed["status"] == "computed" and fixed["claim"]["result"]["value"] == "50"
    assert not check_claims(report_for(fixed["claim"]), ctx.deps.evidence, ctx.frames)

    # Runtime mismatch on a temporal measurement (date operand on datetime64 column)
    # -> status="failed", non-blocking, value-free diagnostic.
    req_ctx = context(orders, "Orders")
    mismatch = json.loads(await agents.measure_table(req_ctx, "Orders", measurement={
        "method": "filtered_count",
        "filters": [pred("order_ts", "ge", "date", "2024-01-01")],
    }))
    assert mismatch["status"] == "failed"
    assert "order_ts" in mismatch["reason"] and "datetime" in mismatch["reason"] and "date" in mismatch["reason"]
    assert secret_ts not in mismatch["reason"]
    assert immutable_blocker(req_ctx.deps.evidence, req_ctx.frames) is None

    # Invalid operand kind tag must NOT leak the supplied tag string through _validation_summary.
    secret_tag = "SECRET_KIND_TAG_42"
    bad_kind = json.loads(await agents.measure_table(req_ctx, "Orders", measurement={
        "method": "filtered_count",
        "filters": [{"column": "order_ts", "op": "eq", "operands": [{"kind": secret_tag, "value": "x"}]}],
    }))
    assert bad_kind["status"] == "invalid"
    assert secret_tag not in bad_kind["reason"]
    assert "'date'" in bad_kind["reason"] and "'datetime'" in bad_kind["reason"]

    # Invalid ISO date returns non-blocking diagnostic without triggering immutable_blocker.
    unrepairable = json.loads(await agents.measure_table(ctx, "Orders", measurement={
        "method": "filtered_count",
        "filters": [{"column": "order_ts", "op": "ge", "operands": [{"kind": "date", "value": "2024-02-30"}]}],
    }))
    assert unrepairable["status"] == "invalid" and unrepairable["reason"]
    assert immutable_blocker(ctx.deps.evidence, ctx.frames) is None


async def test_transient_failed_temporal_measurement_does_not_block_and_critic_can_request_retry(tmp_path, runtime, monkeypatch):
    """A transient failed temporal measurement does not hard-block; Critic can still request a retry to answer Q1."""
    wb = tmp_path / "retry_temporal.xlsx"
    pd.DataFrame({
        "order_ts": pd.to_datetime(["2024-01-15", "2024-07-05"]),
        "amount": [10, 40],
    }).to_excel(wb, sheet_name="Sales", index=False)

    real_calculate = agents.calculate
    calls = {"count": 0}

    def flaky_calculate(spec, frame, audit=None):
        if spec.filters and spec.filters[0].column == "order_ts":
            calls["count"] += 1
            if calls["count"] == 1:
                raise ValueError("Transient temporal failure.")
        return real_calculate(spec, frame, audit)

    monkeypatch.setattr(agents, "calculate", flaky_calculate)
    runtime.single.return_value.output.primary_questions = ["What are second-half sales?"]

    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        res = await measure(ctx, "sum", table="Sales", column="amount",
                            filters=[pred("order_ts", "ge", "datetime", "2024-07-01T00:00:00")])
        if res["status"] == "computed":
            ref = res["report_refs"][0]
        else:
            key = next(k for k, rec in deps.evidence.records.items()
                       if rec.source == "profiler" and rec.spec and rec.spec.method == "row_count")
            from lib.report_compiler import evidence_ref
            ref = evidence_ref(key)
        return SimpleNamespace(output=draft_for(ref, "Second-half sales"))

    approved = runtime.critic.return_value.output
    critic_calls = 0

    def critic(prompt):
        nonlocal critic_calls
        critic_calls += 1
        payload = json.loads(prompt)
        if critic_calls == 1:
            assert len(payload["measurement_audit"]["failed_or_undefined"]) == 1
            return SimpleNamespace(output=approved.model_copy(update={"approved": False, "score": 0.25}))
        return SimpleNamespace(output=approved)

    runtime.analyst.side_effect = analyst
    runtime.critic.side_effect = critic
    result = await missions.execute_analysis_mission(str(wb), target_sheet="Sales")
    assert runtime.analyst.await_count == 2
    assert result["validation_status"] == "scoped_checks_passed", result["reason"]
    assert result["presentation_status"] == "generated", result["reason"]
    assert "40 source column units" in result["narrative"]


async def test_temporal_filtered_claims_publish_end_to_end_with_obligations_and_chart(tmp_path, runtime):
    wb = tmp_path / "temporal_sales.xlsx"
    pd.DataFrame({
        "order_ts": pd.to_datetime(["2024-01-15", "2024-03-10", "2024-07-05", "2024-11-20", None]),
        "amount": [Decimal("10"), Decimal("20"), Decimal("40"), Decimal("60"), Decimal("5")],
    }).to_excel(wb, sheet_name="Sales", index=False)

    runtime.single.return_value.output.primary_questions = ["Compare first-half and second-half sales totals."]
    runtime.auto_obligations = False

    async def analyst(prompt, *, deps):
        assert "order_ts (datetime)" in prompt
        ctx = SimpleNamespace(deps=deps)
        h1 = await measure(ctx, "sum", table="Sales", column="amount",
                           filters=[pred("order_ts", "lt", "datetime", "2024-07-01T00:00:00")])
        h2 = await measure(ctx, "sum", table="Sales", column="amount",
                           filters=[pred("order_ts", "ge", "datetime", "2024-07-01T00:00:00")])
        assert h1["status"] == "computed" and h1["result"]["value"] == "30" and h1["result"]["filter_unknown"] == 1
        assert h2["status"] == "computed" and h2["result"]["value"] == "100" and h2["result"]["filter_unknown"] == 1
        r1, r2 = h1["report_refs"][0], h2["report_refs"][0]
        obs = obligations_for_prompt(prompt, [r1, r2])
        draft = AnalystDraft(
            selected_evidence=[r1, r2],
            obligations=obs,
            unsupported_claims=[],
            material_limitations=["One row lacks an order timestamp and is excluded from both periods."],
            validation_notes=["Verified half-year sales totals with datetime filters."],
            hypothesis_validation=f"Second-half sales exceed first-half sales: [[{r2}]] versus [[{r1}]].",
            final_report_markdown=f"First-half sales total [[{r1}]]. Second-half sales total [[{r2}]].",
            charts=[DraftChart(chart_type="bar", evidence_refs=[r1, r2])],
        )
        return SimpleNamespace(output=draft)

    runtime.analyst.side_effect = analyst
    result = await missions.execute_analysis_mission(str(wb), target_sheet="Sales")
    assert result["validation_status"] == "scoped_checks_passed", result["reason"]
    assert result["critic_decision"] == "approved"
    assert result["presentation_status"] == "generated", result["reason"]
    assert "30 source column units" in result["narrative"]
    assert "100 source column units" in result["narrative"]


async def test_function_model_tool_schema_and_recomputation_detects_temporal_filter_tampering():
    frame = pd.DataFrame({
        "d": pd.Series([date(2024, 1, 15), date(2024, 6, 20), date(2024, 12, 1)], dtype=object),
        "profit": [10, 30, 50],
        "sales": [100, 100, 200],
    })
    ctx = context(frame, "Sales")
    calls = []

    def respond(messages, info):
        calls.append(len(messages))
        if len(calls) == 1:
            return ModelResponse(parts=[ToolCallPart("measure_table", {
                "table": "Sales",
                "measurement": {
                    "method": "ratio_of_sums",
                    "numerator_column": "profit",
                    "denominator_column": "sales",
                    "missing_policy": "complete_pairs",
                    "ratio_scale": "percent",
                    "filters": [{"column": "d", "op": "ge", "operands": [{"kind": "date", "value": "2024-06-01"}]}],
                },
            })])
        tool, = info.output_tools
        ref = next(r for k, rec in ctx.deps.evidence.records.items()
                   for r in ([json.loads(messages[-1].parts[0].content)["report_refs"][0]] if rec.source == "measurement" else []))
        return ModelResponse(parts=[ToolCallPart(tool.name, draft_for(ref, "Margin").model_dump())])

    with agents.analyst_agent.override(model=FunctionModel(respond)):
        run = await agents.analyst_agent.run("Measure second-half margin.", deps=ctx.deps)

    compiled = compile_report(run.output, ctx.deps.evidence)
    assert not check_claims(compiled, ctx.deps.evidence, ctx.frames)
    # (30 + 50) / (100 + 200) * 100 = 8000 / 300 = 26.6666...
    assert compiled.claims[0].result.value.startswith("26.66666666666666")

    # Tampering with the temporal cutoff on the claim fails independent recomputation.
    tampered_data = compiled.claims[0].model_dump(mode="json")
    tampered_data["spec"]["filters"][0]["operands"][0]["value"] = "2024-01-01"
    compiled.claims[0] = type(compiled.claims[0]).model_validate(tampered_data)
    issues = check_claims(compiled, ctx.deps.evidence, ctx.frames)
    assert any("differs from the current verified scalar measurement" in i for i in issues)

