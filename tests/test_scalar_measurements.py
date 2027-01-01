"""Independent offline references for verified scalar statistics."""
from decimal import Decimal
import json
from types import SimpleNamespace

import pandas as pd
import pytest

import agents
import missions
from lib.frame_integrity import frame_digest
from lib.population import Population
from test_mission_reliability import corrupt_compiled, draft_for, runtime, sources, run_route
from lib.report_compiler import evidence_ref


def context(frame, name="Records"):
    deps = missions._execution_context({name: frame.copy()}, None)
    deps.evidence.source_fingerprints[name] = frame_digest(frame)
    deps.evidence.populations[name] = Population.loaded("sql", len(frame))
    deps.bind_measurements({name: frame}, deps.evidence)
    return SimpleNamespace(deps=deps, frames={name:frame})


async def measure(ctx, method, table="Records", required=True, **fields):
    data = await agents.measure_table(ctx, table, measurement={"method": method, **fields}, required=required)
    row = json.loads(data)
    if row["status"] == "computed":
        # Contract: spec and result live only inside the claim. Expose them for readable assertions.
        assert "spec" not in row and "result" not in row and row["claim"]["evidence_id"] == row["evidence_id"]
        row = {**row, "spec": row["claim"]["spec"], "result": row["claim"]["result"]}
    return row


async def test_exact_decimal_total_is_independent_of_exploration():
    values = [Decimal("9007199254740993.01"), Decimal("-0.02"), None]
    frame = pd.DataFrame({"amount": values})
    ctx = context(frame)
    ctx.deps.dfs["Records"]["amount"] = 0
    row = await measure(ctx, "sum", column="amount")
    assert row["status"] == "computed"
    assert row["result"]["value"] == "9007199254740992.99"
    assert row["result"]["valid"] == 2 and row["result"]["unknown"] == 1
    assert frame.amount.tolist() == values


async def test_known_event_denominator_differs_from_eligible_population():
    ctx = context(pd.DataFrame({"outcome": [True, None, False, True]}))
    event = {"column": "outcome", "op": "eq", "operands": [{"kind": "boolean", "value": "true"}]}
    row = await measure(ctx, "event_rate", event=event, denominator_policy="known")
    assert row["result"]["value"] == "66.66666666666666666666666666666667"
    assert (row["result"]["eligible"], row["result"]["numerator"], row["result"]["denominator"]) == (4, 2, 3)


def pred(column, op, kind=None, *values):
    return {"column": column, "op": op,
            "operands": [{"kind": kind, "value": value} for value in values]}


@pytest.mark.parametrize("method,data,expected", [
    ("sum", [2**63-1, 2**63-1], str(2*(2**63-1))),
    ("sum", [Decimal("1e-190"), Decimal("-2e-190")], "-0."+"0"*189+"1"),
    ("min", [2**60+1, 2**60+2], str(2**60+1)),
    ("max", [Decimal("-1.00000000000000000001"), Decimal("-1.00000000000000000002")], "-1.00000000000000000001"),
    ("median", [-10, 5, 0], "0"),
    ("median", [2**60, 2**60+1, 2**60+4, 2**60+8], str(2**60+2)+".5"),
    ("median", [Decimal("0.0001"), Decimal("0.0002")], "0.00015"),
    ("mean", [-2, -1], "-1.5"),
    ("mean", [1, 0, 0], "0."+"3"*34),
    ("sum", [1.0, 2], "3"),
    ("sum", [1e16, 1.0, -1e16], "1"),
])
async def test_numeric_references(method, data, expected):
    frame = pd.DataFrame({"reading": pd.Series([*data, None], dtype=object)})
    before = frame_digest(frame)
    row = await measure(context(frame), method, column="reading")
    assert row["result"]["value"] == expected
    assert row["result"]["valid"] == len(data) and row["result"]["unknown"] == 1
    assert row["result"]["unit"] == "source column units" and frame_digest(frame) == before
    if isinstance(data[0], float):
        assert row["result"]["precision"].startswith("binary floating")
    elif method == "mean" and data[0] == 1:
        assert row["result"]["precision"].startswith("rounded")
    else:
        assert row["result"]["precision"] == "exact"


@pytest.mark.parametrize("method,fields,expected", [
    ("row_count", {}, "5"), ("missing_count", {"column":"time"}, "1"),
    ("nonmissing_count", {"column":"time"}, "4"), ("missing_percent", {"column":"time"}, "20"),
    ("filtered_count", {}, "2"), ("sum", {"column":"time"}, "8"),
    ("mean", {"column":"time"}, "4"), ("event_count", {}, "1"), ("event_rate", {}, "100"),
])
async def test_logistics_filtered_statistics(method, fields, expected):
    frame = pd.DataFrame({"port":["01", "01", "1", None, "01"], "time":pd.array([2, 6, 7, 3, None], "Int64"),
                          "arrived":[True, None, False, None, False]})
    fields = fields.copy()
    filtered = method in {"filtered_count", "sum", "mean", "event_count", "event_rate"}
    if filtered:
        fields["filters"] = [pred("port", "eq", "text", "01"), pred("time", "ge", "integer", "2")]
    if method.startswith("event"):
        fields["event"] = pred("arrived", "eq", "boolean", "true")
    if method == "event_rate":
        fields["denominator_policy"] = "known"
    row = await measure(context(frame, "Shipments"), method, table="Shipments", **fields)
    result = row["result"]
    assert result["value"] == expected
    assert result["eligible"] == (2 if filtered else 5)
    if filtered:
        assert result["filter_unknown"] == 2
    if method.startswith("event"):
        assert (result["valid"], result["unknown"], result["numerator"]) == (1, 1, 1)


@pytest.mark.parametrize("op,kind,values,count", [
    ("eq", "integer", ["2"], 1), ("ne", "integer", ["2"], 2),
    ("lt", "integer", ["2"], 1), ("le", "integer", ["2"], 2),
    ("gt", "integer", ["2"], 1), ("ge", "integer", ["2"], 2),
    ("in", "integer", ["1","3"], 2), ("is_missing", None, [], 1), ("not_missing", None, [], 3),
])
async def test_retail_predicates(op, kind, values, count):
    ctx = context(pd.DataFrame({"units":pd.array([1,2,None,3], "Int64")}), "Retail")
    row = await measure(ctx, "filtered_count", table="Retail", filters=[pred("units", op, kind, *values)])
    assert row["result"]["value"] == str(count)


@pytest.mark.parametrize("opts,status", [
    ({"filters":[pred("id", "eq", "integer", "1")]}, "failed"),
    ({"filters":[pred("active", "eq", "integer", "1")]}, "failed"),
    ({"filters":[pred("money", "eq", "float", "0.1")]}, "failed"),
    ({"filters":[pred("missing", "not_missing")]}, "failed"),
    ({"filters":[pred("id", "lt", "text", "1")]}, "invalid"),
    ({"filters":[pred("id", "in", "text", *map(str, range(17)))]}, "invalid"),
    ({"filters":[pred("id", "contains", "text", "1")]}, "invalid"),
    ({"method":"event_rate", "event":pred("active", "eq", "boolean", "true")}, "invalid"),
    ({"method":"sum", "column":"id"}, "failed"),
    ({"method":"sum", "column":"money", "denominator_policy":"known"}, "invalid"),
    ({"method":"sum", "column":"amount"}, "failed"),
])
async def test_incompatible_and_ambiguous_requests(opts, status):
    ctx = context(pd.DataFrame({"id":["01"], "active":[True], "money":[Decimal("0.1")]}))
    row = await measure(ctx, **({"method":"row_count"} | opts))
    assert row["status"] == status and row["claim"] is None


@pytest.mark.parametrize("values", [[float("inf")], [Decimal("-Infinity")], [Decimal("1.5"), 1],
                                     [1.0, Decimal("2")], [True, False], [Decimal("1e513")]])
async def test_unsupported_numeric_inputs(values):
    row = await measure(context(pd.DataFrame({"v":pd.Series(values, dtype=object)})), "sum", column="v")
    assert row["status"] == "failed" and row["claim"] is None


@pytest.mark.parametrize("method", ["sum", "mean", "median", "min", "max"])
@pytest.mark.parametrize("values", [[], [None, None]])
async def test_undefined_numeric_measurements(method, values):
    row = await measure(context(pd.DataFrame({"v":values})), method, column="v")
    assert row["status"] == "undefined" and row["claim"] is None
    assert row["result"]["value"] is None and row["result"]["valid"] == 0


@pytest.mark.parametrize("policy,events,status,den,value", [
    ("all_eligible", [None, True], "undefined", 2, None),
    ("known", [None, None], "undefined", 0, None),
    ("all_eligible", [], "undefined", 0, None),
    ("all_eligible", [False,True], "computed", 2, "50"),
    ("known", [False,None], "computed", 1, "0"),
])
async def test_education_event_policies(policy, events, status, den, value):
    ctx = context(pd.DataFrame({"passed":pd.array(events, dtype="boolean")}), "Exams")
    row = await measure(ctx, "event_rate", table="Exams", event=pred("passed", "eq", "boolean", "true"),
                        denominator_policy=policy)
    assert row["status"] == status and row["result"]["denominator"] == den and row["result"]["value"] == value


def report_for(claim, charts=()):
    from schema import AnalystOutput
    return AnalystOutput(claims=[claim], final_report_markdown="Measurement [[1]].",
                         validation_notes=[], hypothesis_validation="Descriptive only.", charts=list(charts))


@pytest.mark.parametrize("fault", ["id", "attempt", "method", "filter", "denominator", "value", "population", "frame",
                                   "record_and_claim", "request_and_claim", "fingerprint", "python"])
async def test_verification_recomputes_complete_contract(fault):
    from dataclasses import replace
    from lib.validation import check_claims
    frame = pd.DataFrame({"score":[2**60+1, 2**60+3]})
    ctx = context(frame, "Scores")
    ledger = ctx.deps.evidence
    row = await measure(ctx, "mean", table="Scores", column="score")
    claim = row["claim"]
    record = ledger.records[row["evidence_id"]]
    if fault == "id":
        claim["evidence_id"] += "invented"
    elif fault == "attempt":
        ledger.records[row["evidence_id"]] = replace(record, attempt_id="another-attempt")
    elif fault == "method":
        claim["spec"]["method"] = "median"  # Same reference value.
    elif fault == "request_and_claim":
        claim["spec"]["method"] = "median"
        ledger.records[row["evidence_id"]] = replace(record, spec=record.spec.model_copy(update={"method":"median"}))
    elif fault == "filter":
        claim["spec"]["filters"] = [pred("score", "not_missing")]
    elif fault == "population":
        claim["spec"]["population"] = "joined_rows"
    elif fault == "denominator":
        claim["result"]["denominator"] = 2
    elif fault in {"value", "record_and_claim"}:
        claim["result"]["value"] = str(2**60+3)
        if fault == "record_and_claim":
            bad = record.result.model_copy(update={"value":claim["result"]["value"]})
            ledger.records[row["evidence_id"]] = replace(record, result=bad)
    elif fault == "fingerprint":
        ledger.records[row["evidence_id"]] = replace(record, fingerprint="historical")
    elif fault == "python":
        ledger.records[row["evidence_id"]] = replace(record, source="python")
    else:
        frame.iloc[0,0] -= 2
    assert check_claims(report_for(claim), ledger, ctx.frames, set())


async def test_only_faithful_chart_values_are_accepted():
    from schema import ChartSpec
    from lib.validation import check_claims, describe_claim
    from lib.measurements import MeasurementResult, ScalarClaim
    from schema import ChartDataPoint
    ctx = context(pd.DataFrame({"v":[Decimal("0.01"),Decimal("0.25")]}))
    for method, expected_issues in [("min", True), ("max", False)]:
        row = await measure(ctx, method, column="v")
        report = report_for(row["claim"])
        claim, = report.claims
        assert isinstance(claim, ScalarClaim) and isinstance(claim.result, MeasurementResult)
        assert claim.result.value is not None
        report.charts = [ChartSpec(title="Proposed", chart_type="bar",
                                   data_points=[ChartDataPoint(label=claim.label, value=float(claim.result.value))])]
        assert bool(check_claims(report, ctx.deps.evidence, ctx.frames, set())) == expected_issues
        assert claim.result.value in describe_claim(claim)


async def test_canonical_keys_are_distinct_and_reproducible():
    frame = pd.DataFrame({"id":["01","02"], "score":[1,2]})
    ctx = context(frame)
    p = pred("id","in","text","01","02")
    q = pred("score","not_missing")
    for filters in [[p,q], [q,pred("id","in","text","02","01","01")]]:
        await measure(ctx,"sum",column="score",filters=filters)
    assert len(ctx.deps.evidence.requested_measurements()) == 1
    await measure(ctx,"sum",column="score",filters=[q])
    await measure(ctx,"mean",column="score",filters=[q])
    for policy in ("known","all_eligible"):
        await measure(ctx,"event_rate",event=q,denominator_policy=policy)
    assert len(ctx.deps.evidence.requested_measurements()) == 5


@pytest.mark.parametrize("route", ["one", "multi", "sql"])
@pytest.mark.parametrize("tamper", [False, True])
async def test_mission_scalar_claim_publication(route, tamper, sources, runtime, monkeypatch):
    from pptx import Presentation
    async def analyst(prompt, *, deps):
        row = await measure(SimpleNamespace(deps=deps), "sum", table="Sales", column="amount",
                            filters=[pred("cost", "ge", "integer", "1")])
        assert row["status"] == "computed" and row["result"]["value"] == "7"
        with pytest.raises(TypeError):
            deps.evidence.records[row["evidence_id"]] = deps.evidence.records[row["evidence_id"]]
        return SimpleNamespace(output=draft_for(row["report_refs"][0], chart="bar"))

    if tamper:
        def change(report):
            claim = report.claims[0]
            report.claims[0] = claim.model_copy(update={"result": claim.result.model_copy(update={"eligible": 3})})
        corrupt_compiled(monkeypatch, change)
    runtime.analyst.side_effect = analyst
    result = await run_route(route, sources)
    assert result["critic_decision"] == ("unavailable" if tamper else "approved")
    if tamper:
        runtime.critic.assert_not_called()
        assert result["validation_status"] == "failed" and result["pptx_path"] is None
        runtime.presentation.assert_not_called()
    else:
        assert result["presentation_status"] == "generated", result["reason"]
        assert "7 source column units" in result["narrative"]
        reviewed = json.loads(runtime.critic.await_args.args[0])["cited_claims"][0]
        assert reviewed["value"] == "7"
        assert runtime.validate.call_args.args[0].review_payload()["report"]["claims"][0]["result"]["value"] == "7"
        deck = Presentation(result["pptx_path"])
        notes = " ".join(slide.notes_slide.notes_text_frame.text for slide in deck.slides if slide.has_notes_slide)
        assert "7 source column units" in notes and "2 eligible of 2 rows" in notes
        chart, = [s.chart for slide in deck.slides for s in slide.shapes if s.has_chart]
        assert chart.series[0].name == "Verified scalar measurements" and list(chart.series[0].values) == [7]


@pytest.mark.parametrize("required", [True, False])
@pytest.mark.parametrize("failure", ["undefined", "invalid", "absent_column", "failed"])
async def test_mandatory_check_survives_retry_but_optional_failure_is_scoped(required, failure, sources, runtime, monkeypatch):
    if failure == "failed":
        real_calculate = agents.calculate
        monkeypatch.setattr(
            agents, "calculate",
            lambda spec, frm, audit=None: (_ for _ in ()).throw(ValueError("Transient compute failure."))
            if spec.method == "mean" and spec.column == "cost" else real_calculate(spec, frm, audit),
        )
    seen = set()
    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        if not seen:
            if failure == "undefined":
                row = await measure(ctx,"mean",table="Sales",column="amount",required=required,
                                    filters=[pred("id","eq","integer","0")])
            elif failure == "invalid":
                row = await measure(ctx,"event_rate",table="Sales",required=required)
            elif failure == "absent_column":
                row = await measure(ctx,"mean",table="Sales",column="no_column",required=required)
            else:
                row = await measure(ctx,"mean",table="Sales",column="cost",required=required)
            assert row["status"] == ("failed" if failure == "absent_column" else failure)
        seen.add(deps.evidence.attempt_id)
        replacement = await measure(ctx, "mean", table="Sales",column="amount")
        return SimpleNamespace(output=draft_for(replacement["report_refs"][0]))
    runtime.analyst.side_effect = analyst
    result = await run_route("one", sources)
    if required:
        expected_attempts = 1 if failure in {"undefined", "invalid", "absent_column"} else 4
        assert len(seen) == expected_attempts and result["validation_status"] == "failed" and result["pptx_path"] is None
    else:
        assert len(seen) == 1 and result["presentation_status"] == "generated"


async def test_joined_fanout_and_source_totals():
    from lib.joins import JoinInstruction, run_join_plan
    frames = {"Invoices":pd.DataFrame({"id":[1,2], "fee":[30,60]}),
              "Payments":pd.DataFrame({"id":[1,1,2], "paid":[10,20,60]})}
    c = JoinInstruction(left_sheet="Invoices",right_sheet="Payments",on_column="id",join_type="inner",
                        expected_cardinality="one_to_many",result_name="Lines",purpose="Describe payments.",
                        output_grain="right_row",preserve="all_right")
    audit = run_join_plan(frames, [c]).audits["Lines"]
    ctx = context(frames["Invoices"], "Invoices")
    ctx.deps.evidence.join_audits["Lines"] = audit
    ctx.deps.evidence.source_fingerprints["Lines"] = frame_digest(frames["Lines"])
    ctx.deps.bind_measurements(frames, ctx.deps.evidence)
    duplicated = await measure(ctx, "sum",table="Lines",population="joined_rows",column="fee")
    assert duplicated["status"] == "failed" and "original table" in duplicated["reason"]
    assert (await measure(ctx,"sum",table="Invoices",column="fee"))["result"]["value"] == "90"
    assert (await measure(ctx,"sum",table="Lines",population="joined_rows",column="paid"))["result"]["value"] == "90"
    assert (await measure(ctx,"row_count",table="Lines",population="joined_rows"))["result"]["eligible"] == 3


async def test_sql_decimal_survives_review_and_powerpoint(tmp_path, runtime, monkeypatch):
    import sqlite3
    from sqlalchemy import create_engine
    from pptx import Presentation
    from service_layer import run_analysis_pipeline

    dbpath = tmp_path/"finance.sqlite"
    with sqlite3.connect(dbpath) as db:
        db.execute("CREATE TABLE Sales(amount DECIMAL_TEXT, cohort TEXT)")
        db.executemany("INSERT INTO Sales VALUES (?,?)", [("9007199254740993.01","01"),("-0.02","01"),("19.99","1")])
    monkeypatch.setitem(sqlite3.converters, "DECIMAL_TEXT", lambda raw: Decimal(raw.decode()))
    url = f"sqlite:///{dbpath}"
    engine = create_engine(url, connect_args={"detect_types":sqlite3.PARSE_DECLTYPES})
    monkeypatch.setattr(missions, "resolve_sql_connection", lambda _: (engine,None))
    strategy = runtime.multi.return_value.output
    strategy.analysis_mode = "separate"
    strategy.joins_to_execute = []
    async def analyst(prompt, *, deps):
        row = await measure(SimpleNamespace(deps=deps), "sum", table="Sales",column="amount",
                            filters=[pred("cohort","eq","text","01")])
        return SimpleNamespace(output=draft_for(row["report_refs"][0]))
    runtime.analyst.side_effect = analyst
    result = await run_analysis_pipeline(url, is_sql=True)
    assert result["presentation_status"] == "generated", result["reason"]
    payload = json.loads(runtime.critic.await_args.args[0])
    assert payload["cited_claims"][0]["value"] == "9007199254740992.99"
    assert runtime.validate.call_args.args[0].review_payload()["report"]["claims"][0]["result"]["value"] == "9007199254740992.99"
    deck = Presentation(result["pptx_path"])
    visible = " ".join(s.text for slide in deck.slides for s in slide.shapes if s.has_text_frame)
    notes = " ".join(slide.notes_slide.notes_text_frame.text for slide in deck.slides if slide.has_notes_slide)
    assert "9007199254740992.99 source column units" in notes
    assert "Decimal numeric statistics omitted" in visible and "precision" in visible


async def test_three_valued_filter_and_explicit_missing_event_in_sports():
    frame = pd.DataFrame({"team":["home","away",None,"home"], "period":pd.array([1,None,1,None],"Int64"),
                          "scored":[True,False,None,None]})
    filters = [pred("team","eq","text","home"),pred("period","eq","integer","1")]
    ctx = context(frame, "Matches")
    row = await measure(ctx, "event_rate", table="Matches", filters=filters,
                        event=pred("scored","is_missing"), denominator_policy="all_eligible")
    assert (row["result"]["eligible"], row["result"]["filter_unknown"]) == (1, 2)
    missing = await measure(ctx,"event_rate",table="Matches",event=pred("scored","is_missing"),denominator_policy="all_eligible")
    assert (missing["result"]["value"], missing["result"]["unknown"]) == ("50", 0)


async def test_canonical_specification_can_be_replayed_and_conflicts_rejected():
    ctx = context(pd.DataFrame({"quote":[Decimal("9007199254740993.00001"),Decimal("9007199254740993.00002")]}))
    row = await measure(ctx,"sum",column="quote",filters=[pred("quote","gt","decimal","9007199254740993.00001000")])
    assert row["result"]["value"] == "9007199254740993.00002"
    replay = json.loads(await agents.measure_table(ctx, "Records", measurement=row["spec"]))
    assert replay["claim"]["result"] == row["result"] and replay["claim"]["spec"] == row["spec"]
    assert replay["evidence_id"] != row["evidence_id"] and "spec" not in replay and "result" not in replay
    conflict = json.loads(await agents.measure_table(ctx, "Another", measurement=row["spec"]))
    assert conflict["status"] == "invalid" and conflict["claim"] is None


async def test_cross_attempt_evidence_and_tiny_scalar_fabrication():
    from lib.validation import check_claims
    frame = pd.DataFrame({"v":[Decimal("1e-120")]})
    current = context(frame)
    old = await measure(context(frame), "min", column="v")
    fresh = await measure(current, "min", column="v")
    ledger, frames = current.deps.evidence, current.frames
    assert check_claims(report_for(old["claim"]), ledger, frames, set())
    fresh["claim"]["result"]["value"] = "0"
    assert check_claims(report_for(fresh["claim"]), ledger, frames, set())


async def test_missing_count_shared_result_and_distinct_claim_contracts():
    from generated_modules.data_profiler import get_full_profile
    from lib.report_compiler import compile_report
    from lib.validation import check_claims
    from schema import AggregateClaim

    ctx = context(pd.DataFrame({"v": [1, None, 3]}))
    ledger, frames = ctx.deps.evidence, ctx.frames
    ledger.add_profiles({"Records": get_full_profile(frames["Records"])}, frames)

    legacy = json.loads(await agents.measure_table(ctx, "Records", "v"))
    typed = await measure(ctx, "missing_count", column="v")
    assert (legacy["numerator"], legacy["denominator"]) == (1, 3)

    records = {
        key: record for key, record in ledger.records.items()
        if record.spec is not None and record.spec.method == "missing_count"
    }
    assert len(records) == 3
    legacy_key = legacy["evidence_id"]
    typed_key = typed["evidence_id"]
    profiler_key, = [k for k, r in records.items() if r.source == "profiler"]
    assert set(records) == {profiler_key, typed_key, legacy_key}

    # All three paths agree on the underlying measurement.
    for record in records.values():
        assert record.spec == records[typed_key].spec
        assert record.result == records[typed_key].result
        assert record.result.value == "1"

    # Typed evidence accepts the matching scalar claim.
    for key in (profiler_key, typed_key):
        report = report_for(typed["claim"] | {"evidence_id": key})
        assert not check_claims(report, ledger, frames, set())

    # Legacy evidence must reject a scalar claim, even for identical data.
    forged = report_for(typed["claim"] | {"evidence_id": legacy_key})
    assert check_claims(forged, ledger, frames, set()) == [
        "Claim 1 differs from the current verified scalar measurement."
    ]

    # Both explicitly issued legacy presentations remain valid.
    assert len(legacy["report_refs"]) == 2
    for unit, value in (("count", 1), ("percent", 33.33)):
        ref = evidence_ref(legacy_key) + ":" + unit
        assert ref in legacy["report_refs"]
        report = compile_report(draft_for(ref), ledger)
        claim, = report.claims
        assert isinstance(claim, AggregateClaim)
        assert claim.evidence_id == legacy_key
        assert (claim.unit, claim.value) == (unit, value)
        assert (claim.numerator, claim.denominator) == (1, 3)
        assert not check_claims(report, ledger, frames, set())


@pytest.mark.parametrize("method,fields,value", [
    ("row_count", {}, "0"), ("missing_count", {"column":"q"}, "0"),
    ("missing_percent", {"column":"q"}, None), ("nonmissing_count", {"column":"q"}, "0"),
    ("event_count", {"event":pred("q","not_missing")}, "0"),
])
async def test_empty_counts_and_percentages(method, fields, value):
    row = await measure(context(pd.DataFrame({"q":[]})), method, **fields)
    assert row["result"]["value"] == value
    assert row["status"] == ("computed" if value is not None else "undefined")


def test_chart_input_cannot_round_a_wrong_integer_to_the_correct_one():
    from schema import ChartDataPoint
    with pytest.raises(ValueError):
        ChartDataPoint(label="quantity",value=10**16 + 1)


async def test_missing_provenance_and_stale_source_rejected_at_measurement_time():
    frame = pd.DataFrame({"v":[1,2]})
    ctx = context(frame)
    ctx.deps.bind_measurements({}, ctx.deps.evidence)
    assert (await measure(ctx,"sum",column="v"))["status"] == "failed"
    ctx.deps.bind_measurements(ctx.frames, ctx.deps.evidence)
    frame.loc[0,"v"] = 3
    assert (await measure(ctx,"sum",column="v"))["status"] == "failed"


async def test_empty_declared_string_column_rejects_numeric_comparison():
    ctx = context(pd.DataFrame({"code":pd.Series([], dtype="string")}))
    row = await measure(ctx,"filtered_count",filters=[pred("code","gt","integer","1")])
    assert row["status"] == "failed" and row["claim"] is None


async def test_scalar_comparison_rejects_multiple_operands_even_if_identical():
    ctx = context(pd.DataFrame({"code":["A"]}))
    row = await measure(ctx,"filtered_count",filters=[pred("code","eq","text","A","A")])
    assert row["status"] == "invalid"


@pytest.mark.parametrize("repair_attempt,policy", [(1, "known"), (2, "all_eligible")])
async def test_mission_recovers_missing_rate_policy(repair_attempt, policy, sources, runtime):
    attempts = []
    event = pred("amount", "gt", "integer", "2")
    filters = [pred("cost", "not_missing")]
    invalid_id = None
    correction_id = None

    async def analyst(prompt, *, deps):
        nonlocal invalid_id, correction_id
        ctx = SimpleNamespace(deps=deps)
        if deps.evidence.attempt_id not in attempts:
            attempts.append(deps.evidence.attempt_id)
        if invalid_id is None:
            bad = await measure(ctx, "event_rate", table="Sales", event=event, filters=filters)
            assert bad["status"] == "invalid" and bad["reason"] and bad["claim"] is None
            invalid_id = bad["evidence_id"]
        if len(attempts) >= repair_attempt:
            row = await measure(ctx, "event_rate", table="Sales", event=event, filters=filters,
                                denominator_policy=policy)
            correction_id = correction_id or row["evidence_id"]
            assert row["result"]["value"] == "50"
        else:
            row = await measure(ctx, "row_count", table="Sales", required=False)
        return SimpleNamespace(output=draft_for(row["report_refs"][0]))

    runtime.analyst.side_effect = analyst
    result = await run_route("one", sources)
    assert result["critic_decision"] == "approved"
    assert result["presentation_status"] == "generated", result["reason"]
    assert len(attempts) == repair_attempt
    reviewed = json.loads(runtime.critic.await_args.args[0])
    repair = reviewed["invalid_measurement_requests"][invalid_id]
    assert repair["corrected_by"] == correction_id
    assert repair["corrected_by"] == reviewed["cited_claims"][0]["evidence_id"]
    assert repair["corrected_spec"] == runtime.validate.call_args.args[0].review_payload()["report"]["claims"][0]["spec"]
    assert repair["corrected_spec"]["denominator_policy"] == policy
    assert reviewed["check_failures"] == []


@pytest.mark.parametrize("substitution", ["none", "method", "event", "filters", "optional", "earlier"])
async def test_invalid_mandatory_rate_needs_a_matching_later_request(substitution, sources, runtime):
    invalid_id = None
    event = pred("amount", "gt", "integer", "2")
    filters = [pred("cost", "not_missing")]

    async def analyst(prompt, *, deps):
        nonlocal invalid_id
        ctx = SimpleNamespace(deps=deps)
        if invalid_id is None:
            if substitution == "earlier":
                await measure(ctx, "event_rate", table="Sales", event=event, filters=filters,
                              denominator_policy="known")
            bad = await measure(ctx, "event_rate", table="Sales", event=event, filters=filters)
            invalid_id = bad["evidence_id"]
        if substitution == "method":
            row = await measure(ctx, "event_count", table="Sales", event=event, filters=filters)
        elif substitution in {"event", "filters", "optional"}:
            row = await measure(ctx, "event_rate", table="Sales", denominator_policy="known",
                                event=pred("cost", "gt", "integer", "2") if substitution == "event" else event,
                                filters=[] if substitution == "filters" else filters, required=substitution != "optional")
        else:
            row = await measure(ctx, "row_count", table="Sales")
        return SimpleNamespace(output=draft_for(row["report_refs"][0]))

    runtime.analyst.side_effect = analyst
    result = await run_route("one", sources)
    assert result["critic_decision"] == "unavailable" and result["validation_status"] == "failed"
    assert result["pptx_path"] is None and runtime.analyst.await_count == 4
    runtime.critic.assert_not_called()
    runtime.correction.assert_not_called()
    payload = runtime.validate.call_args.args[0].review_payload()
    assert payload["invalid_measurement_requests"][invalid_id]["corrected_by"] is None
    runtime.presentation.assert_not_called()


@pytest.mark.parametrize("retry", ["fresh", "optional", "other_policy", "stale", "invented"])
async def test_repaired_contract_stays_mandatory_after_critic_retry(retry, sources, runtime):
    first_attempt = None
    old_claim = None
    event = pred("amount", "gt", "integer", "2")

    async def analyst(prompt, *, deps):
        nonlocal first_attempt, old_claim
        ctx = SimpleNamespace(deps=deps)
        if first_attempt is None:
            first_attempt = deps.evidence.attempt_id
            await measure(ctx, "event_rate", table="Sales", event=event)
        initial = deps.evidence.attempt_id == first_attempt
        policy = "all_eligible" if not initial and retry == "other_policy" else "known"
        row = await measure(ctx, "event_rate", table="Sales", event=event, denominator_policy=policy,
                            required=initial or retry != "optional")
        claim = row["claim"]
        if initial:
            old_claim = claim
        elif retry == "stale":
            claim = old_claim
        elif retry == "invented":
            claim["evidence_id"] += "/invented"
        return SimpleNamespace(output=draft_for(evidence_ref(claim["evidence_id"])))

    approved = runtime.critic.return_value.output
    async def critic(prompt):
        payload = json.loads(prompt)
        return SimpleNamespace(output=approved.model_copy(update={"approved": payload["attempt"] != first_attempt}))

    runtime.critic.side_effect = critic
    runtime.analyst.side_effect = analyst
    result = await run_route("one", sources)
    # Deterministic replay preserves the validated 'known' contract into Attempt 2; adding 'other_policy'
    # alongside the replayed 'known' check still keeps 'known' freshly verified and audited.
    replayed_ok = retry in {"fresh", "other_policy"}
    assert result["critic_decision"] == ("approved" if replayed_ok else "unavailable")
    assert runtime.critic.await_count == (2 if replayed_ok else 1)
    first_review = json.loads(runtime.critic.await_args_list[0].args[0])
    assert first_review["check_failures"] == []
    last_review = runtime.validate.call_args.args[0].review_payload()
    assert last_review["invalid_measurement_requests"] == first_review["invalid_measurement_requests"]
    assert any(
        r["source"] == "measurement" and r["origin"] == "replay"
        and r["spec"] and r["spec"]["denominator_policy"] == "known"
        for r in last_review["evidence"].values()
    )
    if replayed_ok:
        assert result["presentation_status"] == "generated" and runtime.critic.await_count == 2
        if retry == "other_policy":
            # Without the replayed 'known' record in the ledger, check_claims still rejects substituting another policy.
            from lib.measurements import MeasurementSpec
            from lib.validation import check_claims
            ctx_direct = context(pd.DataFrame({"amount": [2, 5]}), "Sales")
            alt = await measure(ctx_direct, "event_rate", table="Sales", event=event, denominator_policy="all_eligible")
            required_known = MeasurementSpec.model_validate(
                runtime.validate.call_args_list[0].args[0].review_payload()["report"]["claims"][0]["spec"]
            ).model_dump_json()
            direct_issues = check_claims(report_for(alt["claim"]), ctx_direct.deps.evidence, ctx_direct.frames, {required_known})
            assert any(
                issue.startswith("Missing required measurement") and "known event outcomes" in issue
                for issue in direct_issues
            )
    else:
        assert result["validation_status"] == "failed" and result["pptx_path"] is None
        runtime.presentation.assert_not_called()


@pytest.mark.parametrize("kind,value,status", [("boolean", "true", "undefined"), ("integer", "1", "failed")])
async def test_correction_establishes_contract_even_when_result_is_unavailable(kind, value, status):
    from lib.validation import check_claims
    ctx = context(pd.DataFrame({"event": pd.array([None], dtype="boolean")}))
    event = pred("event", "eq", kind, value)
    bad = await measure(ctx, "event_rate", event=event)
    correction = await measure(ctx, "event_rate", event=event, denominator_policy="known")
    assert correction["status"] == status
    other = await measure(ctx, "row_count")
    issues = check_claims(report_for(other["claim"]), ctx.deps.evidence, ctx.frames, set())
    expected_prefix = "Required measurement is undefined" if status == "undefined" else "Required measurement failed"
    assert any(issue.startswith(expected_prefix) for issue in issues)
    assert ctx.deps.evidence.invalid_requests[bad["evidence_id"]].corrected_by == correction["evidence_id"]


async def test_repaired_rate_is_independently_recomputed_before_publication():
    from dataclasses import replace
    from lib.validation import check_claims

    ctx = context(pd.DataFrame({"v": [1, 2]}))
    event = pred("v", "eq", "integer", "1")
    await measure(ctx, "event_rate", event=event)
    row = await measure(ctx, "event_rate", event=event, denominator_policy="known")
    ledger = ctx.deps.evidence
    record = ledger.records[row["evidence_id"]]
    incorrect = record.result.model_copy(update={"value": "100", "numerator": 2})
    ledger.records[row["evidence_id"]] = replace(record, result=incorrect)
    row["claim"]["result"] = incorrect.model_dump(mode="json")
    issues = check_claims(report_for(row["claim"]), ledger, ctx.frames, set())
    assert "A required scalar measurement differs from its specification or source." in issues
    assert "Claim 1 differs from the current verified scalar measurement." in issues
