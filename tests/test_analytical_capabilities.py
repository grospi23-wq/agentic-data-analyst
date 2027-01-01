"""Independent analytical references and publication regressions on synthetic data."""
from decimal import Decimal
from types import SimpleNamespace

import pandas as pd
import pytest

from pptx.shapes.autoshape import Shape
from pptx.shapes.graphfrm import GraphicFrame
from pydantic_ai import RunContext
from pydantic_ai.models.test import TestModel as OfflineModel
from pydantic_ai.usage import RunUsage

from agents import AnalystDeps
from lib.measurements import GroupedResult, Grouping, MeasurementResult, MeasurementSpec, calculate
from test_mission_reliability import draft_for, runtime, sources
from test_scalar_measurements import context, measure, pred, report_for


def run_context(deps: AnalystDeps) -> RunContext[AnalystDeps]:
    return RunContext(deps=deps, model=OfflineModel(), usage=RunUsage())


def present[T](value: T | None) -> T:
    assert value is not None
    return value


def stat(frame, method, **fields) -> MeasurementResult:
    result = calculate(MeasurementSpec.model_validate({"table": "Records", "method": method, **fields}), frame)
    assert isinstance(result, MeasurementResult)
    return result


def grouped_stat(frame, method, **fields) -> GroupedResult:
    result = calculate(MeasurementSpec.model_validate({"table": "Records", "method": method, **fields}), frame)
    assert isinstance(result, GroupedResult)
    return result


def test_retail_pareto_uses_all_groups_and_exact_totals():
    frame = pd.DataFrame({"store": ["A", "B", "B", "C", None],
                          "sales": list(map(Decimal, ["3.99", "3.00", "2.01", "1.00", "9.00"]))})
    result = grouped_stat(frame, "sum", column="sales",
                  grouping={"columns": ["store"], "missing": "exclude", "view": "pareto", "limit": 2})
    assert [present(r.key[0]).value for r in result.groups] == ["B", "A"]
    assert [r.measure.value for r in result.groups] == ["5.01", "3.99"]
    assert [present(r.share).value for r in result.groups] == ["50.1", "39.9"]
    assert present(result.groups[-1].cumulative).value == "90"
    assert (present(result.total).value, result.omitted_groups, result.missing_key_rows) == ("10", 1, 1)


def test_decimal_chart_can_publish_without_changing_exact_text():
    from lib.validation import check_claims
    from schema import ChartSpec
    import asyncio
    ctx = context(pd.DataFrame({"price": [Decimal("12.99")]}))
    row = asyncio.run(measure(ctx, "sum", column="price"))
    report = report_for(row["claim"])
    report.charts = [ChartSpec(chart_type="bar", title="Price",
                               claim_refs=[1])]
    assert not check_claims(report, ctx.deps.evidence, ctx.frames, set())


@pytest.mark.parametrize("method,expected", [
    ("variance_population", "1.25"), ("std_sample", "1.290994448735805628393088466594133"),
    ("q1", "1.75"), ("median", "2.5"), ("q3", "3.25"), ("iqr", "1.5"),
    ("variance_sample", "1.666666666666666666666666666666667"),
    ("std_population", "1.118033988749894848204586834365638"),
])
def test_education_statistics(method, expected):
    result = stat(pd.DataFrame({"score": pd.array([1, 2, None, 3, 4], dtype="Int64")}), method, column="score")
    assert (result.value, result.valid, result.unknown) == (expected, 4, 1)


def test_financial_correlation_preserves_subcent_differences():
    x = [Decimal("1000000000000000000." + str(i)) for i in (1, 2, 3, 4)]
    frame = pd.DataFrame({"quote": x, "index": pd.array([4, 3, None, 1], dtype="Int64")})
    result = stat(frame, "pearson", column="quote", second_column="index")
    assert (result.value, result.valid, result.unknown, result.precision) == ("-1", 3, 1, "exact")


def test_logistics_outlier_denominator_and_tukey_boundary():
    frame = pd.DataFrame({"days": pd.array([0, 0, 2, 4, 10, None], dtype="Int64")})
    assert stat(frame, "outlier_count", column="days").value == "0"  # Upper fence exactly ten.
    frame.loc[4, "days"] = 11
    result = stat(frame, "outlier_rate", column="days")
    assert (result.value, result.numerator, result.denominator, result.unknown) == ("20", 1, 5, 1)


@pytest.mark.parametrize("operation,expected,unit", [
    ("difference", "-25", "percentage points"), ("absolute_difference", "25", "percentage points"),
    ("relative_change", "-50", "percent change"), ("percentage_points", "-25", "percentage points"),
])
def test_sports_grouped_rates_and_comparisons(operation, expected, unit):
    frame = pd.DataFrame({"team": ["A"] * 3 + ["B"] * 4, "won": [True, False, None, True, False, False, False]})
    grouping = {"columns": ["team"], "missing": "include", "limit": 1,
                "comparison": {"operation": operation, "baseline": [{"kind": "text", "value": "A"}],
                               "target": [{"kind": "text", "value": "B"}]}}
    result = grouped_stat(frame, "event_rate", grouping=grouping, event=pred("won", "eq", "boolean", "true"),
                  denominator_policy="known")
    assert (present(result.comparison).value, result.comparison_unit) == (expected, unit)
    assert [(r.measure.eligible, r.measure.denominator) for r in result.comparison_groups] == [(3, 2), (4, 4)]
    assert result.groups[0].measure.unknown == 1 and result.omitted_groups == 1
    assert not grouped_stat(frame, "event_rate", grouping=grouping, event=pred("won", "eq", "boolean", "true"),
                    denominator_policy="all_eligible").defined


@pytest.mark.parametrize("method,expected", [("sum", "18014398509481988"), ("mean", "9007199254740994"),
                                              ("median", "9007199254740994")])
def test_grouped_large_integers(method, expected):
    frame = pd.DataFrame({"team": [None, None, "C"], "score": [2**53+1, 2**53+3, 4]})
    result = grouped_stat(frame, method, column="score", grouping={"columns": ["team"], "missing": "include"})
    assert result.groups[0].key == (None,) and result.groups[0].measure.value == expected


def test_frequency_ties_and_multicolumn_typed_keys():
    frame = pd.DataFrame({"a": pd.Series(["1", 1, "1", 1], dtype=object), "b": [True] * 4})
    fields = {"columns": ["a", "b"], "missing": "include"}
    result = grouped_stat(frame, "row_count", grouping=fields)
    assert result == grouped_stat(frame.iloc[::-1], "row_count", grouping=fields)
    assert [(present(r.key[0]).kind, r.rank, r.measure.value) for r in result.groups] == [
        ("integer", 1, "2"), ("text", 1, "2")]


def test_undefined_and_incompatible_comparisons():
    frame = pd.DataFrame({"a": ["A", "B"], "v": [0, 3]})
    grouping = {"columns": ["a"], "missing": "include", "comparison": {
        "operation": "relative_change", "baseline": [{"kind": "text", "value": "A"}],
        "target": [{"kind": "text", "value": "B"}]}}
    assert not grouped_stat(frame, "sum", column="v", grouping=grouping).defined
    with pytest.raises(ValueError, match="nonnegative additive"):
        grouped_stat(frame, "mean", column="v", grouping={**grouping, "view": "pareto"})
    frame.loc[0, "v"] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        grouped_stat(frame, "sum", column="v", grouping={**grouping, "view": "pareto"})


async def test_exploration_tool_precision_bounds_and_isolated_source():
    import json
    import agents
    from execution_backend import LocalExecBackend
    ctx = context(pd.DataFrame({"v": [Decimal("12.9900")]}))
    ctx.deps.executor = LocalExecBackend()
    original = ctx.deps.evidence.source_fingerprints.copy()
    code = "dfs['Records']['v'] = 999\n{'large': 2**70, 'prices': pd.DataFrame({'v': [__import__('decimal').Decimal('12.9900')]*20})}"
    output = json.loads(await agents.execute_python_analysis(run_context(ctx.deps), code, structured=True))
    result = output["exploration"]
    assert result["truncated"] and not result["unsupported"]
    items = dict(result["value"]["entries"])
    assert items["large"] == {"integer": str(2**70)}
    assert items["prices"]["rows"] == [[{"decimal": "12.9900"}]] * 8
    assert ctx.deps.evidence.source_fingerprints == original
    assert (await measure(ctx, "sum", column="v"))["result"]["value"] == "12.99"
    assert "12.9900" not in json.dumps(ctx.deps.evidence.catalog())
    assert output["evidence_id"] in ctx.deps.evidence.records


def test_exploration_marks_unsupported_truncation_and_total_size():
    import json
    from lib.exploration import bounded_result
    data = bounded_result([object(), [1] * 40, "x" * 1000, [[[[[11]]]]], float("inf")])
    assert data["unsupported"] and data["truncated"]
    assert len(data["value"][1]) == 12 and len(data["value"][2]) == 160
    wide = bounded_result(pd.DataFrame([["😀" * 160] * 7] * 9))
    assert wide["truncated"] and len(json.dumps(wide).encode()) <= 7168


@pytest.mark.parametrize("method,values", [
    ("std_sample", [1]), ("variance_sample", []), ("outlier_rate", [None]), ("q1", []),
])
def test_undefined_statistics_do_not_supply_values(method, values):
    result = stat(pd.DataFrame({"x": values}), method, column="x")
    assert result.value is None and result.limitation and result.precision == "undefined"


@pytest.mark.parametrize("values", [[1, Decimal("1.1")], [float("inf"), 1.0], [Decimal("sNaN"), Decimal("2")]])
def test_invalid_statistical_input_fails_closed(values):
    frame = pd.DataFrame({"x": pd.Series(values, dtype=object)})
    with pytest.raises((ValueError, ArithmeticError)):
        stat(frame, "variance_population", column="x")


def test_pearson_matches_independent_decimal_reference_and_undefined_cases():
    from decimal import localcontext
    frame = pd.DataFrame({"x": [1, 2, 3, 4], "y": [1, 3, 2, 6]})
    with localcontext() as ctx:
        ctx.prec = 80
        # Centered sums of squares are 5 and 14; centered cross product is 7.
        exact = Decimal(7) / Decimal(70).sqrt()
        ctx.prec = 34
        expected = str(+exact)
    result = stat(frame, "pearson", column="x", second_column="y")
    assert result.value == expected and result.precision == "rounded (34 significant digits)"
    for unsupported in (frame.assign(y=2), frame.iloc[:1]):
        assert not stat(unsupported, "pearson", column="x", second_column="y").defined


def test_chart_representation_rejects_range_significant_integer_loss_and_collapsed_gaps():
    from lib.evidence_charts import graphical_value, publication_chart
    from lib.measurements import ScalarClaim
    from schema import ChartSpec
    assert graphical_value(Decimal("0.1")) == 0.1 and graphical_value(Decimal("-12.99")) == -12.99
    for v in ("1e-320", "1e309", "9007199254740993", "NaN", "sNaN", "Infinity"):
        with pytest.raises(ValueError):
            graphical_value(Decimal(v))
    frame = pd.DataFrame({"segment": ["A", "B"], "v": [Decimal("1.000000000000001"), Decimal("1.000000000000002")]})
    spec = MeasurementSpec(table="Records", method="sum", column="v",
                           grouping=Grouping.model_validate({"columns": ["segment"], "missing": "include"}))
    claim = ScalarClaim(spec=spec, result=calculate(spec, frame), evidence_id="example")
    with pytest.raises(ValueError, match="separation"):
        publication_chart(ChartSpec(chart_type="bar", title="", claim_refs=[1]), [claim])


@pytest.mark.parametrize("chart,view,limit,series", [
    ("line", "rank", 7, "measure"), ("pie", "contribution", 1, "measure"),
    ("pie", "pareto", 7, "cumulative"), ("pie", "rank", 7, "measure"),
])
def test_inappropriate_group_charts_block_publication(chart, view, limit, series):
    from schema import ChartSpec
    from lib.evidence_charts import publication_chart
    from lib.measurements import ScalarClaim
    frame = pd.DataFrame({"sector": ["A", "B"], "sales": [1, 2]})
    spec = MeasurementSpec(table="Records", method="sum", column="sales",
                           grouping=Grouping.model_validate({"columns": ["sector"], "missing": "include", "view": view, "limit": limit}))
    claim = ScalarClaim(spec=spec, result=calculate(spec, frame), evidence_id="example")
    with pytest.raises(ValueError):
        publication_chart(ChartSpec(chart_type=chart, title="", claim_refs=[1], group_series=series), [claim])


@pytest.mark.parametrize("domain", ["sports", "logistics", "finance"])
async def test_domain_mission_publishes_checked_groups_and_editable_chart(domain, tmp_path, runtime, monkeypatch):
    from io import BytesIO
    from pptx.chart.plot import BarPlot, LinePlot, PiePlot
    from pptx.parts.chart import ChartPart
    import json
    import sqlite3
    from openpyxl import load_workbook
    from pptx import Presentation
    from sqlalchemy import create_engine
    import missions
    from service_layer import run_analysis_pipeline

    multi = runtime.multi.return_value.output
    plan = multi.per_sheet_plans[0]
    comparison = {"operation": "percentage_points", "baseline": [{"kind": "text", "value": "Home"}],
                  "target": [{"kind": "text", "value": "Away"}]}
    if domain == "sports":
        source = tmp_path / "fixtures.xlsx"
        table = "Matches"
        pd.DataFrame({"site": ["Home"]*3 + ["Away"]*3, "win": [1, 0, 0, 1, 1, 0]}).to_excel(
            source, sheet_name=table, index=False)
        fields = {"method": "event_rate", "event": pred("win", "eq", "integer", "1"), "denominator_policy": "known",
                  "grouping": {"columns": ["site"], "missing": "exclude", "comparison": comparison}}
        methodology = "Recorded fixtures describe this schedule only."
        interpretation = "Review the home schedule before changing training."
        expected_chart = [66.6666666666667, 33.3333333333333]
        exact_text = "33.33333333333333333333333333333333"
        categories = ["Away", "Home"]
        kind, series = "bar", "measure"
    elif domain == "logistics":
        source = tmp_path / "network.xlsx"
        with pd.ExcelWriter(source) as writer:
            pd.DataFrame({"id": [1, 2, 3], "loads": [4, 4, 2]}).to_excel(writer, sheet_name="Shipments", index=False)
            pd.DataFrame({"id": [1, 2, 3], "hub": ["North", "North", "South"]}).to_excel(
                writer, sheet_name="Depots", index=False)
        plan.sheet_name = "Shipments"
        table = "Routed loads"
        join = multi.joins_to_execute[0].model_copy(update={"left_sheet": "Shipments", "right_sheet": "Depots",
            "result_name": table, "expected_cardinality": "one_to_one", "purpose": "Attribute loads to recorded hubs."})
        multi.joins_to_execute = [join]
        fields = {"method": "sum", "column": "loads", "population": "joined_rows",
                  "grouping": {"columns": ["hub"], "missing": "exclude", "view": "pareto"}}
        methodology = "Loads cover matched shipment rows."
        interpretation = "Review staffing at the hub carrying the largest load."
        expected_chart, exact_text = [80, 100], "Total across all included groups: 10"
        categories = ["North", "South"]
        kind, series = "line", "cumulative"
    else:
        path = tmp_path / "fees.sqlite"
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE Fees(account TEXT, fee DECIMAL_TEXT)")
            db.executemany("INSERT INTO Fees VALUES (?,?)", [("Service", "12.99"), ("Other", "0.10")])
        monkeypatch.setitem(sqlite3.converters, "DECIMAL_TEXT", lambda raw: Decimal(raw.decode()))
        source = f"sqlite:///{path}"
        engine = create_engine(source, connect_args={"detect_types": sqlite3.PARSE_DECLTYPES})
        monkeypatch.setattr(missions, "resolve_sql_connection", lambda _: (engine, None))
        table = plan.sheet_name = "Fees"
        multi.analysis_mode = "separate"
        multi.joins_to_execute = []
        fields = {"method": "sum", "column": "fee",
                  "grouping": {"columns": ["account"], "missing": "include", "view": "contribution"}}
        methodology = "Fees cover the recorded accounts only."
        interpretation = "Reconcile the larger fee category first."
        expected_chart, exact_text = [12.99, 0.1], "12.99 source column units"
        categories = ["Service", "Other"]
        kind, series = "pie", "measure"

    async def analyst(prompt, *, deps):
        row = await measure(SimpleNamespace(deps=deps), table=table, **fields)
        assert row["status"] == "computed", row["reason"]
        report = draft_for(row["report_refs"][0], interpretation, chart=kind, series=series)
        report.material_limitations = [methodology]
        return SimpleNamespace(output=report)

    runtime.analyst.side_effect = analyst
    result = await run_analysis_pipeline(str(source), is_sql=domain == "finance")
    assert result["presentation_status"] == "generated", result["reason"]
    assert result["validation_status"] == "scoped_checks_passed" and result["critic_decision"] == "approved"
    assert exact_text in result["narrative"] and interpretation in result["narrative"]
    reviewed = json.loads(runtime.critic.await_args.args[0])
    assert reviewed["check_failures"] == []
    if domain == "sports":
        assert reviewed["cited_claims"][0]["comparison"]["value"] == exact_text
        assert runtime.validate.call_args.args[0].review_payload()["report"]["claims"][0]["result"]["comparison"]["value"] == exact_text
    if domain == "logistics":
        assert table in reviewed["join_audits"] and reviewed["report"]["join_limitations"]
    deck = Presentation(result["pptx_path"])
    visible_text = " ".join(s.text for slide in deck.slides for s in slide.shapes if isinstance(s, Shape) and s.has_text_frame)
    notes_text = " ".join(slide.notes_slide.notes_text_frame.text for slide in deck.slides if slide.has_notes_slide)
    assert exact_text in notes_text and methodology in visible_text and "15 significant digits" in notes_text
    chart, = [s.chart for slide in deck.slides for s in slide.shapes if isinstance(s, GraphicFrame) and s.has_chart]
    assert list(chart.series[0].values) == expected_chart
    plot = chart.plots[0]
    assert isinstance(plot, (BarPlot, LinePlot, PiePlot))
    assert [c.label for c in plot.categories] == categories
    part = chart.part
    assert isinstance(part, ChartPart)
    workbook = load_workbook(BytesIO(present(part.chart_workbook.xlsx_part).blob), read_only=True)
    try:
        assert list(present(workbook.active).values) == [(None, chart.series[0].name), *zip(categories, expected_chart)]
    finally:
        workbook.close()


@pytest.mark.parametrize("attack", ["key", "denominator", "number", "contract", "old", "fabricated", "source", "exploration"])
async def test_grouped_claim_cannot_bypass_recomputation(attack):
    from lib.validation import check_claims
    from execution_backend import LocalExecBackend
    import agents
    import json
    frame = pd.DataFrame({"v": [4, 6], "band": ["A", "B"]})
    ctx = context(frame)
    fields = {"column": "v", "grouping": {"columns": ["band"], "missing": "exclude", "view": "contribution"}}
    row = await measure(ctx, "sum", **fields)
    claim = row["claim"]
    group = claim["result"]["groups"][0]
    if attack == "key":
        group["key"][0]["value"] = "A"
    elif attack == "denominator":
        claim["result"]["total"]["value"] = "6"
    elif attack == "number":
        # Tamper with both the issued result and the reported value.
        from dataclasses import replace
        group["measure"]["value"] = "7"
        record = ctx.deps.evidence.records[row["evidence_id"]]
        ctx.deps.evidence.records[row["evidence_id"]] = replace(
            record, result=type(record.result).model_validate(claim["result"]))
    elif attack == "contract":
        claim["spec"]["grouping"]["missing"] = "include"
    elif attack == "old":
        claim["evidence_id"] = (await measure(context(frame), "sum", **fields))["evidence_id"]
    elif attack == "fabricated":
        claim["evidence_id"] += "/fake"
    elif attack == "exploration":
        ctx.deps.executor = LocalExecBackend()
        claim["evidence_id"] = json.loads(await agents.execute_python_analysis(run_context(ctx.deps), "{'value': 6}", structured=True))["evidence_id"]
    else:
        frame.loc[0, "band"] = "B"
    assert check_claims(report_for(claim), ctx.deps.evidence, ctx.frames, set())


async def test_missing_group_policy_is_repairable_but_optional_cannot_resolve_it():
    from lib.validation import check_claims
    ctx = context(pd.DataFrame({"g": ["A", None], "v": [2, 4]}))
    raw = {"columns": ["g"]}
    bad = await measure(ctx, "sum", column="v", grouping=raw)
    assert bad["status"] == "invalid" and len(bad["allowed_corrections"]) == 2
    corrected = {**raw, "missing": "include"}
    optional = await measure(ctx, "sum", column="v", grouping=corrected, required=False)
    assert check_claims(report_for(optional["claim"]), ctx.deps.evidence, ctx.frames, set())
    row = await measure(ctx, "sum", column="v", grouping=corrected)
    assert not check_claims(report_for(row["claim"]), ctx.deps.evidence, ctx.frames, set())
    repair = ctx.deps.evidence.invalid_requests[bad["evidence_id"]]
    assert repair.corrected_by == row["evidence_id"] and repair.corrected_spec.grouping.missing == "include"


def test_calendar_lines_use_chronological_order_and_preserve_typed_groups():
    from lib.evidence_charts import publication_chart
    from lib.measurements import ScalarClaim
    from schema import ChartSpec
    frame = pd.DataFrame({"period": pd.to_datetime(["2024-03-01", "2024-01-01", "2024-02-01"]),
                          "demand": [7, 8, 1]})
    spec = MeasurementSpec(table="Forecast inputs", method="sum", column="demand",
                           grouping=Grouping.model_validate({"columns": ["period"], "missing": "exclude"}))
    claim = ScalarClaim(spec=spec, result=calculate(spec, frame), evidence_id="test")
    chart = publication_chart(ChartSpec(title="", chart_type="line", claim_refs=[1]), [claim])
    assert [p.value for p in chart.data_points] == [8, 1, 7]
    assert [p.label for p in chart.data_points] == [
        "2024-01-01T00:00:00",
        "2024-02-01T00:00:00",
        "2024-03-01T00:00:00",
    ]
    assert all(row.key[0].kind == "datetime" for row in claim.result.groups)


def test_new_statistics_and_grouped_amounts_respect_join_fanout():
    from lib.joins import JoinInstruction, run_join_plan
    frames = {"Hours": pd.DataFrame({"id": [1, 2], "hours": [8, 4]}),
              "Checks": pd.DataFrame({"id": [1, 1, 2], "flag": [1, 0, 0]})}
    join = JoinInstruction(left_sheet="Hours", right_sheet="Checks", on_column="id", join_type="inner",
                           expected_cardinality="one_to_many", result_name="Visits", purpose="Inspect checks.",
                           output_grain="right_row", preserve="all_right")
    audit = run_join_plan(frames, [join]).audits["Visits"]
    for method, fields in (("variance_sample", {}), ("pearson", {"second_column": "flag"}),
                           ("sum", {"grouping": {"columns": ["id"], "missing": "include"}})):
        spec = MeasurementSpec.model_validate({"table": "Visits", "column": "hours", "population": "joined_rows",
                                               "method": method, **fields})
        with pytest.raises(ValueError, match="original table"):
            calculate(spec, frames["Visits"], audit)


async def test_critic_approval_cannot_publish_a_reassigned_group(sources, runtime, monkeypatch):
    from test_mission_reliability import corrupt_compiled, run_route
    async def analyst(prompt, *, deps):
        ctx = SimpleNamespace(deps=deps)
        row = await measure(ctx, "sum", table="Sales", column="amount",
                            grouping={"columns": ["id"], "missing": "include"})
        return SimpleNamespace(output=draft_for(row["report_refs"][0]))

    def reassign(report):
        claim = report.claims[0]
        data = claim.model_dump(mode="json")
        data["result"]["groups"][0]["key"][0]["value"] = "99"
        report.claims[0] = type(claim).model_validate(data)

    corrupt_compiled(monkeypatch, reassign)
    runtime.analyst.side_effect = analyst
    result = await run_route("one", sources)
    runtime.critic.assert_not_called()
    assert result["critic_decision"] == "unavailable" and result["validation_status"] == "failed"
    assert result["pptx_path"] is None
    runtime.presentation.assert_not_called()


def test_native_chart_cannot_redirect_values_to_the_wrong_workbook_cells(tmp_path):
    from pptx import Presentation
    from pptx_renderer import render_pptx, validate_rendered_pptx
    from schema import ChartDataPoint, ChartSpec, PresentationSpec, SlideContent
    chart = ChartSpec(chart_type="bar", title="Checked series",
                      data_points=[ChartDataPoint(label="A", value=1), ChartDataPoint(label="B", value=2)])
    spec = PresentationSpec(deck_title="Review", subtitle="Synthetic", critic_score=1, analysis_mode="separate",
                            slides=[SlideContent(slide_type="finding", title="Measurements", chart=chart)])
    path = render_pptx(spec, tmp_path / "test.pptx")
    deck = Presentation(str(path))
    native, = [s.chart for s in deck.slides[0].shapes if isinstance(s, GraphicFrame) and s.has_chart]
    native._chartSpace.xpath(".//c:val/c:numRef/c:f")[0].text = "Sheet1!$A$2:$A$3"
    deck.save(str(path))
    with pytest.raises(ValueError, match="workbook references"):
        validate_rendered_pptx(path, spec)


async def test_policy_and_singleton_repair_on_a_fresh_isolated_attempt(sources, runtime):
    import json
    import agents
    from test_mission_reliability import run_route
    first = invalid = None
    async def analyst(prompt, *, deps):
        nonlocal first, invalid
        ctx = SimpleNamespace(deps=deps)
        if first is None:
            first = deps.evidence.attempt_id
            bad = await measure(ctx, "event_rate", table="Sales", event=pred("amount", "not_missing"),
                                filters=pred("id", "not_missing"), grouping={"columns": "cost"})
            assert len(bad["allowed_corrections"]) == 4
            invalid = bad["evidence_id"]
            await agents.execute_python_analysis(run_context(ctx.deps), "dfs['Sales']['amount'] = 999\n{'note':'temporary'}", structured=True)
        if deps.evidence.attempt_id == first:
            row = await measure(ctx, "row_count", table="Sales", required=False)
        else:
            out = json.loads(await agents.execute_python_analysis(run_context(ctx.deps), "list(dfs['Sales']['amount'])", structured=True))
            assert out["exploration"]["value"] == [{"integer": "2"}, {"integer": "5"}]
            row = await measure(ctx, "event_rate", table="Sales", event=pred("amount", "not_missing"),
                                filters=[pred("id", "not_missing")], denominator_policy="known",
                                grouping={"columns": ["cost"], "missing": "exclude"})
        return SimpleNamespace(output=draft_for(row["report_refs"][0]))
    runtime.analyst.side_effect = analyst
    result = await run_route("one", sources)
    assert result["presentation_status"] == "generated" and runtime.critic.await_count == 1
    reviewed = json.loads(runtime.critic.await_args.args[0])
    resolution = reviewed["invalid_measurement_requests"][invalid]
    assert resolution["corrected_by"].startswith(reviewed["attempt"])
    assert resolution["corrected_by"] == reviewed["cited_claims"][0]["evidence_id"]
    assert resolution["corrected_spec"] == runtime.validate.call_args.args[0].review_payload()["report"]["claims"][0]["spec"]


def test_seeded_rounded_statistics_against_standard_library_references():
    from decimal import localcontext
    from fractions import Fraction
    from random import Random
    import statistics
    rng = Random(31871)
    for scale in ("1e-150", "1", "1e150"):
        for n in (2, 3, 8, 15):
            with localcontext() as ctx:
                ctx.prec = 100
                values = [Decimal(rng.randrange(-10000, 10000)) * Decimal(scale) for _ in range(n)]
                frame = pd.DataFrame({"v": values})
                rational = list(map(Fraction, values))
                cutoffs = statistics.quantiles(rational, method="inclusive")
                for method, exact in (("q1", cutoffs[0]), ("q3", cutoffs[2]), ("iqr", cutoffs[2]-cutoffs[0])):
                    assert Fraction(present(stat(frame, method, column="v").value)) == exact
                for divisor, reference in [("population", statistics.pvariance(rational)),
                                           ("sample", statistics.variance(rational))]:
                    variance = stat(frame, "variance_" + divisor, column="v")
                    std = stat(frame, "std_" + divisor, column="v")
                    assert variance.value is not None and std.value is not None
                    value = Decimal(reference.numerator) / Decimal(reference.denominator)
                    root = value.sqrt()
                    with localcontext() as rounded:
                        rounded.prec = 34
                        if variance.precision == "exact":
                            assert Fraction(variance.value) == reference
                        else:
                            assert Decimal(variance.value) == +value
                        if std.precision == "exact":
                            assert Fraction(std.value) ** 2 == reference
                        else:
                            assert Decimal(std.value) == +root


async def test_concurrent_structured_exploration_and_scalar_stdout_are_isolated():
    import asyncio
    from threading import Event
    from execution_backend import LocalExecBackend
    backend = LocalExecBackend(timeout_seconds=5)
    started, another = Event(), Event()
    structured = {"started": started, "another": another}
    legacy = {"started": started, "another": another}
    summary, printed = await asyncio.gather(
        backend.explore("started.set()\nassert another.wait(2)\nprint('private')\n{'summary': 42}", structured),
        backend.run("assert started.wait(2)\nanother.set()\nprint(19)", legacy))
    assert summary["value"]["entries"] == [["summary", {"integer": "42"}]] and printed == "19"


async def test_legacy_exploratory_scalar_preserves_large_integer():
    import agents
    import json
    from execution_backend import LocalExecBackend
    ctx = context(pd.DataFrame({"x": [1]}))
    ctx.deps.executor = LocalExecBackend()
    row = json.loads(await agents.execute_python_analysis(run_context(ctx.deps), "2**70 + 1"))
    assert row["exploratory_scalar"] is None and row["exploratory_number_text"] == str(2**70 + 1)


def test_additive_share_rules_also_apply_to_empty_string_column_labels():
    frame = pd.DataFrame({"group": ["A", "B"], "": [-1, 2]})
    with pytest.raises(ValueError, match="nonnegative"):
        grouped_stat(frame, "sum", column="", grouping={"columns": ["group"], "missing": "include", "view": "pareto"})


@pytest.mark.parametrize("malformed", ["absent", "undefined", "grouped"])
async def test_legacy_count_rejects_inconsistent_computed_evidence(malformed, monkeypatch):
    import json
    import agents
    from lib.validation import Evidence
    frame = pd.DataFrame({"category": ["A"], "amount": [1]})
    ctx = context(frame)
    spec = MeasurementSpec(table="Records", method="row_count")
    result = None
    if malformed == "undefined":
        result = stat(frame.iloc[:0], "mean", column="amount")
    elif malformed == "grouped":
        result = grouped_stat(frame, "row_count", grouping={"columns": ["category"], "missing": "include"})
    inconsistent = Evidence("measurement", "computed", table="Records", spec=spec, result=result)
    monkeypatch.setattr(agents, "_measure_scalar", lambda *args: inconsistent)
    response = json.loads(await agents.measure_table(run_context(ctx.deps), "Records"))
    issued = ctx.deps.evidence.records[response["evidence_id"]]
    assert response["status"] == issued.status == "failed"
    assert response["numerator"] is None and response["denominator"] is None
    assert spec.model_dump_json() in ctx.deps.evidence.requested_measurements()


def test_grouped_comparison_requires_a_contract_and_two_operands():
    from lib.measurements import ScalarClaim
    frame = pd.DataFrame({"team": ["A", "B"]})
    grouping = {"columns": ["team"], "missing": "include", "comparison": {
        "operation": "difference", "baseline": [{"kind": "text", "value": "A"}],
        "target": [{"kind": "text", "value": "B"}]}}
    result = grouped_stat(frame, "row_count", grouping=grouping)
    for contract, operands in [
        ({k: v for k, v in grouping.items() if k != "comparison"}, result.comparison_groups),
        (grouping, result.comparison_groups[:1]),
    ]:
        with pytest.raises(ValueError, match="comparison contract and both operands"):
            ScalarClaim.model_validate({"evidence_id": "invalid", "spec": {
                "table": "Records", "method": "row_count", "grouping": contract},
                "result": result.model_dump() | {"comparison_groups": operands}})


def test_malformed_cumulative_measure_is_a_reviewable_validation_failure():
    from lib.validation import Attempt
    from schema import ChartSpec
    frame = pd.DataFrame({"team": ["A", "B"]})
    grouping = {"columns": ["team"], "missing": "include", "view": "pareto"}
    result = grouped_stat(frame, "row_count", grouping=grouping).model_dump(mode="json")
    result["groups"][1]["measure"]["value"] = None
    report = report_for({"spec": {"table": "Records", "method": "row_count", "grouping": grouping},
                         "result": result, "evidence_id": "invalid"})
    report.charts = [ChartSpec(title="Pareto", chart_type="line", claim_refs=[1], group_series="cumulative")]
    assert Attempt(report=report).review_payload()["publication_charts"] == []
