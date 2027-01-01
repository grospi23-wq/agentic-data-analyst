"""Scoped history, provenance and optional failures on synthetic data only."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import shutil
import sqlite3
import sys
from unittest.mock import AsyncMock, Mock

import pytest

import main
import missions
from lib.data_discovery_lib import load_file_discovery
from lib.mission_utils import completion_summary, mission_exit_code
from memory_manager import MemoryManager, MemorySourceConflict
from memory_schema import AnalystMemoryStore, QualityWarning, generate_schema_hash, mission_memory_key
from schema import CriticalFinding, CriticReport
from service_layer import run_analysis_pipeline
from test_mission_reliability import runtime, sources


def decision(*reasons, approved=True, subject="Coverage"):
    return CriticReport(approved=approved, presentation_approved=approved, score=.82, findings=[
        CriticalFinding(finding_type="missing_limitations", affected_insight=subject, reason=reason, severity="warn")
        for reason in reasons
    ])


def warning(reason, key="A", **kwargs):
    return QualityWarning(schema_hash=key, finding_type="missing_limitations", affected_column_or_insight="Coverage",
                          reason=reason, severity="warn", **kwargs)


def planner(runtime):
    return runtime.multi.await_args.args[0]


@pytest.mark.parametrize("route", ["multi", "sql"])
async def test_isolate_identical_copies_reuse_exact_snapshot_and_named_refresh(route, sources, runtime, tmp_path):
    sql = route == "sql"
    path = tmp_path / "fixture.sqlite" if sql else Path(sources[route])
    other = tmp_path / ("copy" + path.suffix)
    shutil.copyfile(path, other)
    family = "PRIVATE quarterly family"
    marker = "historical marker"
    runtime.critic.return_value.output = decision(marker)

    async def run(source, name, expected):
        result = await run_analysis_pipeline(str(source), is_sql=sql, refresh_family=name)
        assert result["analysis_status"] == "completed" and result["memory_status"] == "updated"
        prompt = planner(runtime)
        assert (marker in prompt) == expected
        assert family not in prompt and str(tmp_path) not in prompt
        assert marker not in runtime.critic.await_args.args[0]
        assert marker not in runtime.analyst.await_args.args[0]
        assert result["join_audits"]["Joined sales"].actual_rows == 2

    await run(path, None, False)
    await run(other, None, False)
    await run(path, None, True)
    await run(path, family, False)
    await run(other, family, True)
    await run(path, "another", False)
    with sqlite3.connect(runtime.memory) as db:
        counts = db.execute("SELECT schema_hash, total_runs FROM run_log").fetchall()
        assert sorted(n for _, n in counts) == [1, 1, 2, 2]
        assert all(k.startswith("v2:") and k not in planner(runtime) for k, _ in counts)
    assert family.encode() not in runtime.memory.read_bytes()


async def test_sql_alias_and_in_place_change(sources, runtime, tmp_path):
    path = tmp_path / "fixture.sqlite"
    alias = tmp_path / "link.db"
    alias.symlink_to(path)
    runtime.critic.return_value.output = decision("earlier scope")
    await missions.execute_sql_mission(sources["sql"])
    await missions.execute_sql_mission(f"sqlite:///{alias.as_uri()}?mode=ro&uri=true")
    assert "earlier scope" in planner(runtime)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE Sales SET amount = amount + 1")
    await missions.execute_sql_mission(str(path))
    assert "earlier scope" not in planner(runtime)


async def test_named_refresh_still_rechecks_join_contract(sources, runtime, tmp_path):
    runtime.critic.return_value.output = decision("prior marker")
    await missions.execute_sql_mission(sources["sql"], refresh_family="quarterly")
    with sqlite3.connect(tmp_path / "fixture.sqlite") as db:
        db.execute("INSERT INTO Regions VALUES (1, 'North')")
    result = await missions.execute_sql_mission(sources["sql"], refresh_family="quarterly")
    assert "prior marker" in planner(runtime)
    assert result["validation_status"] == "failed" and result["pptx_path"] is None
    runtime.critic.assert_awaited_once()
    with sqlite3.connect(runtime.memory) as db:
        assert db.execute("SELECT total_runs FROM run_log").fetchall() == [(1,)]


def test_refresh_respects_excel_selections_schema_and_source_kind(sources):
    def key(selection):
        discovery, _ = load_file_discovery(sources["multi"], population_overrides={"Sales": selection})
        return mission_memory_key(discovery.model_dump(), "workbook", {}, "same")

    assert key([(2, 2)]) != key([(3, 3)])
    raw = {"source_type": "sql", "sheets": {"Sales": {"columns": ["a", "b"]}}}
    key_a = mission_memory_key(raw, None, {}, "same")
    assert key_a != generate_schema_hash(raw)
    assert key_a != mission_memory_key(dict(raw, source_type="csv"), "workbook", {}, "same")
    assert key_a != mission_memory_key(raw, "same", {"Sales": "fp"}, None)
    raw["sheets"]["Sales"]["columns"].reverse()
    assert key_a == mission_memory_key(raw, "elsewhere", {}, "same")
    raw["sheets"]["Sales"]["columns"].append("c")
    assert key_a != mission_memory_key(raw, "elsewhere", {}, "same")
    assert mission_memory_key(raw, None, {}, None) is None


@pytest.mark.parametrize("bad", ["", " ", " tax", "tax ", 3, False, "A" * 129])
async def test_invalid_refresh_family_stops_before_planning(bad, sources, runtime):
    result = await run_analysis_pipeline(sources["sql"], is_sql=True, refresh_family=bad)
    assert result["preflight"] == "failed" and "refresh family" in result["reason"]
    assert not runtime.memory.exists()
    runtime.multi.assert_not_called()


async def test_nonfile_sql_requires_explicit_reuse(sources, runtime, monkeypatch):
    # Stand in for a remote driver with synthetic SQL frames. No remote connections.
    load = missions._load_sql_source
    monkeypatch.setattr(missions, "_load_sql_source", lambda *_: load(sources["sql"]))
    source = "postgresql://operator:SECRET@host/db"
    result = await missions.execute_sql_mission(source)
    assert result["memory_status"] == "unavailable" and "non-file" in completion_summary(result)
    assert not runtime.memory.exists() and "SECRET" not in planner(runtime)
    result = await missions.execute_sql_mission(source, refresh_family="monthly")
    assert result["memory_status"] == "updated"
    assert b"SECRET" not in runtime.memory.read_bytes() and "SECRET" not in completion_summary(result)


async def test_legacy_rows_never_reassigned_or_used_as_implicit_history(sources, runtime):
    discovery, _ = missions._load_sql_source(sources["sql"])
    legacy = generate_schema_hash(discovery.model_dump())
    async with MemoryManager(runtime.memory).session():
        pass
    stamp = "2025-01-01T00:00:00+00:00"
    with sqlite3.connect(runtime.memory) as db:
        db.execute("DROP TABLE quality_warnings_v2")  # simulate a pre-WP06B database
        db.execute("INSERT INTO quality_warnings VALUES (?,?,?,?,?,?,?,?)",
                   (legacy, "missing_limitations", "Unvalidated draft: X", "old history", "warn", 3, stamp, stamp))
        db.execute("INSERT INTO run_log VALUES (?,3,?)", (legacy, stamp))
        db.execute("INSERT INTO join_records VALUES (?, 'Sales', 'Regions', 'id', 'left', 'old result', 2,.8,?,?)",
                   (legacy, stamp, stamp))
        before = db.execute("SELECT * FROM quality_warnings").fetchall()
    for family in (None, legacy):
        result = await missions.execute_sql_mission(sources["sql"], refresh_family=family)
        assert result["memory_status"] == "updated"
        assert "old history" not in planner(runtime) and "old result" not in planner(runtime)
    async with MemoryManager(runtime.memory).session() as manager:
        store = await manager.load(legacy)
        assert store.total_runs == 3 and store.quality_warnings[0].provenance == "legacy"
        assert not store.successful_joins[0].eligible_for_storage(legacy)
    with sqlite3.connect(runtime.memory) as db:
        assert db.execute("SELECT * FROM quality_warnings").fetchall() == before


async def test_one_warning_per_final_review_and_provenance_is_independent_of_text(runtime, sources):
    async def run(report):
        runtime.critic.return_value.output = report
        result = await missions.execute_sql_mission(sources["sql"])
        assert result["memory_status"] == "updated"

    await run(decision("first", "first", "correction"))
    with sqlite3.connect(runtime.memory) as db:
        reason, count, stamp = db.execute("SELECT reason,times_seen,first_seen_at FROM quality_warnings_v2").fetchone()
        assert (reason, count) == ("correction", 1)
    await run(decision("updated", "updated"))
    await run(decision("draft", "draft", approved=False))
    await run(decision("literal", subject="Unvalidated draft: Coverage"))
    await run(decision(approved=False))
    assert "updated" in planner(runtime) and "correction" not in planner(runtime)
    assert '"provenance": "draft"' in planner(runtime)
    with sqlite3.connect(runtime.memory) as db:
        assert db.execute("SELECT total_runs FROM run_log").fetchall() == [(5,)]
        assert db.execute("SELECT first_seen_at FROM quality_warnings_v2 WHERE reason='updated'").fetchone() == (stamp,)
        assert set(db.execute("""SELECT affected_column_or_insight,provenance,reason,times_seen
                                FROM quality_warnings_v2""")) == {
            ("Coverage", "accepted", "updated", 2), ("Coverage", "draft", "draft", 1),
            ("Unvalidated draft: Coverage", "accepted", "literal", 1),
        }


async def test_cross_family_warning_rejected_before_writes(tmp_path):
    async with MemoryManager(tmp_path / "temp.db").session() as manager:
        with pytest.raises(ValueError, match="different memory family"):
            await manager.persist(await manager.load("A"), [], [warning("one"), warning("bad", "B")],
                                  critic_approved=True)
        for key in ("A", "B"):
            store = await manager.load(key)
            assert store.total_runs == 0 and not store.quality_warnings


async def test_persist_rolls_back_all_rows_after_failure(tmp_path):
    async with MemoryManager(tmp_path / "temp.db").session() as manager:
        store = await manager.load("A")
        await manager._require_conn().execute("""
            CREATE TRIGGER stop BEFORE INSERT ON run_log BEGIN SELECT RAISE(ABORT, 'failed'); END
        """)
        with pytest.raises(sqlite3.DatabaseError):
            await manager.persist(store, [], [warning("must rollback")], critic_approved=True)
        assert not (await manager.load("A")).quality_warnings
        await manager._require_conn().execute("DROP TRIGGER stop")
        await manager.persist(store, [], [warning("new")], critic_approved=True)
        assert (await manager.load("A")).quality_warnings[0].times_seen == 1


def test_planner_warnings_recent_bounded_and_escaped():
    now = datetime.now(timezone.utc)
    warnings = [warning(f"hint-{i}!\n" + "a" * 5000, last_seen_at=now - timedelta(days=i)) for i in range(25)]
    text = AnalystMemoryStore(schema_hash="A", total_runs=25, quality_warnings=warnings[::-1]).to_cdo_context_block()
    assert text.index("hint-0!") < text.index("hint-9!")
    assert "hint-10!" not in text and "hint-0!\n" not in text
    assert len(text) < 8000 and len(warnings[0].reason) > 5000


@pytest.mark.parametrize("damage", ["join", "warning", "log"])
async def test_bad_rows_are_preserved_healthy_hints_still_used(damage, runtime, sources):
    runtime.critic.return_value.output = decision("healthy")
    await missions.execute_sql_mission(sources["sql"])
    with sqlite3.connect(runtime.memory) as db:
        if damage == "join":
            db.execute("UPDATE join_records SET on_column = ?", (b"broken",))
        elif damage == "warning":
            db.execute("UPDATE quality_warnings_v2 SET times_seen=-1")
        else:
            db.execute("UPDATE run_log SET last_run_at='corrupt'")
    before = runtime.memory.read_bytes()
    result = await missions.execute_sql_mission(sources["sql"])
    assert result["analysis_status"] == "completed" and result["memory_status"] == "partial"
    assert "read-only" in completion_summary(result)
    assert "incomplete history" in planner(runtime)
    assert ("healthy" in planner(runtime)) == (damage != "warning")
    assert ("Reuse joins" in planner(runtime)) == (damage != "join")
    assert runtime.memory.read_bytes() == before
    assert runtime.critic.await_count == 2


@pytest.mark.parametrize("damage", [
    "invalid_file", "unrelated", "bad_schema", "directory", "absent_parent", "file_parent", "load",
])
async def test_unavailable_history_disclosed_no_writes_or_retries(damage, sources, runtime, monkeypatch):
    path = runtime.memory
    if damage == "invalid_file":
        path.write_bytes(b"private-marker: not a sqlite database")
    if damage == "unrelated":
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE Accounts (id INTEGER)")
    if damage == "bad_schema":
        with sqlite3.connect(path) as db:
            for table in ("quality_warnings", "join_records", "run_log"):
                db.execute(f"CREATE TABLE {table} (unrelated TEXT)")
    if damage == "directory":
        path.mkdir()
    if damage == "absent_parent":
        path = path / "missing" / "memory.db"
    if damage == "file_parent":
        path.write_text("source fixture")
        path = path / "memory.db"
    manager = MemoryManager(path)
    monkeypatch.setattr(missions, "MemoryManager", lambda: manager)
    if damage == "load":
        async with manager.session():
            pass
        monkeypatch.setattr(manager, "load", AsyncMock(side_effect=RuntimeError("private-marker")))
    before = path.read_bytes() if path.is_file() else None
    persist = AsyncMock()
    monkeypatch.setattr(manager, "persist", persist)
    result = await missions.execute_sql_mission(sources["sql"])
    assert result["memory_status"] == "unavailable" and manager._conn is None
    assert result["reason"] is None and mission_exit_code(result) == 0
    assert "without history" in completion_summary(result) and "History unavailable" in planner(runtime)
    assert "private-marker" not in str(result) + planner(runtime)
    if before is not None:
        assert path.read_bytes() == before
    persist.assert_not_called()
    runtime.multi.assert_awaited_once()
    runtime.critic.assert_awaited_once()


@pytest.mark.parametrize("stage", ["persist", "close"])
async def test_optional_write_or_close_error_keeps_outcome(stage, sources, runtime, monkeypatch):
    manager = MemoryManager(runtime.memory)
    monkeypatch.setattr(missions, "MemoryManager", lambda: manager)
    close = manager.close

    async def fail(*args, **kwargs):
        if stage == "close":
            await close()
        raise RuntimeError("private-marker")

    monkeypatch.setattr(manager, stage, fail)
    result = await missions.execute_sql_mission(sources["sql"])
    assert result["analysis_status"] == "completed" and result["reason"] is None
    assert result["memory_status"] == ("write_failed" if stage == "persist" else "updated")
    assert "failed" in completion_summary(result) and "private-marker" not in str(result)
    runtime.multi.assert_awaited_once()
    runtime.critic.assert_awaited_once()


async def test_conflicts_never_fall_back(sources, runtime, monkeypatch):
    monkeypatch.setattr(MemoryManager, "init", AsyncMock(side_effect=MemorySourceConflict("same file")))
    result = await missions.execute_sql_mission(sources["sql"])
    assert result["preflight"] == "failed" and result["reason"] == "same file"
    assert not result["memory_notices"]
    runtime.multi.assert_not_called()


async def test_memory_failure_cannot_bypass_critic(sources, runtime):
    runtime.memory.write_bytes(b"invalid")
    runtime.critic.return_value.output = decision("unvalidated", approved=False)
    result = await missions.execute_sql_mission(sources["sql"])
    assert result["analysis_status"] == "rejected" and result["memory_status"] == "unavailable"
    assert result["pptx_path"] is None and runtime.memory.read_bytes() == b"invalid"


async def test_cli_and_gui_disclose_fallback_and_forward_family(runtime, sources, monkeypatch, capsys):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    import gui
    monkeypatch.setattr(main.logfire, "configure", Mock())
    monkeypatch.setattr(sys, "argv", ["main.py", sources["sql"], "--refresh-family", "quarterly"])
    runtime.critic.return_value.output = decision("from CLI")
    assert await main.main() == 0
    updates = [item async for item in gui.run_analysis(None, sources["sql"], "", "quarterly", progress=Mock())]
    assert "from CLI" in planner(runtime) and updates[-1][-1]
    runtime.memory.write_bytes(b"unavailable")
    assert await main.main() == 0
    assert "without history" in capsys.readouterr().out
    updates = [item async for item in gui.run_analysis(None, sources["sql"], "", progress=Mock())]
    assert "without history" in updates[-1][0]
