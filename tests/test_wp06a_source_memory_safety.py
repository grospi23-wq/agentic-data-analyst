"""Offline source selection, file isolation and opt-in retention regressions."""

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

import agents
import memory_manager
import missions
import service_layer
from lib import path_utils
from lib.path_utils import resolve_file_path
from memory_manager import MemoryManager, MemorySourceConflict
from schema import SpecialistType
from test_mission_reliability import runtime


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ANALYST_MEMORY_DB", raising=False)
    monkeypatch.delenv("WSL_USER", raising=False)
    monkeypatch.setattr(path_utils, "PROJECT_ROOT", tmp_path / "project")
    monkeypatch.setattr(path_utils, "WSL_MOUNTS", tmp_path / "mnt")
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    return tmp_path


def database(path, amount=7):
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE sales (amount INTEGER)")
        conn.execute("INSERT INTO sales VALUES (?)", (amount,))
    conn.close()
    return path


@pytest.mark.parametrize("kind", [
    "bare", "relative_url", "absolute_url", "driver", "symlink", "hardlink",
    "uri", "relative_uri", "localhost", "uri_hardlink", "memory_symlink", "memory_hardlink",
])
async def test_sql_alias_stops_before_discovery_or_memory(workspace, runtime, monkeypatch, kind):
    source = workspace / "sales #?%.db" if kind == "uri" else workspace / "sales.db"
    if kind in {"memory_symlink", "memory_hardlink"}:
        database(source)
        if kind == "memory_symlink":
            runtime.memory.symlink_to(source)
        else:
            runtime.memory.hardlink_to(source)
    else:
        database(runtime.memory)
        if kind == "symlink":
            source.symlink_to(runtime.memory)
        elif kind in {"hardlink", "uri_hardlink", "uri"}:
            source.hardlink_to(runtime.memory)
        else:
            source = runtime.memory
    url = {
        "bare": source.name,
        "relative_url": f"sqlite:///{source.name}",
        "absolute_url": f"sqlite:///{source}",
        "driver": f"sqlite+pysqlite:///{source}?timeout=5",
        "symlink": str(source),
        "hardlink": f"sqlite:///{source}",
        "uri": f"sqlite:///{source.as_uri()}?uri=true&mode=ro",
        "relative_uri": f"sqlite:///file:{source.name}?uri=1&mode=rw",
        "localhost": f"sqlite:///file://localhost{source}?uri=TRUE",
        "uri_hardlink": f"sqlite+pysqlite:///file:{source}?mode=ro&uri=yes",
    }.get(kind, str(source))
    before = source.read_bytes()
    discover = Mock(side_effect=AssertionError("must reject before reading tables"))
    monkeypatch.setattr(missions, "load_sql_discovery", discover)
    result = await service_layer.run_analysis_pipeline(url, is_sql=True)
    assert result["preflight"] == "failed" and "same file" in result["reason"]
    assert result["analysis_status"] == "incomplete"
    assert runtime.memory.read_bytes() == before == source.read_bytes()
    discover.assert_not_called()
    runtime.multi.assert_not_called()


@pytest.mark.parametrize("suffix", ["-journal", "-wal", "-shm"])
@pytest.mark.parametrize("direction", ["source", "memory"])
async def test_sqlite_sidecar_names_are_reserved(workspace, runtime, suffix, direction):
    if direction == "source":
        source = workspace / "sales.db"
        runtime.memory.symlink_to(Path(str(source) + suffix))
    else:
        source = Path(str(runtime.memory) + suffix)
    database(source)
    before = source.read_bytes()
    result = await missions.execute_sql_mission(str(source))
    assert result["preflight"] == "failed" and "same file" in result["reason"]
    assert source.read_bytes() == before and not runtime.memory.exists()
    runtime.multi.assert_not_called()


async def test_file_mission_rejects_hard_link_before_loading(workspace, runtime):
    source = workspace / "sales.xlsx"
    source.write_bytes(b"preserve this source")
    runtime.memory.hardlink_to(source)
    result = await missions.execute_multi_sheet_mission(str(source))
    assert "same file" in result["reason"]
    assert source.read_bytes() == b"preserve this source"
    runtime.multi.assert_not_called()


async def test_recheck_identity_before_opening_memory(workspace):
    source = database(workspace / "sales.db")
    manager = MemoryManager()
    manager.protect_source(source, sqlite=True)
    before = source.read_bytes()
    (workspace / "analyst_memory.db").hardlink_to(source)
    with pytest.raises(MemorySourceConflict):
        await manager.init()
    assert source.read_bytes() == before


async def test_memory_location_is_pinned_and_explicit_path_wins(workspace, monkeypatch):
    default = MemoryManager()
    monkeypatch.setenv("ANALYST_MEMORY_DB", "custom.db")
    configured = MemoryManager()
    explicit = MemoryManager(workspace / "explicit.db")
    other = workspace / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    for manager, filename in zip((default, configured, explicit), ("analyst_memory.db", "custom.db", "explicit.db")):
        async with manager.session():
            assert (workspace / filename).is_file()
    assert not list(other.iterdir())


async def test_default_collision_and_override_in_real_route(workspace, monkeypatch):
    source = database(workspace / "analyst_memory.db")
    before = source.read_bytes()
    monkeypatch.setenv("EXECUTION_BACKEND", "local")
    monkeypatch.setattr(missions, "openrouter_provider", Mock())
    planner = AsyncMock(return_value=None)
    monkeypatch.setattr(missions, "_shared_phase2_strategy", planner)
    result = await missions.execute_sql_mission(str(source))
    assert "same file" in result["reason"]
    planner.assert_not_called()
    monkeypatch.setenv("ANALYST_MEMORY_DB", "separate.db")
    result = await missions.execute_sql_mission(str(source))
    assert result["preflight"] == "passed" and (workspace / "separate.db").is_file()
    planner.assert_awaited_once()
    assert source.read_bytes() == before


def test_literal_sqlite_path_and_encoded_uri_open_only_requested_database(workspace):
    other = database(workspace / "plan", 42)
    source = database(workspace / "plan?draft#%20.db")
    for value in (str(source), f"sqlite:///{source.as_uri()}?mode=ro&uri=true"):
        _, tables = missions._load_sql_source(value)
        assert tables["sales"].amount.tolist() == [7]
    assert set(workspace.iterdir()) == {source, other}


@pytest.mark.parametrize("url", [
    "missing.db", "sqlite:///missing.db", "sqlite:///file:missing.db?uri=true&mode=rwc",
    "sqlite:///file:missing%20path.db?uri=1",
])
async def test_missing_sqlite_is_never_created(workspace, runtime, url):
    result = await missions.execute_sql_mission(url)
    assert result["preflight"] == "failed" and not list(workspace.iterdir())
    runtime.multi.assert_not_called()


@pytest.mark.parametrize("url", [
    "sqlite://", "sqlite:///:memory:", "sqlite:///file::memory:?cache=shared&uri=true",
    "sqlite:///file:tempdb?mode=memory&cache=shared&uri=true",
])
def test_in_memory_urls_remain_non_files(workspace, url):
    discovery, _ = missions._load_sql_source(url)
    assert not discovery.sheets and not list(workspace.iterdir())


@pytest.mark.parametrize("query", [
    "mode=memory&mode=rw",              # SQLAlchemy renders a tuple
    "mode=memory%26mode%3Drw",          # becomes two fields in the driver URI
    "mode=memory%26%256dode%3Dro",      # SQLite decodes the second key
    "mode=memory%26mode=rwc",
    "mode=rw%26mode=memory",
    "mode=memory%26mode=memory",
    "extra=1%26mode=memory&mode=rw",
    "mode=memory%26mode%2500tail=rw",
])
async def test_ambiguous_sqlite_modes_fail_before_connect(workspace, runtime, monkeypatch, query):
    source = database(runtime.memory)
    before = source.read_bytes()
    url = f"sqlite+pysqlite:///{source.as_uri()}?uri=true&{query}"
    engine, _ = path_utils.resolve_sql_connection(url)
    connect = Mock(side_effect=AssertionError("must reject before SQLite opens the file"))
    monkeypatch.setattr(engine.dialect, "connect", connect)
    monkeypatch.setattr(missions, "resolve_sql_connection", lambda _: (engine, None))
    result = await missions.execute_sql_mission(url)
    assert result["preflight"] == "failed" and "SQLite" in result["reason"]
    connect.assert_not_called()
    runtime.multi.assert_not_called()
    assert source.read_bytes() == before


async def test_conflicting_create_mode_cannot_create_a_missing_source(workspace, runtime):
    url = "sqlite:///file:absent.db?uri=true&mode=memory%26mode=rwc"
    result = await missions.execute_sql_mission(url)
    assert result["preflight"] == "failed" and "mode" in result["reason"]
    assert not list(workspace.iterdir())


def write(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("id\n1\n")
    return path


@pytest.mark.parametrize("name", ["q[1].csv", "q?.csv", "q*.csv", " q1.csv"])
def test_fallback_only_matches_literal_filename(workspace, name):
    write(workspace / "nested/q1.csv")
    assert not resolve_file_path(name).exists()
    expected = write(workspace / "nested" / name)
    assert resolve_file_path(name) == expected


@pytest.mark.parametrize("location", ["data", "project", "project/data", "home/Documents",
                                      "mnt/c/Users/person/Downloads", "mnt/c/Users/person/Desktop",
                                      "mnt/c/Users/person/Documents"])
def test_unique_fallback_roots(workspace, location, monkeypatch):
    monkeypatch.setenv("WSL_USER", "person")
    expected = write(workspace / location / "Sales.csv")
    assert resolve_file_path("sales.csv") == expected


def test_wsl_drive_and_configured_user(workspace, monkeypatch):
    a = write(workspace / "mnt/c/Users/A/Desktop/sales.csv")
    b = write(workspace / "mnt/c/Users/B/Desktop/sales.csv")
    (workspace / "work").mkdir()
    monkeypatch.chdir(workspace / "work")
    assert not resolve_file_path("sales.csv").exists()
    assert resolve_file_path(r"C:\Users\A\Desktop\sales.csv") == a
    monkeypatch.setenv("WSL_USER", "B")
    assert resolve_file_path("sales.csv") == b
    assert resolve_file_path(r"C:\Users\A\Desktop\sales.csv") == a
    assert resolve_file_path("c:/Users/A/Desktop/sales.csv") == a


@pytest.mark.parametrize("cwd", [".", "mnt/c", "mnt/c/Users", "work"])
def test_no_implicit_windows_profile_search(workspace, monkeypatch, cwd):
    users = workspace / "mnt/c/Users"
    source = write(users / "Other/Downloads/private.csv")
    (workspace / "work").mkdir()
    monkeypatch.chdir(workspace / cwd)
    entries = path_utils._entries

    def check_folder(folder):
        assert folder != users and not folder.is_relative_to(users / "Other")
        yield from entries(folder)

    monkeypatch.setattr(path_utils, "_entries", check_folder)
    assert not resolve_file_path("private.csv").exists()
    monkeypatch.setenv("WSL_USER", "Selected")
    assert not resolve_file_path("private.csv").exists()
    assert resolve_file_path(str(source)) == source


@pytest.mark.parametrize("invalid", ["..", "../Other", r"..\Other", "/outside"])
def test_profile_setting_must_be_a_single_name(workspace, monkeypatch, invalid):
    monkeypatch.setenv("WSL_USER", invalid)
    users = workspace / "mnt/c/Users"
    without_profile = list(path_utils._search_dirs(users))
    monkeypatch.delenv("WSL_USER")
    assert without_profile == list(path_utils._search_dirs(users))


@pytest.mark.parametrize("folders", [("a", "b"), ("data", "home/Downloads"), ("data", "nested/archive")])
async def test_service_and_direct_missions_reject_ambiguous_basenames(workspace, folders, runtime):
    a, b = (write(workspace / folder / "file.csv") for folder in folders)
    for result in (await service_layer.run_analysis_pipeline("file.csv"),
                   await missions.execute_analysis_mission("file.csv"),
                   await missions.execute_sql_mission("file.csv")):
        assert "Ambiguous" in result["reason"] and result["preflight"] == "failed"
    assert resolve_file_path(str(a)) == a
    assert resolve_file_path(str(b.relative_to(workspace))) == b
    assert not resolve_file_path("./file.csv").exists()
    assert not resolve_file_path("missing/file.csv").exists()
    local = write(workspace / "file.csv")
    assert resolve_file_path("file.csv") == local


def test_one_physical_match_via_multiple_aliases(workspace):
    source = write(workspace / "data/sales.csv")
    home = workspace / "home/Downloads"
    home.mkdir(parents=True)
    (home / "SALES.csv").hardlink_to(source)
    assert resolve_file_path("sales.csv").samefile(source)


async def test_service_hands_off_exact_literal_path_once(workspace, monkeypatch):
    backslash = write(workspace / r"dir\sales.csv")
    nested = write(workspace / "dir/sales.csv")
    monkeypatch.setenv("EXECUTION_BACKEND", "local")
    monkeypatch.setattr(missions, "openrouter_provider", None)
    load = Mock(wraps=missions.load_file_discovery)
    monkeypatch.setattr(missions, "load_file_discovery", load)
    monkeypatch.setattr(missions, "resolve_file_path", Mock(side_effect=AssertionError("second lookup")))
    for source, expected in [(str(backslash), backslash), (str(nested), nested)]:
        result = await service_layer.run_analysis_pipeline(source)
        assert result["preflight"] == "passed"
        assert load.call_args.args[0] == expected


def test_application_prompts_are_independent_of_working_directory(workspace):
    write(workspace / "prompts/cdo_multi_sheet.txt")
    write(workspace / "prompts/autonomous_analyst.txt")
    write(workspace / "prompts/specialists/GENERAL.txt")
    assert len(agents.load_prompt("cdo_multi_sheet")) > 100
    assert len(agents.load_prompt("autonomous_analyst")) > 100
    assert len(missions._load_specialist_prompt(SpecialistType.GENERAL)) > 100


async def seed_joins(manager, timestamps):
    conn = manager._require_conn()
    await conn.executemany(
        "INSERT INTO join_records VALUES (?, 'L', 'R', ?, 'left', 'LR', 1, 0.8, ?, ?)",
        [(family, name, stamp, stamp) for family in ("A", "B") for name, stamp in timestamps.items()],
    )
    await conn.commit()


@pytest.mark.parametrize(("date", "days"), [
    ("2025-06-01", 1), ("2025-06-01", 30), ("2025-06-01", 400),
    ("2024-02-29", 365), ("2024-03-01", 365), ("2025-02-28", 365), ("2028-02-29", 1461),
])
async def test_prune_exact_elapsed_time_and_family(tmp_path, monkeypatch, date, days):
    instant = datetime.fromisoformat(date).replace(tzinfo=timezone.utc)
    cutoff = instant - timedelta(days=days)
    tick = timedelta(microseconds=1)

    class Frozen(datetime):
        @classmethod
        def now(cls, tz):
            return instant.astimezone(tz)

    monkeypatch.setattr(memory_manager, "datetime", Frozen)
    timestamps = {
        "old": (cutoff - tick).isoformat(),
        "old_offset": (cutoff - tick).astimezone(timezone(timedelta(hours=3))).isoformat(),
        "boundary": cutoff.isoformat(),
        "fresh": (cutoff + tick).isoformat(),
        "fresh_offset": (cutoff + tick).astimezone(timezone(timedelta(hours=-5))).isoformat(),
        "now": instant.isoformat(), "future": (instant + tick).isoformat(),
        "malformed": "0000-bad", "unknown_zone": "2001-01-01T00:00:00",
    }
    async with MemoryManager(tmp_path / "memory.db").session() as manager:
        await seed_joins(manager, timestamps)
        assert await manager.prune_stale_joins("A", days) == 2
        assert await manager.prune_stale_joins("A", days) == 0
    with sqlite3.connect(tmp_path / "memory.db") as conn:
        assert set(conn.execute("SELECT schema_hash, on_column FROM join_records")) == {
            (family, name) for family in ("A", "B") for name in timestamps
            if family == "B" or name not in ("old", "old_offset")
        }


@pytest.mark.parametrize("invalid", [-1, 0, True, False, 1.0, 0.1, None, "30", 10**20, 999999999])
async def test_invalid_retention_never_deletes(tmp_path, invalid):
    path = tmp_path / "memory.db"
    async with MemoryManager(path).session() as manager:
        await seed_joins(manager, {"old": "2001-01-01T00:00:00+00:00"})
        with pytest.raises(ValueError, match="Retention"):
            await manager.prune_stale_joins("A", invalid)
    async with MemoryManager(path).session() as manager:
        assert len((await manager.load("A")).successful_joins) == 1
