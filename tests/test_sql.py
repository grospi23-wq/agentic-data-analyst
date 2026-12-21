"""Opt-in provider smoke test. Both databases and rendered artifacts are disposable."""

import sqlite3

import pytest

from missions import execute_sql_mission


@pytest.mark.integration
async def test_sql_mission_smoke(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANALYST_MEMORY_DB", str(tmp_path / "memory.db"))
    source = tmp_path / "sales.db"
    with sqlite3.connect(source) as db:
        db.execute("CREATE TABLE sales (region TEXT, revenue INTEGER)")
        db.executemany("INSERT INTO sales VALUES (?, ?)", [("East", 5), ("West", 8), ("East", 3)])

    result = await execute_sql_mission(str(source))
    assert result["preflight"] == "passed"
    assert result["analysis_status"] == "completed", result["reason"]
