"""Exercise the entry points without developer credentials, telemetry, or model calls."""

import os
from pathlib import Path
import subprocess
import sys
from textwrap import dedent
from unittest.mock import Mock

import pytest


def clean_start(tmp_path, script, **settings):
    # In particular, do not inherit PYTEST_VERSION (it changes Logfire's default),
    # a configured home, the checkout's .env, or a local .logfire directory.
    env = {
        "PATH": os.defpath,
        "HOME": str(tmp_path),
        "USERPROFILE": str(tmp_path),
        "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
        "PYTHON_DOTENV_DISABLED": "1",
        "PYTHONUTF8": "1",
        **settings,
    }
    result = subprocess.run(
        [sys.executable, "-B", "-c", dedent(script)], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_help_skips_explicit_tracing_without_authentication(tmp_path):
    output = clean_start(tmp_path, """
        import runpy, sys
        sys.argv = ["main.py", "--help"]
        runpy.run_module("main", run_name="__main__")
    """, LOGFIRE_SEND_TO_LOGFIRE="true")
    assert "usage:" in output and "--sheet" in output


def test_clean_cli_reaches_source_validation(tmp_path):
    output = clean_start(tmp_path, """
        import asyncio, sys
        import main
        sys.argv = ["main.py", "./missing.csv"]
        assert asyncio.run(main.main()) == 1
    """)
    assert "Source file unavailable." in output


def test_clean_gui_reaches_launch_without_analytics(tmp_path):
    clean_start(tmp_path, """
        import runpy
        from unittest.mock import patch
        with (
            patch("gradio.Blocks.launch", autospec=True) as launch,
            patch("gradio.analytics.version_check"),
            patch("gradio.analytics.initiated_analytics"),
        ):
            runpy.run_module("gui", run_name="__main__")
            launch.assert_called_once()
            assert launch.call_args.args[0].analytics_enabled is False
    """)


def test_invalid_send_mode_rejected_by_sdk(tmp_path):
    clean_start(tmp_path, """
        import asyncio, os, sys
        import main
        from logfire.exceptions import LogfireConfigError

        sys.argv = ["main.py", "./missing.csv"]
        os.environ["LOGFIRE_SEND_TO_LOGFIRE"] = "invalid"
        try:
            asyncio.run(main.main())
        except LogfireConfigError as exc:
            assert "send_to_logfire" in str(exc)
        else:
            raise AssertionError("invalid send mode accepted")
    """)


@pytest.fixture
def startup_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.setenv("LOGFIRE_TOKEN", "synthetic-token")
    monkeypatch.delenv("LOGFIRE_SEND_TO_LOGFIRE", raising=False)
    monkeypatch.setattr(sys, "argv", ["main.py", "./missing.csv"])


@pytest.mark.parametrize("entry", ["cli", "gui"])
@pytest.mark.parametrize("setting", [None, "", "false", "true", "if-token-present"])
async def test_tracing_policy(monkeypatch, startup_env, entry, setting):
    import main
    import gui

    if setting is not None:
        monkeypatch.setenv("LOGFIRE_SEND_TO_LOGFIRE", setting)
    configure = Mock()
    monkeypatch.setattr(main.logfire, "configure", configure)
    if entry == "cli":
        assert await main.main() == 1
    else:
        launch = Mock()
        monkeypatch.setattr(gui.demo, "launch", launch)
        gui.main()
        launch.assert_called_once_with()
    configure.assert_called_once_with(send_to_logfire=None if setting else False)
    assert os.getenv("LOGFIRE_SEND_TO_LOGFIRE") == setting
    assert os.environ["LOGFIRE_TOKEN"] == "synthetic-token"


@pytest.mark.parametrize("entry", ["cli", "gui"])
async def test_explicit_configuration_failure_stops_startup(monkeypatch, startup_env, entry):
    import main
    import gui

    monkeypatch.setenv("LOGFIRE_SEND_TO_LOGFIRE", "true")
    configure = Mock(side_effect=RuntimeError("tracing configuration failed"))
    monkeypatch.setattr(main.logfire, "configure", configure)
    monkeypatch.setattr(main, "run_analysis_pipeline", Mock())
    monkeypatch.setattr(gui.demo, "launch", Mock())
    with pytest.raises(RuntimeError, match="tracing configuration failed"):
        if entry == "cli":
            await main.main()
        else:
            gui.main()
    configure.assert_called_once()
    main.run_analysis_pipeline.assert_not_called()
    gui.demo.launch.assert_not_called()
