"""Application service for file and SQL analysis."""

from pathlib import Path

import pandas as pd
from lib.csv_ingestion import CsvMissingValues, CsvSchema
from lib.population import PopulationOverrides
from lib.ui_bridge import UIBridge
from schema import MissionResult, MissionRoute, PlanningMode, mission_result
from lib.path_utils import SourcePathError, resolve_file_path
from missions import (
    execute_analysis_mission, 
    execute_multi_sheet_mission, 
    execute_sql_mission
)

# --- CONFIGURATION ---
MAX_FILE_SIZE_MB = 50.0

class FileSizeError(ValueError):
    """The source exceeds the configured file size limit."""


def _enforce_size_guard(path: Path) -> None:
    """Prevents OOM by blocking files larger than the threshold."""
    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise FileSizeError(f"File too large ({size_mb:.1f}MB). Threshold is {MAX_FILE_SIZE_MB}MB.")


async def run_analysis_pipeline(
    source: str, target_sheet: str | None = None, is_sql: bool = False, bridge: UIBridge | None = None,
    *, refresh_family: str | None = None, population_overrides: PopulationOverrides | None = None,
    header_overrides: dict[str, int] | None = None,
    csv_schema: CsvSchema | None = None, csv_missing_values: CsvMissingValues | None = None,
    render_presentation: bool = True, planning_mode: PlanningMode = "cdo",
) -> MissionResult:
    route: MissionRoute = (
        "sql" if is_sql else ("single-sheet" if target_sheet or Path(source).suffix.lower() == ".csv" else "undetermined")
    )
    if planning_mode not in ("cdo", "autonomous"):
        return mission_result(route, "Unsupported planning mode. Use 'cdo' or 'autonomous'.")
    csv_options = csv_schema is not None or csv_missing_values is not None
    if is_sql:
        if planning_mode == "autonomous":
            return mission_result(
                "sql",
                "Autonomous planning mode applies only to single-table CSV and Excel analyses.",
                planning_mode=planning_mode,
            )
        if csv_options:
            return mission_result("sql", "CSV policies apply only to CSV files.")
        if population_overrides or header_overrides:
            return mission_result("sql", "Population overrides apply to Excel worksheets only.")
        return await execute_sql_mission(source, bridge=bridge, refresh_family=refresh_family,
                                         render_presentation=render_presentation)

    try:
        path = resolve_file_path(source)
        if not path.is_file():
            raise FileNotFoundError
        _enforce_size_guard(path)
        if path.suffix.lower() == ".csv":
            target_sheet = path.stem
        elif csv_options:
            return mission_result(route, "CSV policies apply only to CSV files.", planning_mode=planning_mode)
        elif path.suffix.lower() != ".xlsx":
            return mission_result(route, "A CSV or XLSX source file is required.", planning_mode=planning_mode)
        elif not target_sheet:
            with pd.ExcelFile(path) as workbook:
                if len(workbook.sheet_names) == 1:
                    target_sheet = workbook.sheet_names[0]
    except FileNotFoundError:
        return mission_result(route, "Source file unavailable.", planning_mode=planning_mode)
    except (FileSizeError, SourcePathError) as exc:
        return mission_result(route, str(exc), planning_mode=planning_mode)
    except Exception:
        return mission_result(route, "The source file could not be opened.", planning_mode=planning_mode)

    options = {"population_overrides": population_overrides} if population_overrides is not None else {}
    if header_overrides is not None:
        options["header_overrides"] = header_overrides
    if csv_schema is not None:
        options["csv_schema"] = csv_schema
    if csv_missing_values is not None:
        options["csv_missing_values"] = csv_missing_values
    if target_sheet:
        if refresh_family is not None:
            return mission_result("single-sheet", "Refresh families require a multi-sheet or SQL mission.",
                                  planning_mode=planning_mode)
        return await execute_analysis_mission(path, target_sheet=target_sheet, bridge=bridge,
                                              render_presentation=render_presentation,
                                              planning_mode=planning_mode, **options)
    if planning_mode == "autonomous":
        return mission_result(
            "multi-sheet",
            "Autonomous planning mode applies only to single-table CSV and Excel analyses.",
            planning_mode=planning_mode,
        )
    return await execute_multi_sheet_mission(path, bridge=bridge, refresh_family=refresh_family,
                                             render_presentation=render_presentation, **options)
