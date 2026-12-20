"""
service_layer.py
----------------
Core application service with a Global File Resolver.
Scans Project, WSL, and Windows (Desktop/Documents/Downloads) dynamically.
"""


import pandas as pd
from lib.csv_ingestion import CsvMissingValues, CsvSchema
from lib.population import PopulationOverrides
from lib.ui_bridge import UIBridge
from schema import MissionResult, MissionRoute, mission_result
from pathlib import Path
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

def _resolve_source_path(source: str) -> Path:
    """
    Scans every possible landing zone for the file.
    Covers: Project Root, Data folders, WSL/Windows Desktop, Documents, and Downloads.
    """
    
    requested = Path(source)
    if requested.is_file():
        return requested
    if requested.is_absolute():
        raise FileNotFoundError("Source file unavailable.")

    # 1. Base Project Paths
    search_dirs = [
        Path("."), 
        Path("data")
    ]

    # 2. WSL Home Directories
    home = Path.home()
    search_dirs.extend([home / "Downloads", home / "Desktop", home / "Documents"])

    # 3. Dynamic Windows Path Discovery
    win_users_base = Path("/mnt/c/Users")
    if win_users_base.exists():
        try:
            # Iterate through all Windows users to find where the file might be
            for user_dir in win_users_base.iterdir():
                if not user_dir.is_dir(): continue
                
                # Check all standard "Landing Zones" for each user found
                for folder_name in ["Downloads", "Desktop", "Documents"]:
                    candidate_dir = user_dir / folder_name
                    if candidate_dir.exists():
                        search_dirs.append(candidate_dir)
        except (PermissionError, FileNotFoundError):
            pass

    # 4. Search Loop: Exact Match & Case-Insensitive
    for folder in search_dirs:
        if not folder.exists(): continue
        
        # Exact match
        exact = folder / source
        if exact.exists(): return exact
        
        # Case-insensitive scan
        try:
            for item in folder.iterdir():
                if item.name.lower() == source.lower():
                    return item
        except (PermissionError, FileNotFoundError):
            continue

    # 5. Last Resort: Deep recursive search in current project directory
    for p in Path(".").rglob(source):
        return p

    raise FileNotFoundError(f"Could not find '{source}' in Project, Desktop, Documents, or Downloads (WSL/Windows).")

async def run_analysis_pipeline(
    source: str, target_sheet: str | None = None, is_sql: bool = False, bridge: UIBridge | None = None,
    *, population_overrides: PopulationOverrides | None = None, header_overrides: dict[str, int] | None = None,
    csv_schema: CsvSchema | None = None, csv_missing_values: CsvMissingValues | None = None
) -> MissionResult:
    csv_options = csv_schema is not None or csv_missing_values is not None
    if is_sql:
        if csv_options:
            return mission_result("sql", "CSV policies apply only to CSV files.")
        if population_overrides or header_overrides:
            return mission_result("sql", "Population overrides apply to Excel worksheets only.")
        return await execute_sql_mission(source, bridge=bridge)

    route: MissionRoute = "single-sheet" if target_sheet or Path(source).suffix.lower() == ".csv" else "undetermined"
    try:
        path = _resolve_source_path(source).resolve()
        _enforce_size_guard(path)
        if path.suffix.lower() == ".csv":
            target_sheet = path.stem
        elif csv_options:
            return mission_result(route, "CSV policies apply only to CSV files.")
        elif path.suffix.lower() != ".xlsx":
            return mission_result(route, "A CSV or XLSX source file is required.")
        elif not target_sheet:
            with pd.ExcelFile(path) as workbook:
                if len(workbook.sheet_names) == 1:
                    target_sheet = workbook.sheet_names[0]
    except FileNotFoundError:
        return mission_result(route, "Source file unavailable.")
    except FileSizeError as exc:
        return mission_result(route, str(exc))
    except Exception:
        return mission_result(route, "The source file could not be opened.")

    options = {"population_overrides": population_overrides} if population_overrides is not None else {}
    if header_overrides is not None:
        options["header_overrides"] = header_overrides
    if csv_schema is not None:
        options["csv_schema"] = csv_schema
    if csv_missing_values is not None:
        options["csv_missing_values"] = csv_missing_values
    if target_sheet:
        return await execute_analysis_mission(str(path), target_sheet=target_sheet, bridge=bridge, **options)
    return await execute_multi_sheet_mission(str(path), bridge=bridge, **options)
