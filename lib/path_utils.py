"""Literal source lookup for the service, direct missions and local SQLite files."""

import os
import re
from pathlib import Path
from typing import Iterable, Iterator
from urllib.parse import unquote_to_bytes

from sqlalchemy import Engine, URL, create_engine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WSL_MOUNTS = Path("/mnt")


class SourcePathError(ValueError):
    """A source selection error safe to display without paths or credentials."""


def _entries(folder: Path) -> Iterator[Path]:
    try:
        yield from folder.iterdir()
    except (FileNotFoundError, NotADirectoryError, PermissionError):
        return


def _search_dirs(users: Path) -> Iterator[Path]:
    for root in (Path.cwd(), PROJECT_ROOT):
        if root != users:
            yield root
            yield root / "data"
    homes = [Path.home()]
    configured = os.getenv("WSL_USER", "")
    if configured and configured not in (".", "..") and not re.search(r"[/\\:]", configured):
        homes.append(users / configured)
    for home in homes:
        for name in ("Downloads", "Desktop", "Documents"):
            yield home / name


def _fallback_files(name: str) -> Iterator[Path]:
    users = WSL_MOUNTS / "c" / "Users"
    for folder in dict.fromkeys(_search_dirs(users)):
        for item in _entries(folder):
            if item.name.casefold() == name:
                yield item

    # Include nested matches in the same ambiguity check. Never use input as a glob.
    cwd = Path.cwd()
    if cwd == cwd.parent or cwd == users:
        return
    for folder, subdirs, files in cwd.walk():
        # A working directory above the Windows profiles must not re-enable discovery.
        if folder == users.parent:
            subdirs[:] = [d for d in subdirs if d.casefold() != users.name.casefold()]
        for item in files:
            if item.casefold() == name:
                yield folder / item


def _unique_file(candidates: Iterable[Path]) -> Path | None:
    match = None
    for candidate in candidates:
        if not candidate.is_file():
            continue
        if match is None:
            match = candidate.resolve(strict=True)
        elif not match.samefile(candidate):
            raise SourcePathError("Ambiguous source filename. Specify the exact path.")
        else:
            match = min(match, candidate.resolve(strict=True))
    return match


def resolve_file_path(path_input: str | Path) -> Path:
    """Honor exact paths first. Only bare filenames qualify for fallback searches."""
    # Backslashes and leading spaces can be literal POSIX filename characters.
    literal = Path(path_input)
    if literal.exists() or literal.is_symlink():
        return literal.resolve()

    normalized = str(path_input).replace("\\", "/")
    if os.name == "posix" and re.match(r"^[A-Za-z]:/", normalized):
        return (WSL_MOUNTS / normalized[0].lower() / normalized[3:].lstrip("/")).resolve()
    requested = Path(normalized)
    if "/" in normalized or requested.is_absolute():
        return requested.resolve()

    return _unique_file(_fallback_files(normalized.casefold())) or requested.resolve()


def resolve_sql_connection(path_input: str) -> tuple[Engine, str]:
    """Keep URL syntax separate from literal local filenames."""
    if re.match(r"^[A-Za-z][A-Za-z0-9+._-]*://", path_input):
        engine = create_engine(path_input)
        return engine, engine.url.render_as_string(hide_password=True)

    path = resolve_file_path(path_input)
    return create_engine(URL.create("sqlite", database=str(path))), f"sqlite:///{path.name}"


def sqlite_source_path(engine: Engine) -> Path | None:
    """Identify the filename SQLAlchemy passes to sqlite3, including native file: URIs."""
    if engine.dialect.name != "sqlite":
        return None
    args, options = engine.dialect.create_connect_args(engine.url)
    filename = args[0]
    if options.get("uri") and filename.startswith("file:"):
        # Only native SQLite URIs use percent encoding. Ordinary SQLAlchemy
        # SQLite paths retain literal '%' and '#' characters.
        location, _, query = filename[5:].partition("#")[0].partition("?")
        if location.startswith("//"):
            authority, _, tail = location[2:].partition("/")
            if authority not in ("", "localhost"):
                raise SourcePathError("Unsupported SQLite file authority.")
            location = "/" + tail
        filename = os.fsdecode(unquote_to_bytes(location))
        if "\x00" in filename or b"\x00" in unquote_to_bytes(query):
            raise SourcePathError("Invalid SQLite file URI.")
        # SQLAlchemy decodes URL options before assembling the driver URI. Check
        # the resulting fields, including names SQLite will percent-decode.
        mode = None
        for field in query.split("&"):
            key, _, value = field.partition("=")
            if unquote_to_bytes(key) == b"mode":
                value_bytes = unquote_to_bytes(value)
                if mode is not None or value_bytes not in (b"ro", b"rw", b"rwc", b"memory"):
                    raise SourcePathError("Invalid or repeated SQLite URI mode.")
                mode = value_bytes
        if mode == b"memory":
            return None
    if filename in ("", ":memory:"):
        return None
    return Path(filename)
