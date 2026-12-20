"""Read UTF-8 CSV records before assigning any column types."""
import csv
from decimal import Decimal
from pathlib import Path
import re
from typing import Literal

import pandas as pd

from lib.numeric_literals import DIGIT_LIMIT, decimal_in_bounds, display_float
from lib.population import PopulationError, source_column

CsvSchema = dict[str, Literal["text", "integer", "float", "decimal"]]
CsvMissingValues = dict[str, list[str]]

# A signed exponent or a decimal point disambiguates scientific notation in auto mode.
_INTEGER = re.compile(rf"-?(?:0|[1-9][0-9]{{0,{DIGIT_LIMIT - 1}}})")
_NUMBER = re.compile(r"([+-]?)([0-9]+)(?:\.([0-9]+))?(?:[eE]([+-]?[0-9]{1,4}))?")
# This broader pattern is only for disclosing skipped measures, never conversion.
_PLAUSIBLE = re.compile(r"[+-]?[\d_.,\s]+(?:[eE][+-]?\d+)?")


def _validate_options(header, schema, missing):
    if not isinstance(schema, dict) or not isinstance(missing, dict):
        raise PopulationError("CSV schema and missing-value policies must be column mappings.")
    if (schema.keys() | missing.keys()) - set(header):
        raise PopulationError("A CSV policy names an unknown column.")
    if any(not isinstance(kind, str) or kind not in {"text", "integer", "float", "decimal"}
           for kind in schema.values()):
        raise PopulationError("CSV types must be text, integer, float or decimal.")
    if any(not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens)
           for tokens in missing.values()):
        raise PopulationError("CSV missing-value policies require lists of literal strings.")


def _checked_lines(stream):
    # strict=True checks closing quotes and EOF, but allows a quote inside a bare
    # field. Track quote parity across physical lines. Doubled quotes toggle twice.
    quoted = False
    for line in stream:
        if '"' in line:
            for match in re.finditer('"', line):
                i = match.start()
                if not quoted and i and line[i - 1] not in ',"':
                    raise PopulationError("CSV contains a quote inside an unquoted field.")
                quoted = not quoted
        yield line


def _fields(path, schema, missing):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        records = csv.reader(_checked_lines(stream), strict=True)
        header = next(records, None)
        if not header or any(not name.strip() for name in header):
            raise PopulationError("CSV requires a nonempty header for every column.")
        if len({name.strip() for name in header}) != len(header):
            raise PopulationError("CSV column headers must be unique after trimming surrounding whitespace.")
        _validate_options(header, schema, missing)
        columns = {name: [] for name in header}
        tokens = [set(missing.get(name, [""])) for name in header]
        for number, row in enumerate(records, 1):
            # A physically blank data record denotes one empty field per header.
            if not row:
                row = [""] * len(header)
            if len(row) != len(header):
                raise PopulationError(f"CSV data record {number} has {len(row)} fields, expected {len(header)}.")
            for column, field, nulls in zip(columns.values(), row, tokens, strict=True):
                column.append(None if field in nulls else field)
    return columns


def _number(text, kind):
    """Return a supported number or None for an incompatible nonmissing token."""
    if kind is None and text != "-0" and _INTEGER.fullmatch(text):
        return int(text)
    if len(text) > 1024:
        return None
    match = _NUMBER.fullmatch(text)
    if not match:
        return None
    sign, whole, fraction, exponent = match.groups()
    integral_token = fraction is None and exponent is None
    if kind is None:
        if sign == "+" or (len(whole) > 1 and whole.startswith("0")) or integral_token:
            return None
        if fraction is None and not exponent.startswith(("+", "-")):
            return None
    if kind == "integer":
        return int(text) if integral_token and len(whole) <= DIGIT_LIMIT else None
    value = Decimal(text)
    if not decimal_in_bounds(value):
        return None
    if kind == "decimal":
        return value
    number = display_float(value)
    # The shortest spelling of a large binary64 can name a different integer.
    if number is not None and value == value.to_integral_value() and int(number) != value:
        return None
    return number


def _numeric_looking(text):
    if text is None:
        return False
    token = text.strip()
    return (token.lower().lstrip("+-") in {"inf", "infinity", "nan"}
            or (_PLAUSIBLE.fullmatch(token) is not None and any(c.isdigit() for c in token)))


def _column(name, position, fields, kind, limitations):
    if kind == "text":
        return pd.Series(fields, dtype="str")
    values = []
    for row, field in enumerate(fields, 1):
        if field is None:
            values.append(None)
            continue
        value = _number(field, kind)
        if value is None:
            if kind is not None:
                raise PopulationError(f"CSV data record {row}, column {position} cannot be read safely as declared {kind}.")
            if any(map(_numeric_looking, fields)):
                limitations.append(f"{name}: CSV column retained as text due to ambiguous, mixed or unsafe "
                                   "numeric values. Numeric measurements unavailable without a compatible policy.")
            return pd.Series(fields, dtype="str")
        values.append(value)
    if kind in {"integer", "float"} and all(v is None for v in values):
        return pd.Series(values, dtype="Int64" if kind == "integer" else "float64")
    series = pd.Series(values, dtype=object, name=name)
    # No single native dtype fits a signed column containing uint64-only
    # values. infer_objects can also overflow on still larger Python integers.
    if pd.api.types.infer_dtype(series, skipna=True) == "integer":
        present = series.dropna()
        low, high = present.min(), present.max()
        if low < -(2**63) or high >= 2**64 or (low < 0 and high >= 2**63):
            limitations.append(f"{name}: integers exceed native storage. Use verified measurements for exact "
                               "summaries. Numeric profiling is unavailable.")
            return series
    array = source_column(series)
    return pd.Series(array, dtype=array.dtype)


def read_csv_frame(path: Path, schema: CsvSchema | None, missing: CsvMissingValues | None):
    schema = {} if schema is None else schema
    try:
        columns = _fields(path, schema, {} if missing is None else missing)
    except UnicodeDecodeError:
        raise PopulationError("CSV requires valid UTF-8 text.") from None
    except csv.Error:
        raise PopulationError("CSV contains invalid quoting or exceeds the parser field size limit.") from None

    limitations = []
    # Release each lexical column once its whole-column decision is complete.
    data = {}
    for position, name in enumerate(list(columns), 1):
        data[name] = _column(name, position, columns.pop(name), schema.get(name), limitations)
    return pd.DataFrame(data), limitations
