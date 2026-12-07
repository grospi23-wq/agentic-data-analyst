"""Bounded serialization of explicitly requested exploratory results."""
from datetime import date, datetime
from decimal import Decimal
from itertools import islice
import json
import math
from numbers import Integral

import numpy as np
import pandas as pd


def bounded_result(value):
    remaining = 96
    truncated = False
    unsupported = False

    def visit(item, depth):
        nonlocal remaining, truncated, unsupported
        if depth > 4 or remaining <= 0:
            truncated = True
            return {"truncated": True}
        remaining -= 1
        if item is None or item is pd.NA or item is pd.NaT:
            return None
        if isinstance(item, (bool, np.bool_)):
            return bool(item)
        if isinstance(item, str):
            truncated |= len(item) > 160
            return item[:160]
        if isinstance(item, Integral):
            if int(item).bit_length() <= 1700:
                return {"integer": str(item)}
        elif isinstance(item, Decimal):
            if item.is_finite() and len(item.as_tuple().digits) <= 512:
                return {"decimal": str(item)}
        elif isinstance(item, (float, np.floating)):
            if (not isinstance(item, np.floating) or item.dtype.itemsize <= 8) and math.isfinite(item):
                return float(item)
        elif isinstance(item, (datetime, date)):
            return {"date": item.isoformat()}
        elif isinstance(item, pd.DataFrame):
            rows, cols = item.shape
            truncated |= rows > 8 or cols > 6
            table = item.iloc[:8, :6]
            return {"type": "table", "shape": [rows, cols],
                    "columns": [visit(c, depth + 1) for c in table.columns],
                    "rows": [[visit(v, depth + 1) for v in row] for row in table.itertuples(index=False, name=None)]}
        elif isinstance(item, dict):
            truncated |= len(item) > 12
            return {"entries": [[visit(k, depth + 1), visit(v, depth + 1)]
                                for k, v in islice(item.items(), 12)]}
        elif isinstance(item, (list, tuple)):
            truncated |= len(item) > 12
            return [visit(v, depth + 1) for v in item[:12]]
        unsupported = True
        return {"unsupported": True}

    data = visit(value, 0)
    result = {"value": data, "truncated": truncated, "unsupported": unsupported}
    if len(json.dumps(result, ensure_ascii=True).encode()) > 7168:
        return {"value": None, "truncated": True, "unsupported": unsupported,
                "reason": "Serialized result exceeds the byte limit. Request a smaller summary."}
    return result
