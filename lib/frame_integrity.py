"""Process-local analytical frame identity. Never publish this digest or its inputs."""

from datetime import date, datetime, time, timedelta
from decimal import Decimal
from hashlib import sha256
import json
import struct
from uuid import UUID

import numpy as np
import pandas as pd


def _type(value):
    return f"{type(value).__module__}.{type(value).__qualname__}"


def _scalar(value):
    """Typed scalar representation, including labels and mixed object columns."""
    if value is None or value is pd.NA or value is pd.NaT:
        data = None
    elif isinstance(value, np.generic) and not value.dtype.hasobject:
        data = [value.dtype.str, value.tobytes().hex()]
    elif isinstance(value, (bool, int, str)):
        data = value
    elif isinstance(value, float):
        data = struct.pack(">d", value).hex()
    elif isinstance(value, (bytes, bytearray, memoryview)):
        data = bytes(value).hex()
    elif isinstance(value, (pd.Timestamp, datetime, time)):
        data = [value.isoformat(), str(value.tzinfo), value.fold]
    elif isinstance(value, pd.Timedelta):
        data = _scalar(value.asm8)
    elif isinstance(value, timedelta):
        data = [value.days, value.seconds, value.microseconds]
    elif isinstance(value, (date, Decimal, UUID)):
        data = str(value)
    elif isinstance(value, pd.Period):
        data = [value.ordinal, value.freqstr]
    elif isinstance(value, pd.Interval):
        data = [value.closed, _scalar(value.left), _scalar(value.right)]
    elif isinstance(value, (tuple, list)):
        data = [_scalar(item) for item in value]
    else:
        raise ValueError("Unsupported analytical scalar type for frame integrity.")
    return [_type(value), data]


def frame_digest(frame: pd.DataFrame) -> str:
    """Hash length-prefixed schema and data fields in positional order, including duplicate labels."""
    digest = sha256()

    def block(data):
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)

    def field(value):
        block(json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode())

    def vector(values):
        dtype = values.dtype
        # Display representations of extension dtypes may depend on pandas options.
        # Encode their parameters and keep categorical domains as ordered axes.
        if isinstance(dtype, np.dtype):
            parameters = [dtype.str, dtype.descr]
        elif isinstance(dtype, pd.StringDtype):
            parameters = [dtype.storage, _scalar(dtype.na_value)]
        elif isinstance(dtype, pd.DatetimeTZDtype):
            parameters = [dtype.unit, str(dtype.tz)]
        elif isinstance(dtype, pd.CategoricalDtype):
            parameters = []
        elif type(dtype).__module__.partition(".")[0] == "pandas":
            parameters = [dtype.name]
        else:
            raise ValueError("Unsupported analytical column dtype for frame integrity.")
        field([_type(dtype), parameters, len(values)])
        if isinstance(dtype, pd.CategoricalDtype):
            field(dtype.ordered)
            axis(dtype.categories)
            vector(values.codes)
        elif isinstance(dtype, np.dtype) and dtype.kind in "biufcmM":
            block(np.asarray(values).tobytes(order="C"))
        else:
            for value in values:
                field(_scalar(value))

    def axis(index):
        field([_type(index), len(index), [_scalar(name) for name in index.names]])
        if isinstance(index, pd.MultiIndex):
            for level, codes in zip(index.levels, index.codes):
                axis(level)
                vector(codes)
        elif isinstance(index, pd.RangeIndex):
            field([index.start, index.stop, index.step, index.dtype.str])
        else:
            field(getattr(index, "freqstr", None))
            vector(index.to_numpy(copy=False) if isinstance(index.dtype, np.dtype) else index.array)

    field(["analytical-frame-v2", frame.shape])
    axis(frame.columns)
    axis(frame.index)
    for _, column in frame.items():
        vector(column.to_numpy(copy=False) if isinstance(column.dtype, np.dtype) else column.array)
    return digest.hexdigest()
