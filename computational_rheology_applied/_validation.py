"""Internal numeric and array validation helpers for computational_rheology_applied."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def as_real_float(value: Any, name: str) -> float:
    """Validate that `value` is a finite real scalar (rejecting booleans and complex numbers)."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real number, not a boolean.")
    if isinstance(value, (complex, np.complexfloating)):
        raise ValueError(f"{name} must be a real number, not complex.")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number.") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite.")
    return out


def as_real_float_allow_inf(value: Any, name: str) -> float:
    """Validate that `value` is a non-NaN real scalar (allowing +/-inf, rejecting booleans and complex)."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real number, not a boolean.")
    if isinstance(value, (complex, np.complexfloating)):
        raise ValueError(f"{name} must be a real number, not complex.")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a real number.") from exc
    if math.isnan(out):
        raise ValueError(f"{name} must not be NaN.")
    return out


def as_int_param(value: Any, name: str, minimum: int = 1) -> int:
    """Validate that `value` is an exact integer >= minimum (rejecting booleans and non-integer floats)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    out = int(value)
    if out < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return out


def as_real_array(arr: Any, name: str, *, allow_inf: bool = False) -> np.ndarray:
    """Convert `arr` to a float64 array, rejecting complex inputs, boolean arrays, and NaNs."""
    raw = np.asarray(arr)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real-valued, not complex.")
    if raw.dtype == bool or np.issubdtype(raw.dtype, np.bool_):
        raise ValueError(f"{name} must be numeric, not boolean.")
    try:
        out = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be convertible to a real float array.") from exc
    if allow_inf:
        if np.any(np.isnan(out)):
            raise ValueError(f"{name} must not contain NaN.")
    elif not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite real values.")
    return out
