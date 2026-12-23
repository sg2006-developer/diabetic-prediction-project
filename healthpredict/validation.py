"""Server-side validation of patient inputs (shared by the HTML form and the JSON API)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

from .config import FEATURES


@dataclass
class ValidationResult:
    values: dict[str, float | None] = field(default_factory=dict)  # None = not provided
    errors: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _is_blank(raw) -> bool:
    return raw is None or (isinstance(raw, str) and raw.strip() == "")


def validate_input(data: Mapping | None) -> ValidationResult:
    """Check every field and collect *all* errors, so the user can fix them in one go.

    Accepts strings (HTML forms) or numbers (JSON). Rejects booleans, NaN/inf, out-of-range
    values, fractional counts and unknown fields.
    """
    result = ValidationResult()
    if not isinstance(data, Mapping):
        result.errors["_body"] = "Expected an object with the patient's measurements."
        return result

    known = {f.name for f in FEATURES}
    unknown = sorted(set(data) - known)
    if unknown:
        result.errors["_unknown"] = f"Unknown field(s): {', '.join(map(str, unknown))}"

    for spec in FEATURES:
        raw = data.get(spec.name)
        if _is_blank(raw):
            if spec.required:
                result.errors[spec.name] = f"{spec.label} is required."
            else:
                result.values[spec.name] = None
            continue
        if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
            result.errors[spec.name] = f"{spec.label} must be a number."
            continue
        try:
            value = float(raw.strip()) if isinstance(raw, str) else float(raw)
        except ValueError:
            result.errors[spec.name] = f"{spec.label} must be a number."
            continue
        if not math.isfinite(value):
            result.errors[spec.name] = f"{spec.label} must be a finite number."
            continue
        if spec.integer and not value.is_integer():
            result.errors[spec.name] = f"{spec.label} must be a whole number."
            continue
        if not spec.min_value <= value <= spec.max_value:
            result.errors[spec.name] = (
                f"{spec.label} must be between {spec.min_value:g} and {spec.max_value:g} {spec.unit}."
            )
            continue
        result.values[spec.name] = value

    if result.ok:
        missing = [s.label for s in FEATURES if result.values.get(s.name) is None]
        if missing:
            result.warnings.append(
                "Not provided, filled with the training median: " + ", ".join(missing) + "."
            )
        age = result.values.get("Age")
        if age is not None and age < 21:
            result.warnings.append(
                "The training data only has adults aged 21+; the estimate is less reliable for "
                "younger people."
            )
    return result
