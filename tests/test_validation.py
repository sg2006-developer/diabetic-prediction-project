import math

import pytest

from healthpredict.validation import validate_input
from tests.conftest import HIGH_RISK


def test_valid_input_passes():
    r = validate_input(HIGH_RISK)
    assert r.ok
    assert r.values["Glucose"] == 190.0


def test_form_strings_are_parsed():
    r = validate_input({k: f" {v} " for k, v in HIGH_RISK.items()})
    assert r.ok and r.values["BMI"] == 42.0


def test_optional_fields_can_be_blank_and_warn():
    data = {**HIGH_RISK, "Insulin": "", "SkinThickness": None}
    r = validate_input(data)
    assert r.ok
    assert r.values["Insulin"] is None and r.values["SkinThickness"] is None
    assert any("median" in w for w in r.warnings)


@pytest.mark.parametrize("field", ["Pregnancies", "Glucose", "BMI", "Age"])
def test_required_fields(field):
    data = {k: v for k, v in HIGH_RISK.items() if k != field}
    r = validate_input(data)
    assert field in r.errors


@pytest.mark.parametrize("field,value", [
    ("Glucose", 1400), ("Glucose", 0), ("BMI", 2), ("Age", 150), ("Age", -1),
    ("Pregnancies", 30), ("BloodPressure", 0), ("DiabetesPedigreeFunction", 9),
])
def test_out_of_range(field, value):
    r = validate_input({**HIGH_RISK, field: value})
    assert "between" in r.errors[field]


@pytest.mark.parametrize("value", ["abc", "12abc", True, [1], {"a": 1}, math.nan, math.inf, "nan", "inf"])
def test_non_numeric_and_non_finite_rejected(value):
    r = validate_input({**HIGH_RISK, "Glucose": value})
    assert "Glucose" in r.errors


def test_fractional_counts_rejected():
    r = validate_input({**HIGH_RISK, "Pregnancies": 2.5, "Age": 40.0})
    assert "whole number" in r.errors["Pregnancies"]
    assert "Age" not in r.errors


def test_unknown_fields_rejected():
    r = validate_input({**HIGH_RISK, "Cholesterol": 200})
    assert "Cholesterol" in r.errors["_unknown"]


@pytest.mark.parametrize("body", [None, [], "text", 5])
def test_non_object_body(body):
    assert "_body" in validate_input(body).errors


def test_all_errors_reported_at_once():
    r = validate_input({"Glucose": "x", "BMI": 500})
    assert {"Pregnancies", "Glucose", "BMI", "Age"} <= set(r.errors)


def test_young_age_warning():
    r = validate_input({**HIGH_RISK, "Age": 19})
    assert r.ok and any("21+" in w for w in r.warnings)


def test_boundaries_inclusive():
    r = validate_input({**HIGH_RISK, "Glucose": 40, "BMI": 80, "Age": 18})
    assert r.ok
