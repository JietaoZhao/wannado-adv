"""Evidence required for a reproducible baseline decision."""

import json

import pytest

from wannado.adv import compare_verdicts


@pytest.mark.parametrize(
    ("current", "baseline"),
    [
        ({"clean_acc": 0.9}, {}),
        ({"clean_acc": 0.9}, []),
        ({}, {"clean_acc": 0.9}),
        ({"aurc": 0.7}, {"aurc": 0.7}),
        ({"clean_acc": 0.9}, {"clean_acc": 0.9, "worst_case_robust_acc": 0.6}),
        ({"summary": []}, {"clean_acc": 0.9}),
        ({"summary": {"clean_acc": 0.9}}, {"summary": None}),
        ({"clean_acc": 0.9, "task_type": "classification"}, {"clean_acc": 0.9, "task_type": "regression"}),
    ],
)
def test_incomplete_or_incomparable_evidence_blocks(current, baseline):
    result = compare_verdicts(current, baseline)
    assert result["passed"] is False
    assert result["regressions"]
    assert all(message.startswith("regression:") for message in result["regressions"])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "NaN", "unknown", True, 1.01, -0.1])
@pytest.mark.parametrize("bad_side", ["baseline", "current"])
def test_invalid_accuracy_never_authorizes_a_release(bad, bad_side):
    pair = {"current": {"clean_acc": 0.9}, "baseline": {"clean_acc": 0.9}}
    pair[bad_side]["clean_acc"] = bad
    result = compare_verdicts(**pair)
    assert result["passed"] is False
    assert result["regressions"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("limit", [float("inf"), float("nan")])
def test_nonfinite_tolerance_is_an_invalid_policy(limit):
    with pytest.raises(ValueError, match="max_clean_regression"):
        compare_verdicts({"clean_acc": 0.1}, {"clean_acc": 0.9}, max_clean_regression=limit)


def test_legacy_flat_baseline_and_exact_threshold_are_supported():
    current = {"summary": {"clean_acc": 0.88, "worst_case_robust_acc": 0.75}}
    result = compare_verdicts(current, {"clean_acc": "0.90"})
    assert result["passed"] is True
    assert result["deltas"] == {"clean_acc_delta": -0.02}


def test_continuous_drift_gates_at_the_configured_tolerance():
    baseline = {"summary": {"clean_acc": None, "worst_case_output_l2_drift": 0.4}}
    assert compare_verdicts({"worst_case_output_l2_drift": 0.5}, baseline)["passed"]
    fail = compare_verdicts({"worst_case_output_l2_drift": 0.51}, baseline)
    assert not fail["passed"]
    assert fail["deltas"]["output_l2_drift_delta"] == 0.11
    assert fail["regressions"][0].startswith("regression:output_l2_drift_increased:")
