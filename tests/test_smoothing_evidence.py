"""Check statistical decisions on unanimous Monte Carlo draws."""

import pytest
import torch

from wannado.adv import certify_randomized_smoothing, smooth_predict


def constant_scores(x):
    return x.new_tensor([1.0, 0.0]).expand(x.shape[0], -1)


@pytest.mark.parametrize(("draws", "expected"), [(1, -1), (5, -1), (6, 0)])
def test_unanimous_vote_uses_exact_two_sided_test(draws, expected):
    # For all votes on one class, p = min(1, 2 * 0.5**draws).
    result = smooth_predict(constant_scores, torch.zeros(2, 3), n_samples=draws, alpha=0.05)
    assert result.tolist() == [expected, expected]


def test_unanimous_vote_without_hypothesis_test_keeps_majority_prediction():
    assert smooth_predict(constant_scores, torch.zeros(1, 3), n_samples=1).item() == 0


@pytest.mark.parametrize(
    ("options", "message"),
    [({"n_samples": 0}, "n_samples"), ({"alpha": float("nan")}, "alpha"), ({"sigma": float("inf")}, "sigma")],
)
def test_predict_rejects_invalid_sampling_parameters(options, message):
    with pytest.raises(ValueError, match=message):
        smooth_predict(constant_scores, torch.zeros(1, 3), **options)


@pytest.mark.parametrize("sigma", [float("nan"), float("inf")])
def test_nonfinite_scale_cannot_create_a_certificate(sigma):
    with pytest.raises(ValueError, match="sigma"):
        certify_randomized_smoothing(constant_scores, torch.zeros(1, 3), sigma=sigma, n0=1, n=32)


def test_empty_cohort_cannot_produce_a_median_certificate():
    with pytest.raises(ValueError, match="sample"):
        certify_randomized_smoothing(constant_scores, torch.empty(0, 3))


def test_unlabeled_certificates_report_coverage_and_need_labels_for_accuracy():
    x = torch.zeros(3, 2)
    options = {"n0": 1, "n": 32, "radii_grid": [0.0]}
    unlabeled = certify_randomized_smoothing(constant_scores, x, **options)
    labeled = certify_randomized_smoothing(constant_scores, x, torch.tensor([0, 1, 1]), **options)
    assert unlabeled.certified_acc_at_radii == {}
    assert unlabeled.clean_smoothed_acc is None
    assert unlabeled.to_dict()["certified_coverage_at_radii"] == {"0": 1.0}
    assert labeled.certified_coverage_at_radii == {"0": 1.0}
    assert labeled.certified_acc_at_radii == {"0": pytest.approx(1 / 3)}


def test_distinct_requested_radii_each_get_a_lookup_key():
    grid = (0.1, 0.1001, 0.10011)
    result = certify_randomized_smoothing(
        constant_scores, torch.zeros(1, 2), torch.tensor([0]), n0=1, n=32, radii_grid=grid
    )
    assert {float(k) for k in result.certified_acc_at_radii} == set(grid)
