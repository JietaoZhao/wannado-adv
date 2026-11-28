"""A signed report identifies only the model and input evidence it can support."""

import hashlib

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from wannado.adv.audit.red_team import RedTeamReport
from wannado.adv.audit.verify_gate import AdvVerifyReport
from wannado.adv.reporter.conformity import (
    build_conformity_dossier,
    compute_dataset_fingerprint,
    verify_dossier_integrity,
)


def evaluation_report(count: int) -> AdvVerifyReport:
    record = RedTeamReport(
        model_name="archived", dataset_name="validation", domain="tabular", task_type="classification",
        norm="linf", eps=0.0, clip_bounds=None, num_samples=count, seed=11, device="cpu",
        dtype="float32", timestamp_utc="2026-01-01T00:00:00Z", clean_acc=0.75, clean_ci_95=None,
        clean_mse=None, worst_case_robust_acc=None, worst_case_ci_95=None, ensemble_cond_asr=None,
        worst_case_adv_mse=None, worst_case_output_l2_drift=None, strongest_attack_id=None,
        adaptive_bypass_gap=0.0, detected_defenses=[], escalation_plan=[], aurc=None, eps_50=None,
        curve_attack_id=None,
    )
    return AdvVerifyReport(passed=True, exit_code=0, target_name="archived", red_team=record)


@pytest.mark.parametrize(("count", "hashed"), [(7, 7), (270, 256)])
def test_completed_report_binds_recorded_tensor_prefix(count, hashed):
    x = torch.arange(600, dtype=torch.float32).reshape(300, 2)
    y = torch.arange(300) % 4
    dossier = build_conformity_dossier(evaluation_report(count), x_eval=x, y_eval=y, signing_key=b"test")
    fp = dossier.dataset_fingerprint
    assert fp["num_samples_hashed"] == hashed
    assert fp["sha256"] == compute_dataset_fingerprint(x[:hashed], y[:hashed])["sha256"]
    assert fp["reported_num_samples"] == count
    assert fp["max_samples"] == 256
    assert f"{hashed} of {count}" in dossier.format_markdown()
    assert verify_dossier_integrity(dossier, signing_key=b"test") == (True, [])


def test_completed_report_leaves_passed_iterator_at_original_position():
    x = torch.arange(8).reshape(4, 2)
    y = torch.arange(4)
    loader = iter(DataLoader(TensorDataset(x, y), batch_size=1))
    next(loader)
    dossier = build_conformity_dossier(evaluation_report(4), x_eval=loader, signing_key=b"test")
    fp = dossier.dataset_fingerprint
    assert fp["reason"] == "evaluated_iterable_not_captured"
    assert "sha256" not in fp
    assert fp["reason"] in dossier.format_markdown()
    assert torch.equal(next(loader)[0], x[1:2])
    assert verify_dossier_integrity(dossier, signing_key=b"test") == (True, [])


@pytest.mark.parametrize(("count", "reason"), [(0, "no_evaluated_samples"), (3, "insufficient_tensor_samples")])
def test_incomplete_tensor_evidence_cannot_claim_a_slice_digest(count, reason):
    dossier = build_conformity_dossier(
        evaluation_report(count), x_eval=torch.ones(2, 3), y_eval=torch.zeros(2),
    )
    assert dossier.dataset_fingerprint["reason"] == reason
    assert "sha256" not in dossier.dataset_fingerprint


def test_archived_explicit_loader_still_hashes_and_callable_is_descriptor_only():
    x = torch.arange(8).reshape(4, 2)
    y = torch.arange(4)
    report = AdvVerifyReport(passed=True, exit_code=0, target_name="archive")
    dossier = build_conformity_dossier(
        report, x_eval=DataLoader(TensorDataset(x, y), batch_size=3), model_or_fn=lambda t: t + 1,
    )
    assert dossier.dataset_fingerprint == compute_dataset_fingerprint(x, y)
    assert dossier.model_fingerprint["scope"] == "descriptor_only"
    assert dossier.model_fingerprint["sha256"] == hashlib.sha256(b"builtins.function").hexdigest()
    assert "Model Descriptor Only" in dossier.format_markdown()
