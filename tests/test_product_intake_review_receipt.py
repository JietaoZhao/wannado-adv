"""End-to-end tests for asset intake, policy-driven review, and portable signed receipt packs."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
from torch import nn

from wannado.adv.adapters.deployment import (
    audit_quantization_shift,
    make_simulated_quantized_model,
    wrap_torchscript_model,
)
from wannado.adv.audit.backdoor_auditor import BackdoorAuditReport
from wannado.adv.audit.privacy_auditor import PrivacyAuditReport
from wannado.adv.audit.verify_gate import AdvVerifyReport, verify_robustness_gate
from wannado.adv.cli import main as cli_main
from wannado.adv.reporter.conformity import (
    build_conformity_dossier,
    compute_dataset_fingerprint,
    compute_model_fingerprint,
    export_sarif,
)
from wannado.adv.reporter.receipt import (
    build_receipt_pack,
    compare_receipts,
    format_receipt_compare_terminal,
    format_receipt_verify_terminal,
    verify_receipt,
)
from wannado.adv.reporter.review import (
    ALL_FOUR_PILLARS,
    format_review_terminal,
    render_review_html,
    review_evidence,
)
from wannado.adv.workspace.intake import build_preprocessing_wrapper, inspect_assets


class _TinyClassifier(nn.Module):
    def __init__(self, in_dim: int = 8, num_classes: int = 4, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.fc1 = nn.Linear(in_dim, 16)
        self.fc2 = nn.Linear(16, num_classes)
        with torch.no_grad():
            self.fc1.weight.copy_(torch.randn(self.fc1.weight.shape, generator=g) * 0.4)
            self.fc1.bias.zero_()
            self.fc2.weight.copy_(torch.randn(self.fc2.weight.shape, generator=g) * 0.4)
            self.fc2.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def _make_separable_data(n: int = 40, seed: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    centers = torch.eye(4, 8, dtype=torch.float32) * 0.8 + 0.1
    y = torch.arange(n, dtype=torch.long) % 4
    x = (centers[y] + torch.randn((n, 8), generator=g) * 0.05).clamp(0.0, 1.0)
    return x, y


def _train_model(x: torch.Tensor, y: torch.Tensor, *, seed: int = 0, epochs: int = 35) -> _TinyClassifier:
    model = _TinyClassifier(seed=seed)
    opt = torch.optim.Adam(model.parameters(), lr=2e-2)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
    model.eval()
    return model


def _real_qint8_evidence(num_samples: int = 40) -> dict:
    return {
        "quantization_kind": "real_quantized_artifact",
        "evidence_source": "torchscript_ir_and_tensors",
        "evidence_sufficient": True,
        "artifact_sha256": "a" * 64,
        "artifact_format": "torchscript",
        "backend": "torch.jit (cpu, qengine=qnnpack)",
        "quantization_ops_detected": ["quantized::linear_dynamic"],
        "precision_evidence": ["torch.float32", "torch.qint8"],
        "observed_low_precision_dtypes": ["torch.qint8"],
        "num_samples_evaluated": int(num_samples),
    }


def _write_synthetic_run(
    run_dir: Path,
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    include_all_four: bool = True,
    evasion_pass: bool = True,
    privacy_pass: bool = True,
    quant_kind: str = "real_quantized_artifact",
    quant_evidence: dict | None = None,
    regression_diff: dict | None = None,
    warnings: list[str] | None = None,
    clean_acc: float = 1.0,
    robust_acc: float | None = None,
    signing_key: str | None = "secret-test-key",
    seed: int = 42,
    eps: float = 0.05,
    preprocessing: dict | None = None,
    thresholds: dict | None = None,
    member_data_override: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    red_flags: list[str] = []
    checks: dict[str, bool] = {"preflight_ok": True, "budget_and_execution_ok": True}
    if evasion_pass:
        checks["carlini_audit_ok"] = True
    else:
        checks["carlini_audit_ok"] = False
        red_flags.append("carlini:softmax_saturation_masking")

    backdoor = BackdoorAuditReport(True, False, anomaly_indices={0: 0.5, 1: 0.6}) if include_all_four else None
    if backdoor is not None:
        checks["backdoor_audit_ok"] = True

    privacy = None
    if include_all_four:
        p_flags = [] if privacy_pass else ["privacy:extraction_high_surrogate_fidelity(1.000>=0.90)"]
        privacy = PrivacyAuditReport(
            passed=privacy_pass,
            risk_level="low" if privacy_pass else "high",
            num_members=32,
            num_non_members=32,
            member_acc=0.98,
            non_member_acc=0.96,
            generalization_gap=0.02,
            mia_loss_auc=0.49,
            mia_mentr_auc=0.50,
            mia_confidence_auc=0.50,
            mia_advantage=0.02,
            mia_tpr_at_1pct_fpr=0.0,
            mia_tpr_at_5pct_fpr=0.0,
            extraction_agreement_rate=0.45 if privacy_pass else 1.0,
            extraction_queries_used=43,
            red_flags=p_flags,
        )
        checks["privacy_audit_ok"] = privacy_pass
        red_flags.extend(p_flags)

    q_ev = quant_evidence
    if q_ev is None and include_all_four:
        if quant_kind == "real_quantized_artifact":
            q_ev = _real_qint8_evidence(int(min(x.shape[0], 64)))
        else:
            q_ev = {
                "quantization_kind": quant_kind,
                "artifact_sha256": None if quant_kind == "simulated_quantization" else "b" * 64,
                "artifact_format": "pytorch_simulated" if quant_kind == "simulated_quantization" else "torchscript",
                "backend": "pytorch_simulated_wrapper" if quant_kind == "simulated_quantization" else "torch.jit (cpu)",
                "quantization_ops_detected": [],
                "precision_evidence": ["simulated_weight_int_8bit"] if quant_kind == "simulated_quantization" else ["float32"],
                "num_samples_evaluated": int(min(x.shape[0], 64)),
            }

    quant = None
    if include_all_four:
        quant = {
            "passed": True,
            "num_samples": int(min(x.shape[0], 64)),
            "norm": "linf",
            "eps": eps,
            "fp32_clean_acc": 1.0,
            "quant_clean_acc": 1.0,
            "clean_drop_pp": 0.0,
            "fp32_robust_acc": 0.95,
            "quant_transfer_robust_acc": 0.95,
            "quant_direct_robust_acc": 0.95,
            "quant_worst_case_robust_acc": 0.95,
            "robustness_drop_pp": 0.0,
            "clean_prediction_flip_rate": 0.0,
            "adv_prediction_flip_rate": 0.0,
            "transfer_asr_fp32_to_quant": 0.0,
            "red_flags": [],
            "recommendations": [],
            "elapsed_seconds": 0.1,
            "quantization_kind": quant_kind,
            "quantization_evidence": q_ev,
        }
        checks["quantization_shift_ok"] = True

    rob_val = (0.95 if evasion_pass else 1.0) if robust_acc is None else robust_acc
    overall = all(checks.values()) and not red_flags and (regression_diff is None or regression_diff.get("passed", False))
    ver = AdvVerifyReport(
        passed=overall,
        exit_code=0 if overall else 1,
        target_name="SyntheticVictim",
        checks=checks,
        red_flags=red_flags,
        warnings=list(warnings) if warnings else [],
        summary={
            "task_type": "classification",
            "clean_acc": clean_acc,
            "worst_case_robust_acc": rob_val,
            "strongest_attack_id": "apgd_dlr",
        },
        backdoor=backdoor,
        privacy=privacy,
        quantization=quant,
        regression_diff=regression_diff,
    )
    dossier = build_conformity_dossier(
        ver,
        backdoor_report=backdoor,
        privacy_report=privacy,
        quant_report=quant,
        model_or_fn=model,
        x_eval=x,
        y_eval=y,
        regression_diff=regression_diff,
        signing_key=signing_key,
    )
    ver.dossier = dossier.to_dict()
    (run_dir / "conformity_dossier.json").write_text(dossier.to_json(), encoding="utf-8")
    sarif = export_sarif(
        ver,
        backdoor_report=backdoor,
        privacy_report=privacy,
        quant_report=quant,
        artifact_uri="adv_eval/interface.py",
    )
    (run_dir / "verification_report.sarif").write_text(json.dumps(sarif, indent=2) + "\n", encoding="utf-8")
    (run_dir / "paper_table.tex").write_text("% Table\n\\begin{tabular}{ll}A & B\\\\\\end{tabular}\n", encoding="utf-8")
    (run_dir / "references.bib").write_text("@inproceedings{croce2020,title={AutoAttack}}\n", encoding="utf-8")

    full_fp = compute_dataset_fingerprint(x, y, max_samples=None, scheme="wannado-eval-full-v1")
    full_fp["all_evaluated_samples"] = True
    prep = preprocessing if preprocessing is not None else {"mode": "raw_inputs"}
    prep_sha = hashlib.sha256(json.dumps(prep, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    mem_x, mem_y = member_data_override if member_data_override is not None else (x[:32], y[:32])
    slice64_fp = compute_dataset_fingerprint(x, y, max_samples=min(int(x.shape[0]), 64))
    pillar_protocols = {
        "evasion_and_anti_masking": {
            "executed": True,
            "num_samples": int(x.shape[0]),
            "dataset_fingerprint": full_fp,
            "goal": "standard",
            "norm": "linf",
            "eps": eps,
            "seed": seed,
        },
        "poisoning_and_backdoor": (
            {"executed": True, "num_samples": min(int(x.shape[0]), 64), "dataset_fingerprint": slice64_fp, "steps": 20, "seed": seed}
            if include_all_four
            else {"executed": False, "num_samples": 0, "dataset_fingerprint": None}
        ),
        "privacy_mia_and_extraction": (
            {
                "executed": True,
                "num_members": int(mem_x.shape[0]),
                "num_non_members": min(int(x.shape[0]), 256),
                "member_dataset_fingerprint": compute_dataset_fingerprint(mem_x, mem_y, max_samples=256),
                "non_member_dataset_fingerprint": compute_dataset_fingerprint(x, y, max_samples=256),
                "seed": seed,
            }
            if include_all_four
            else {"executed": False, "num_members": 0, "num_non_members": 0, "member_dataset_fingerprint": None, "non_member_dataset_fingerprint": None}
        ),
        "deployment_quantization_shift": (
            {
                "executed": True,
                "num_samples": min(int(x.shape[0]), 64),
                "dataset_fingerprint": slice64_fp,
                "quantization_kind": quant_kind,
                "quantization_evidence": q_ev,
                "max_quant_robust_drop": 0.05,
                "seed": seed,
            }
            if include_all_four
            else {"executed": False, "num_samples": 0, "dataset_fingerprint": None, "quantization_kind": "not_run", "quantization_evidence": None}
        ),
    }

    proto = {
        "schema_version": "1.1.0",
        "dossier_sha256": dossier.dossier_sha256,
        "task_type": "classification",
        "domain": "tabular",
        "seed": seed,
        "goal": "standard",
        "norm": "linf",
        "eps": eps,
        "clip_bounds": [0.0, 1.0],
        "samples_requested": int(x.shape[0]),
        "samples_evaluated": int(x.shape[0]),
        "dataset_full_fingerprint": full_fp,
        "preprocessing": prep,
        "preprocessing_sha256": prep_sha,
        "thresholds": thresholds if thresholds is not None else {"min_clean_acc": 0.9, "min_robust_acc": 0.8},
        "required_pillars": list(ALL_FOUR_PILLARS) if include_all_four else ["evasion_and_anti_masking"],
        "executed_pillars": list(ALL_FOUR_PILLARS) if include_all_four else ["evasion_and_anti_masking"],
        "quantization_kind": quant_kind if include_all_four else "not_run",
        "quantization_evidence": q_ev if include_all_four else None,
        "pillar_protocols": pillar_protocols,
        "model_fingerprint": compute_model_fingerprint(model),
    }
    (run_dir / "protocol.json").write_text(json.dumps(proto, indent=2) + "\n", encoding="utf-8")
    return run_dir


# ---------------------------------------------------------------------------
# Policy review: strict quantization 3-way control + allow_warnings + regression thresholds
# ---------------------------------------------------------------------------


def test_p01_three_way_quantization_distinction_and_strict_policy(tmp_path: Path) -> None:
    x, y = _make_separable_data(40)
    model = _train_model(x, y)

    # Control 1: Plain FP32 TorchScript export MUST NOT be classified as real_quantized_artifact!
    fp32_ts_path = tmp_path / "plain_fp32.ts.pt"
    torch.jit.trace(model, x[:2]).save(str(fp32_ts_path))
    rep_fp32 = audit_quantization_shift(
        model, wrap_torchscript_model(fp32_ts_path), x, y, eps=0.02, attack_steps=2, square_queries=5, max_samples=16
    )
    assert rep_fp32.quantization_kind == "unquantized_deployment_artifact"
    assert rep_fp32.quantization_evidence["artifact_sha256"] is not None
    assert rep_fp32.quantization_evidence["quantization_ops_detected"] == []

    # Control 2: Simulated pure-PyTorch quantization wrapper -> simulated_quantization
    sim_q = make_simulated_quantized_model(model, bits=8, mode="weight_int")
    rep_sim = audit_quantization_shift(model, sim_q, x, y, eps=0.02, attack_steps=2, square_queries=5, max_samples=16)
    assert rep_sim.quantization_kind == "simulated_quantization"

    # Control 3: Real quantized qint8 TorchScript artifact (torch.ao.quantization.quantize_dynamic)
    torch.backends.quantized.engine = "qnnpack"
    q_mod = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
    q_ts_path = tmp_path / "real_qint8.ts.pt"
    torch.jit.script(q_mod).save(str(q_ts_path))
    rep_real = audit_quantization_shift(
        model, wrap_torchscript_model(q_ts_path), x, y, eps=0.02, attack_steps=2, square_queries=5, max_samples=16
    )
    assert rep_real.quantization_kind == "real_quantized_artifact"
    ev = rep_real.quantization_evidence
    assert ev["artifact_sha256"] is not None and len(ev["artifact_sha256"]) == 64
    assert ev["artifact_format"] == "torchscript"
    assert "qnnpack" in ev["backend"]
    assert ev["num_samples_evaluated"] == 16
    assert ev["quantization_ops_detected"] or any("qint" in p for p in ev["precision_evidence"])

    # Strict release policy require_real_quantization=True accepts ONLY Control 3!
    strict_pol = {"required_pillars": list(ALL_FOUR_PILLARS), "require_real_quantization": True}
    for kind, qev, expected in (
        ("unquantized_deployment_artifact", rep_fp32.quantization_evidence, "HOLD"),
        ("simulated_quantization", rep_sim.quantization_evidence, "HOLD"),
        ("real_quantized_artifact", rep_real.quantization_evidence, "PASS"),
    ):
        rdir = _write_synthetic_run(
            tmp_path / f"run_{kind}", model, x, y, include_all_four=True, quant_kind=kind, quant_evidence=qev
        )
        dec = review_evidence(rdir, strict_pol, signing_key="secret-test-key")
        assert dec["admission_decision"] == expected, (kind, dec["primary_reasons"])


def test_p01_allow_warnings_and_loose_vs_strict_regression_thresholds(tmp_path: Path) -> None:
    x, y = _make_separable_data(40)
    model = _train_model(x, y)

    # Same archive with 1 warning: toggle ONLY allow_warnings -> PASS vs HOLD
    warn_run = _write_synthetic_run(
        tmp_path / "warn_run", model, x, y, include_all_four=True, warnings=["small_sample_warning"]
    )
    dec_allow = review_evidence(
        warn_run, {"required_pillars": list(ALL_FOUR_PILLARS), "allow_warnings": True}, signing_key="secret-test-key"
    )
    dec_block = review_evidence(
        warn_run, {"required_pillars": list(ALL_FOUR_PILLARS), "allow_warnings": False}, signing_key="secret-test-key"
    )
    assert dec_allow["admission_decision"] == "PASS"
    assert dec_block["admission_decision"] == "HOLD"
    assert any("warnings_disallowed" in v for v in dec_block["policy_violations"])

    # Known delta (-0.015): loose regression threshold (0.03) -> PASS; strict (0.01) -> HOLD; missing -> HOLD
    reg_delta = {
        "passed": True,
        "deltas": {"worst_case_robust_acc_delta": -0.015, "clean_acc_delta": 0.0},
        "regressions": [],
        "tolerances": {"max_robust_regression": 0.05, "max_clean_regression": 0.05, "max_drift_increase": 0.1},
    }
    reg_run = _write_synthetic_run(
        tmp_path / "reg_run", model, x, y, include_all_four=True, regression_diff=reg_delta
    )
    dec_loose = review_evidence(
        reg_run,
        {"required_pillars": list(ALL_FOUR_PILLARS), "thresholds": {"max_robust_regression": 0.03}},
        signing_key="secret-test-key",
    )
    dec_strict = review_evidence(
        reg_run,
        {"required_pillars": list(ALL_FOUR_PILLARS), "thresholds": {"max_robust_regression": 0.01}},
        signing_key="secret-test-key",
    )
    assert dec_loose["admission_decision"] == "PASS"
    assert dec_strict["admission_decision"] == "HOLD"
    assert any("max_robust_regression" in f for f in dec_strict["threshold_failures"])

    # Missing regression measurement when policy requires max_robust_regression -> HOLD
    no_reg_run = _write_synthetic_run(tmp_path / "no_reg_run", model, x, y, include_all_four=True, regression_diff=None)
    dec_miss = review_evidence(
        no_reg_run,
        {"required_pillars": list(ALL_FOUR_PILLARS), "thresholds": {"max_robust_regression": 0.05}},
        signing_key="secret-test-key",
    )
    assert dec_miss["admission_decision"] == "HOLD"
    assert any("missing_regression_measurement" in f for f in dec_miss["threshold_failures"])


def test_p01_partial_policy_and_historical_hardened_archive(tmp_path: Path) -> None:
    x, y = _make_separable_data(40)
    model = _train_model(x, y)

    # Partial 1 PASS / 3 NOT_RUN under 4-pillar -> HOLD listing 3 gaps; under single-pillar -> scoped PASS
    partial_run = _write_synthetic_run(tmp_path / "partial_run", model, x, y, include_all_four=False)
    dec_hold = review_evidence(partial_run, {"required_pillars": list(ALL_FOUR_PILLARS)}, signing_key="secret-test-key")
    assert dec_hold["admission_decision"] == "HOLD"
    assert [m["pillar"] for m in dec_hold["missing_evidence"]] == [
        "poisoning_and_backdoor",
        "privacy_mia_and_extraction",
        "deployment_quantization_shift",
    ]
    dec_scoped = review_evidence(
        partial_run,
        {"policy_name": "evasion-only", "required_pillars": ["evasion_and_anti_masking"]},
        out_dir=tmp_path / "scoped_out",
        signing_key="secret-test-key",
    )
    assert dec_scoped["admission_decision"] == "PASS"
    assert dec_scoped["decision_scope"] == "scoped_subset"
    term_txt = format_review_terminal(dec_scoped)
    html_txt = Path(dec_scoped["saved_files"]["review_html"]).read_text(encoding="utf-8")
    json_obj = json.loads(Path(dec_scoped["saved_files"]["decision_json"]).read_text(encoding="utf-8"))
    for pname in ALL_FOUR_PILLARS:
        st = dec_scoped["pillars"][pname]["status"]
        assert json_obj["pillars"][pname]["status"] == st
        assert pname in term_txt and st in term_txt
        assert pname in html_txt and st in html_txt

    # Historical hardened dossier (+0.6875, regression PASS, evasion & privacy FAIL -> HOLD)
    reg = {"passed": True, "deltas": {"worst_case_robust_acc_delta": 0.6875, "clean_acc_delta": 0.0}, "regressions": []}
    h_run = _write_synthetic_run(
        tmp_path / "hist_run",
        model,
        x,
        y,
        include_all_four=True,
        evasion_pass=False,
        privacy_pass=False,
        quant_kind="simulated_quantization",
        regression_diff=reg,
    )
    dec_h = review_evidence(h_run, {"required_pillars": list(ALL_FOUR_PILLARS)})
    assert dec_h["admission_decision"] == "HOLD"
    assert dec_h["regression_diff"]["passed"] is True
    assert dec_h["regression_diff"]["deltas"]["worst_case_robust_acc_delta"] == pytest.approx(0.6875)
    assert "+0.6875" in format_review_terminal(dec_h) and "+0.6875" in render_review_html(dec_h)


# ---------------------------------------------------------------------------
# Asset intake: strict asset identity binding + sender vs recipient trust split
# ---------------------------------------------------------------------------


def test_p02_intake_parity_drl_rms_and_negative_controls(tmp_path: Path) -> None:
    x, y = _make_separable_data(40)
    model = _train_model(x, y)
    drop_dir = tmp_path / "drop"
    drop_dir.mkdir()
    torch.jit.trace(model, x[:2]).save(str(drop_dir / "customer_model.pt"))
    with torch.no_grad():
        ref_logits = model(x).numpy()
    eval_npz = tmp_path / "eval.npz"
    np.savez(eval_npz, x=x.numpy(), y=y.numpy(), reference_outputs=ref_logits)

    out_dir = tmp_path / "intake_out"
    assert cli_main(["intake", str(drop_dir), "--samples", str(eval_npz), "--out", str(out_dir), "--json"]) == 0
    rec = json.loads((out_dir / "intake.json").read_text(encoding="utf-8"))
    assert rec["intake_status"] == "READY"
    assert rec["admission_decision"] == "NOT_EVALUATED_INTAKE_ONLY"
    assert rec["clean_forward"]["reference_parity"]["passed"] is True

    # DRL frozen obs_rms_state differentiable contract
    rms_cfg = {"mode": "obs_rms_state", "obs_rms_state": {"mean": [0.2] * 8, "var": [0.5] * 8, "clip": 10.0}}
    wrapped, spec = build_preprocessing_wrapper(model, rms_cfg)
    assert spec["mode"] == "obs_rms_state"
    x_req = x[:4].clone().detach().requires_grad_(True)
    wrapped(x_req).sum().backward()
    assert x_req.grad is not None and torch.isfinite(x_req.grad).all() and x_req.grad.abs().sum().item() > 0.0

    # Negative controls: dual models, weights-only, missing onnxruntime, placeholder zeros, bad parity
    ambig = tmp_path / "ambig"
    ambig.mkdir()
    torch.jit.trace(model, x[:2]).save(str(ambig / "a.pt"))
    torch.jit.trace(model, x[:2]).save(str(ambig / "b.pt"))
    assert any("ambiguous_multiple_models" in r for r in inspect_assets(ambig, eval_npz)["rejection_reasons"])

    sd = tmp_path / "sd"
    sd.mkdir()
    torch.save(model.state_dict(), sd / "w.pt")
    assert any("unrecognized_weight_only_checkpoint" in r for r in inspect_assets(sd, eval_npz)["rejection_reasons"])

    od = tmp_path / "od"
    od.mkdir()
    (od / "m.onnx").write_bytes(b"fake")
    with mock.patch("wannado.adv.workspace.intake.wrap_onnx_model", side_effect=ImportError("no ort")):
        assert any("missing_optional_dependency:onnxruntime" in r for r in inspect_assets(od, eval_npz)["rejection_reasons"])

    zero_npz = tmp_path / "zeros.npz"
    np.savez(zero_npz, x=np.zeros((32, 8), dtype=np.float32), y=y[:32].numpy())
    assert any("placeholder_samples" in r for r in inspect_assets(drop_dir, zero_npz)["rejection_reasons"])


def test_p02_asset_identity_binding_and_sender_vs_recipient_trust_separation(tmp_path: Path) -> None:
    x, y = _make_separable_data(40, seed=12)
    model_a = _train_model(x, y, seed=1)
    model_b = _train_model(x, y, seed=2)
    key = "r2-identity-key"

    eval_npz = tmp_path / "eval.npz"
    np.savez(eval_npz, x=x.numpy(), y=y.numpy())
    in_ok_dir = tmp_path / "in_ok"
    inspect_assets(model_a, eval_npz, out_dir=in_ok_dir)

    run_a = _write_synthetic_run(tmp_path / "run_a", model_a, x, y, include_all_four=True, signing_key=key)
    pol_id = {"required_pillars": list(ALL_FOUR_PILLARS), "require_asset_identity": True}

    # Positive: matching intake + moved pack -> recipient_verified_decision == PASS, asset_identity_verified == True
    pack_id = tmp_path / "pack_id"
    build_receipt_pack(run_a, pack_id, policy=pol_id, signing_key=key, intake_path=in_ok_dir / "intake.json")
    moved_id = tmp_path / "moved_pack_id"
    shutil.move(str(pack_id), str(moved_id))
    v_signed = verify_receipt(moved_id, signing_key=key, require_signature=True, require_asset_identity=True)
    assert v_signed["valid"] is True
    assert v_signed["signature_valid"] is True
    assert v_signed["asset_identity_verified"] is True
    assert v_signed["model_identity_level"] == "state_dict_only_in_memory"
    assert v_signed["internal_identity_consistency"] == "state_dict_only_and_protocol_consistent"
    assert v_signed["recipient_authenticated_identity"] == "AUTHENTICATED_STATE_DICT_ONLY"
    assert v_signed["recipient_verified_decision"] == "PASS"
    assert "认证有效 / 准入 PASS" in format_receipt_verify_terminal(v_signed)
    assert "仅状态一致" in format_receipt_verify_terminal(v_signed)

    # Digest-only (no signing key): MUST NOT say "签名有效", recipient decision is UNAUTHENTICATED_DIGEST_ONLY
    v_digest = verify_receipt(moved_id, signing_key=None, require_signature=False)
    assert v_digest["valid"] is True
    assert v_digest["signature_valid"] is None
    assert v_digest["sender_claimed_decision"] == "PASS"
    assert v_digest["recipient_verified_decision"] == "UNAUTHENTICATED_DIGEST_ONLY"
    assert v_digest["internal_asset_identity_consistent"] is True
    assert v_digest["recipient_authenticated_identity"] == "UNAUTHENTICATED_DIGEST_ONLY"
    assert v_digest["asset_identity_verified"] is False
    term_digest = format_receipt_verify_terminal(v_digest)
    assert "签名有效" not in term_digest
    assert "未验证" in term_digest

    # Wrong key: recipient_verified_decision MUST be UNTRUSTED, model_risk UNKNOWN!
    v_wrong = verify_receipt(moved_id, signing_key="bad-key")
    assert v_wrong["valid"] is False
    assert v_wrong["sender_claimed_decision"] == "PASS"
    assert v_wrong["recipient_verified_decision"] == "UNTRUSTED"
    assert v_wrong["recipient_authenticated_identity"] == "UNTRUSTED"
    assert v_wrong["internal_asset_identity_consistent"] is True
    assert v_wrong["asset_identity_verified"] is False
    assert v_wrong["model_risk"] == "UNKNOWN"
    assert "UNTRUSTED" in format_receipt_verify_terminal(v_wrong)

    # Negative controls on asset identity mismatch (model, samples, preprocessing, run protocol)
    in_bad_model = tmp_path / "in_bad_model"
    inspect_assets(model_b, eval_npz, out_dir=in_bad_model)
    with pytest.raises(ValueError, match="asset_identity_mismatch:model"):
        build_receipt_pack(run_a, tmp_path / "p_bad_m", policy=pol_id, signing_key=key, intake_path=in_bad_model / "intake.json")

    x_alt, y_alt = _make_separable_data(40, seed=99)
    alt_npz = tmp_path / "alt.npz"
    np.savez(alt_npz, x=x_alt.numpy(), y=y_alt.numpy())
    in_bad_samples = tmp_path / "in_bad_samples"
    inspect_assets(model_a, alt_npz, out_dir=in_bad_samples)
    with pytest.raises(ValueError, match="asset_identity_mismatch:samples_and_labels"):
        build_receipt_pack(run_a, tmp_path / "p_bad_s", policy=pol_id, signing_key=key, intake_path=in_bad_samples / "intake.json")

    in_bad_prep = tmp_path / "in_bad_prep"
    inspect_assets(model_a, eval_npz, preprocessing={"mode": "mean_std", "mean": [0.5] * 8, "std": [0.5] * 8}, out_dir=in_bad_prep)
    with pytest.raises(ValueError, match="asset_identity_mismatch:preprocessing"):
        build_receipt_pack(run_a, tmp_path / "p_bad_p", policy=pol_id, signing_key=key, intake_path=in_bad_prep / "intake.json")

    # Conflicting run protocol override rejected
    with pytest.raises(ValueError, match="run_protocol_mismatch"):
        build_receipt_pack(run_a, tmp_path / "p_bad_proto", policy=pol_id, protocol={"seed": 999}, signing_key=key)


# ---------------------------------------------------------------------------
# Receipt comparison: split comparable / regression_passed / formal_improvement_claim + pillar protocols
# ---------------------------------------------------------------------------


def test_p03_three_way_verdict_split_and_pillar_level_incomparability(tmp_path: Path) -> None:
    x300, y300 = _make_separable_data(300, seed=11)
    model_base = _train_model(x300[:64], y300[:64], seed=1)
    model_slight_drop = _train_model(x300[:64], y300[:64], seed=2)
    model_better = _train_model(x300[:64], y300[:64], seed=3)
    key = "r2-cmp-key"
    pol = {"required_pillars": list(ALL_FOUR_PILLARS)}

    r_base = _write_synthetic_run(tmp_path / "r_base", model_base, x300, y300, robust_acc=0.85, signing_key=key)
    r_slight = _write_synthetic_run(tmp_path / "r_slight", model_slight_drop, x300, y300, robust_acc=0.84, signing_key=key)
    r_better = _write_synthetic_run(tmp_path / "r_better", model_better, x300, y300, robust_acc=0.94, signing_key=key)
    r_hold = _write_synthetic_run(tmp_path / "r_hold", model_better, x300, y300, evasion_pass=False, robust_acc=0.98, signing_key=key)

    p_base, p_slight, p_better, p_hold = (tmp_path / n for n in ("p_base", "p_slight", "p_better", "p_hold"))
    for r, p in ((r_base, p_base), (r_slight, p_slight), (r_better, p_better), (r_hold, p_hold)):
        build_receipt_pack(r, p, policy=pol, signing_key=key)

    # 1. Self-comparison: comparable=True, regression_passed=True, formal_improvement_claim=False!
    cmp_self = compare_receipts(p_base, p_base, signing_key=key)
    assert cmp_self["comparable"] is True
    assert cmp_self["regression_passed"] is True
    assert cmp_self["formal_improvement_claim"] is False
    assert cmp_self["deltas"]["worst_case_robust_acc_delta"] == 0.0
    term_self = format_receipt_compare_terminal(cmp_self)
    assert "Comparable             : True" in term_self
    assert "Regression Passed      : True" in term_self
    assert "Formal Improvement     : False" in term_self

    # 2. Slight drop (-0.01 within 0.02 tolerance): comparable=True, regression_passed=True, improvement=False!
    cmp_slight = compare_receipts(p_base, p_slight, signing_key=key, max_robust_regression=0.02)
    assert cmp_slight["comparable"] is True
    assert cmp_slight["regression_passed"] is True
    assert cmp_slight["formal_improvement_claim"] is False
    assert cmp_slight["deltas"]["worst_case_robust_acc_delta"] == pytest.approx(-0.01)

    # 3. Genuine gain (+0.09 >= min_gain=0.02) on PASS candidate -> formal_improvement_claim=True!
    #    Comparable scope = all 4 pillars; improvement scope = ONLY evasion_and_anti_masking!
    cmp_gain = compare_receipts(
        p_base, p_better, signing_key=key, improvement_criteria={"metric": "worst_case_robust_acc", "direction": "higher", "min_gain": 0.02}
    )
    assert cmp_gain["comparable"] is True
    assert set(cmp_gain["comparable_pillars"]) == set(ALL_FOUR_PILLARS)
    assert cmp_gain["regression_passed"] is True
    assert cmp_gain["formal_improvement_claim"] is True
    assert cmp_gain["improvement"]["scope"] == ["evasion_and_anti_masking"]
    assert set(cmp_gain["improvement"]["unclaimed_comparable_pillars"]) == set(ALL_FOUR_PILLARS) - {"evasion_and_anti_masking"}
    assert cmp_gain["improvement"]["criteria_source"] == "recipient_specified_at_compare"
    assert cmp_gain["improvement"]["criteria_frozen_before_measurement"] is False

    # 3b. Same packs WITHOUT signing key (digest-only): keeps descriptive deltas, formal_improvement_claim MUST be False!
    cmp_nokey = compare_receipts(
        p_base, p_better, signing_key=None, improvement_criteria={"metric": "worst_case_robust_acc", "direction": "higher", "min_gain": 0.02}
    )
    assert cmp_nokey["comparable"] is True
    assert cmp_nokey["deltas"]["worst_case_robust_acc_delta"] == pytest.approx(0.09)
    assert cmp_nokey["formal_improvement_claim"] is False
    assert cmp_nokey["improvement"]["scope"] == []
    assert "unauthenticated_receipt_trust" in cmp_nokey["improvement"]["reason"]

    # 4. Higher robust_acc on HOLD candidate -> CANNOT claim formal improvement!
    cmp_hold = compare_receipts(p_base, p_hold, signing_key=key)
    assert cmp_hold["comparable"] is True
    assert cmp_hold["formal_improvement_claim"] is False
    assert cmp_hold["candidate_admission_decision"] == "HOLD"

    # 5. Pillar-level & policy & quant-kind & sample #257 incomparability controls
    x300_mut257 = x300.clone()
    x300_mut257[256, 0] = float((x300_mut257[256, 0] + 0.12345) % 1.0)
    r_mut257 = _write_synthetic_run(tmp_path / "r_mut257", model_better, x300_mut257, y300, signing_key=key)
    p_mut257 = tmp_path / "p_mut257"
    build_receipt_pack(r_mut257, p_mut257, policy=pol, signing_key=key)
    assert compare_receipts(p_base, p_mut257, signing_key=key)["status"] == "INCOMPARABLE"

    # Change ONLY privacy member_data (while main 300 eval samples stay identical!) -> INCOMPARABLE on privacy pillar!
    alt_mem = _make_separable_data(32, seed=777)
    r_mem = _write_synthetic_run(tmp_path / "r_mem", model_better, x300, y300, member_data_override=alt_mem, signing_key=key)
    p_mem = tmp_path / "p_mem"
    build_receipt_pack(r_mem, p_mem, policy=pol, signing_key=key)
    cmp_mem = compare_receipts(p_base, p_mem, signing_key=key)
    assert cmp_mem["status"] == "INCOMPARABLE"
    assert "privacy_mia_and_extraction" in cmp_mem["affected_incomparable_pillars"]

    # Change ONLY quantization_kind (real -> simulated) -> INCOMPARABLE on quantization pillar!
    r_simq = _write_synthetic_run(tmp_path / "r_simq", model_better, x300, y300, quant_kind="simulated_quantization", signing_key=key)
    p_simq = tmp_path / "p_simq"
    build_receipt_pack(r_simq, p_simq, policy=pol, signing_key=key)
    cmp_simq = compare_receipts(p_base, p_simq, signing_key=key)
    assert cmp_simq["status"] == "INCOMPARABLE"
    assert "deployment_quantization_shift" in cmp_simq["affected_incomparable_pillars"]

    # Change ONLY release policy (allow_warnings=True -> False) -> INCOMPARABLE!
    p_pol_diff = tmp_path / "p_pol_diff"
    build_receipt_pack(r_better, p_pol_diff, policy={"required_pillars": list(ALL_FOUR_PILLARS), "allow_warnings": False}, signing_key=key)
    cmp_pol = compare_receipts(p_base, p_pol_diff, signing_key=key)
    assert cmp_pol["status"] == "INCOMPARABLE"
    assert any("release_policy" in r for r in cmp_pol["incomparable_reasons"])

    # Change executed pillars (4 -> 1) -> INCOMPARABLE!
    r_1p = _write_synthetic_run(tmp_path / "r_1p", model_better, x300, y300, include_all_four=False, signing_key=key)
    p_1p = tmp_path / "p_1p"
    build_receipt_pack(r_1p, p_1p, policy={"required_pillars": ["evasion_and_anti_masking"]}, signing_key=key)
    assert compare_receipts(p_base, p_1p, signing_key=key)["status"] == "INCOMPARABLE"


def test_p03_verify_gate_emits_300_sample_protocol_and_cli_parity(tmp_path: Path) -> None:
    x300, y300 = _make_separable_data(300, seed=5)
    model = _train_model(x300[:64], y300[:64], seed=3)
    ts_path = tmp_path / "client_300.pt"
    torch.jit.trace(model, x300[:2]).save(str(ts_path))
    ts_adapter = wrap_torchscript_model(ts_path)
    eval_npz = tmp_path / "eval_300.npz"
    np.savez(eval_npz, x=x300.numpy(), y=y300.numpy())
    intake_dir = tmp_path / "intake_300"
    in_rec = inspect_assets(ts_path, eval_npz, out_dir=intake_dir)
    assert in_rec["intake_status"] == "READY"

    out1 = tmp_path / "verify_300_a"
    out2 = tmp_path / "verify_300_b"
    x300_b = x300.clone()
    x300_b[256, 0] = float((x300_b[256, 0] + 0.2) % 1.0)

    rep1 = verify_robustness_gate(
        model_or_fn=ts_adapter, x=x300, y=y300, eps=0.05, norm="linf", clip_bounds=(0.0, 1.0),
        goal="sanity", samples=300, sweep_curve=False, seed=42, out_dir=out1,
    )
    rep2 = verify_robustness_gate(
        model_or_fn=ts_adapter, x=x300_b, y=y300, eps=0.05, norm="linf", clip_bounds=(0.0, 1.0),
        goal="sanity", samples=300, sweep_curve=False, seed=42, out_dir=out2,
    )
    assert rep1.protocol is not None and rep2.protocol is not None
    assert rep1.protocol["dossier_sha256"] == rep1.dossier["dossier_sha256"]
    assert rep1.protocol["dataset_full_fingerprint"]["num_samples_hashed"] == 300
    assert (
        in_rec["samples"]["full_dataset_fingerprint"]["sha256"]
        == rep1.protocol["dataset_full_fingerprint"]["sha256"]
    )
    assert rep1.protocol["dataset_full_fingerprint"]["sha256"] != rep2.protocol["dataset_full_fingerprint"]["sha256"]

    pol_path = tmp_path / "evasion_pol.json"
    pol_path.write_text(
        json.dumps({"required_pillars": ["evasion_and_anti_masking"], "require_asset_identity": True}),
        encoding="utf-8",
    )
    p1 = tmp_path / "cli_pack_1"
    p2 = tmp_path / "cli_pack_2"
    with mock.patch.dict(os.environ, {"ADV_REVIEW_KEY": "cli-secret-123"}):
        assert (
            cli_main(
                [
                    "review",
                    str(out1),
                    "--policy",
                    str(pol_path),
                    "--intake",
                    str(intake_dir / "intake.json"),
                ]
            )
            == 0
        )
        assert (
            cli_main(
                [
                    "receipt",
                    "pack",
                    str(out1),
                    "--out",
                    str(p1),
                    "--policy",
                    str(pol_path),
                    "--intake",
                    str(intake_dir / "intake.json"),
                    "--require-asset-identity",
                    "--key-env",
                    "ADV_REVIEW_KEY",
                ]
            )
            == 0
        )
        pol_noid_path = tmp_path / "evasion_pol_noid.json"
        pol_noid_path.write_text(json.dumps({"required_pillars": ["evasion_and_anti_masking"]}), encoding="utf-8")
        assert cli_main(["receipt", "pack", str(out2), "--out", str(p2), "--policy", str(pol_noid_path), "--key-env", "ADV_REVIEW_KEY"]) == 0
        assert (
            cli_main(
                [
                    "receipt",
                    "verify",
                    str(p1),
                    "--key-env",
                    "ADV_REVIEW_KEY",
                    "--require-signature",
                    "--require-asset-identity",
                ]
            )
            == 0
        )
        assert cli_main(["receipt", "compare", str(p1), str(p2), "--key-env", "ADV_REVIEW_KEY"]) == 2


# ---------------------------------------------------------------------------
# Narrow improvement scope + trust inheritance, runtime file identity, and strict quant evidence
# ---------------------------------------------------------------------------


def test_r3_item1_frozen_vs_recipient_criteria_and_terminal_json_parity(tmp_path: Path) -> None:
    x, y = _make_separable_data(64, seed=21)
    m_base = _train_model(x, y, seed=1)
    m_cand = _train_model(x, y, seed=2)
    key = "r3-frozen-key"

    # 1) Post-run pack-time policy ONLY (native run had NO pre-measurement criteria) -> pack_time_policy, frozen=False!
    r_base = _write_synthetic_run(tmp_path / "r_base", m_base, x, y, robust_acc=0.70, signing_key=key)
    r_cand = _write_synthetic_run(tmp_path / "r_cand", m_cand, x, y, robust_acc=0.95, signing_key=key)
    pol_pack_time = {
        "policy_name": "pack-time-improvement-pol",
        "required_pillars": list(ALL_FOUR_PILLARS),
        "improvement_criteria": {"metric": "robust_acc", "min_gain": 0.05},
    }
    p_base = tmp_path / "p_base"
    p_cand = tmp_path / "p_cand"
    build_receipt_pack(r_base, p_base, policy=pol_pack_time, signing_key=key)
    build_receipt_pack(r_cand, p_cand, policy=pol_pack_time, signing_key=key)

    cmp_pack = compare_receipts(p_base, p_cand, signing_key=key)
    assert cmp_pack["comparable"] is True
    assert set(cmp_pack["comparable_pillars"]) == set(ALL_FOUR_PILLARS)
    assert cmp_pack["regression_evaluated_pillars"] == ["evasion_and_anti_masking"]
    assert set(cmp_pack["comparable_without_relative_regression_pillars"]) == {
        "poisoning_and_backdoor",
        "privacy_mia_and_extraction",
        "deployment_quantization_shift",
    }
    assert cmp_pack["formal_improvement_claim"] is True
    assert cmp_pack["improvement"]["scope"] == ["evasion_and_anti_masking"]
    assert cmp_pack["improvement"]["criteria_source"] == "pack_time_policy"
    assert cmp_pack["improvement"]["criteria_origin_stage"] == "pack_time"
    assert cmp_pack["improvement"]["criteria_frozen_before_measurement"] is False
    term = format_receipt_compare_terminal(cmp_pack)
    assert "pack_time_policy (origin_stage=pack_time, frozen_before_measurement=False)" in term
    assert "Improvement Scope         : evasion_and_anti_masking" in term
    assert "协议可比，未评相对退化" in term
    assert "non-regressed" not in term

    # 2) Without signing key -> descriptive delta preserved, formal improvement False
    cmp_unsigned = compare_receipts(p_base, p_cand, signing_key=None)
    assert cmp_unsigned["comparable"] is True
    assert cmp_unsigned["deltas"]["worst_case_robust_acc_delta"] == pytest.approx(0.25)
    assert cmp_unsigned["formal_improvement_claim"] is False
    assert cmp_unsigned["trust_status"]["both_authenticated_signed"] is False
    assert "Formal Improvement     : False" in format_receipt_compare_terminal(cmp_unsigned)

    # 3) Genuine pre-measurement run-bound criteria (bound BEFORE measurement starts via verify_robustness_gate)
    x40, y40 = _make_separable_data(40, seed=22)
    weak_net = _TinyClassifier(seed=11).eval()
    strong_net = _train_model(x40, y40, seed=12, epochs=45)
    pre_crit = {"metric": "robust_acc", "min_gain": 0.05}
    run_pre_base = tmp_path / "run_pre_base"
    run_pre_cand = tmp_path / "run_pre_cand"
    verify_robustness_gate(
        model_or_fn=weak_net,
        x=x40,
        y=y40,
        eps=0.05,
        norm="linf",
        clip_bounds=(0.0, 1.0),
        goal="sanity",
        samples=40,
        sweep_curve=False,
        seed=42,
        out_dir=run_pre_base,
        improvement_criteria=pre_crit,
        signing_key=key,
    )
    verify_robustness_gate(
        model_or_fn=strong_net,
        x=x40,
        y=y40,
        eps=0.05,
        norm="linf",
        clip_bounds=(0.0, 1.0),
        goal="sanity",
        samples=40,
        sweep_curve=False,
        seed=42,
        out_dir=run_pre_cand,
        improvement_criteria=pre_crit,
        signing_key=key,
    )
    # Confirm native protocol.json AND conformity_dossier.json both carry the pre-measurement binding!
    native_proto = json.loads((run_pre_cand / "protocol.json").read_text(encoding="utf-8"))
    native_doss = json.loads((run_pre_cand / "conformity_dossier.json").read_text(encoding="utf-8"))
    assert native_proto["pre_measurement_improvement_criteria"]["binding_stage"] == "pre_measurement"
    assert (
        native_proto["pre_measurement_improvement_criteria"]["criteria_sha256"]
        == native_doss["pre_measurement_criteria"]["criteria_sha256"]
    )
    assert (
        native_doss["pre_measurement_criteria"]["bound_before_measurement_at_utc"]
        <= native_doss["generated_at_utc"]
    )

    pol_1p = {"policy_name": "evasion-only", "required_pillars": ["evasion_and_anti_masking"]}
    p_pre_base = tmp_path / "p_pre_base"
    p_pre_cand = tmp_path / "p_pre_cand"
    build_receipt_pack(run_pre_base, p_pre_base, policy=pol_1p, signing_key=key)
    build_receipt_pack(run_pre_cand, p_pre_cand, policy=pol_1p, signing_key=key)

    cmp_pre = compare_receipts(p_pre_base, p_pre_cand, signing_key=key)
    assert cmp_pre["comparable"] is True
    assert cmp_pre["improvement"]["criteria_source"] == "pre_measurement_run_bound"
    assert cmp_pre["improvement"]["criteria_origin_stage"] == "pre_measurement"
    assert cmp_pre["improvement"]["criteria_frozen_before_measurement"] is True
    assert cmp_pre["improvement"]["pre_measurement_criteria_sha256"] == native_proto["improvement_criteria_sha256"]
    assert "pre_measurement_run_bound (origin_stage=pre_measurement, frozen_before_measurement=True)" in (
        format_receipt_compare_terminal(cmp_pre)
    )

    # 4) Compare-time override over pre-measurement criteria -> frozen=False!
    cmp_override = compare_receipts(
        p_pre_base, p_pre_cand, signing_key=key, improvement_criteria={"metric": "robust_acc", "min_gain": 0.10}
    )
    assert cmp_override["improvement"]["criteria_source"] == "recipient_override_at_compare"
    assert cmp_override["improvement"]["criteria_origin_stage"] == "compare_time"
    assert cmp_override["improvement"]["criteria_frozen_before_measurement"] is False


def test_r3_item2_runtime_file_identity_same_weights_diff_graph_and_in_memory(tmp_path: Path) -> None:
    x, y = _make_separable_data(40, seed=33)
    base_net = _train_model(x, y, seed=7)
    key = "r3-file-id-key"

    class GraphA(nn.Module):
        def __init__(self, net: nn.Module) -> None:
            super().__init__()
            self.net = net

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return self.net(inp)

    class GraphB(nn.Module):
        def __init__(self, net: nn.Module) -> None:
            super().__init__()
            self.net = net

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            # Identical state_dict weights, different forward computation graph!
            return self.net(inp) * 1.5 + 0.25

    ga = GraphA(base_net).eval()
    gb = GraphB(base_net).eval()
    assert compute_model_fingerprint(ga)["state_sha256"] == compute_model_fingerprint(gb)["state_sha256"]

    pt_a = tmp_path / "model_graph_a.pt"
    pt_a_renamed = tmp_path / "model_graph_a_renamed_copy.pt"
    pt_b = tmp_path / "model_graph_b_same_weights.pt"
    torch.jit.trace(ga, x[:2]).save(str(pt_a))
    shutil.copyfile(pt_a, pt_a_renamed)
    torch.jit.trace(gb, x[:2]).save(str(pt_b))

    ad_a = wrap_torchscript_model(pt_a)
    ad_a_renamed = wrap_torchscript_model(pt_a_renamed)
    ad_b = wrap_torchscript_model(pt_b)

    fp_a = compute_model_fingerprint(ad_a)
    fp_a_ren = compute_model_fingerprint(ad_a_renamed)
    fp_b = compute_model_fingerprint(ad_b)
    assert fp_a["file_sha256"] == fp_a_ren["file_sha256"]
    assert fp_a["state_sha256"] == fp_b["state_sha256"]
    assert fp_a["file_sha256"] != fp_b["file_sha256"]

    eval_npz = tmp_path / "eval_40.npz"
    np.savez(eval_npz, x=x.numpy(), y=y.numpy())
    in_a = tmp_path / "intake_a"
    in_b = tmp_path / "intake_b"
    in_mem = tmp_path / "intake_mem"
    inspect_assets(pt_a_renamed, eval_npz, out_dir=in_a)
    inspect_assets(pt_b, eval_npz, out_dir=in_b)
    inspect_assets(ga, eval_npz, out_dir=in_mem)

    # Real verify run using pt_a
    run_a = tmp_path / "run_graph_a"
    verify_robustness_gate(
        model_or_fn=ad_a, x=x, y=y, eps=0.05, norm="linf", clip_bounds=(0.0, 1.0),
        goal="sanity", samples=40, sweep_curve=False, seed=42, out_dir=run_a,
    )
    strict_file_pol = {"required_pillars": ["evasion_and_anti_masking"], "require_file_identity": True}

    # 1) Same bytes renamed -> PASSES strict file identity!
    p_ok = tmp_path / "pack_file_ok"
    build_receipt_pack(run_a, p_ok, policy=strict_file_pol, intake_path=in_a / "intake.json", signing_key=key)
    v_ok = verify_receipt(p_ok, signing_key=key, require_signature=True, require_file_identity=True)
    assert v_ok["valid"] is True
    assert v_ok["model_identity_level"] == "file_bytes_verified"
    assert v_ok["recipient_authenticated_identity"] == "AUTHENTICATED_FILE_IDENTITY"
    assert v_ok["asset_identity_binding"]["intake_file_sha256"] == fp_a["file_sha256"]
    assert v_ok["asset_identity_binding"]["runtime_file_sha256"] == fp_a["file_sha256"]

    # 2) Same weights, different forward graph -> REJECTED under strict file identity!
    with pytest.raises(ValueError, match="asset_identity_mismatch:model_file_sha256"):
        build_receipt_pack(run_a, tmp_path / "pack_diff_graph", policy=strict_file_pol, intake_path=in_b / "intake.json", signing_key=key)

    # 3) In-memory model only -> explicitly "state_dict_only_in_memory", rejected under require_file_identity=True!
    run_mem = tmp_path / "run_in_memory"
    verify_robustness_gate(
        model_or_fn=ga, x=x, y=y, eps=0.05, norm="linf", clip_bounds=(0.0, 1.0),
        goal="sanity", samples=40, sweep_curve=False, seed=42, out_dir=run_mem,
    )
    with pytest.raises(ValueError, match="asset_identity_mismatch:in_memory_state_only"):
        build_receipt_pack(run_mem, tmp_path / "pack_mem_strict", policy=strict_file_pol, intake_path=in_mem / "intake.json", signing_key=key)

    # Under non-file asset identity, in-memory succeeds and explicitly reports state_dict_only_in_memory
    p_mem = tmp_path / "pack_mem_state"
    build_receipt_pack(
        run_mem,
        p_mem,
        policy={"required_pillars": ["evasion_and_anti_masking"], "require_asset_identity": True},
        intake_path=in_mem / "intake.json",
        signing_key=key,
    )
    v_mem = verify_receipt(p_mem, signing_key=key, require_signature=True)
    assert v_mem["valid"] is True
    assert v_mem["model_identity_level"] == "state_dict_only_in_memory"
    assert v_mem["recipient_authenticated_identity"] == "AUTHENTICATED_STATE_DICT_ONLY"
    assert "仅状态一致" in format_receipt_verify_terminal(v_mem)


def test_r3_item3_strict_quantization_rejects_name_spoofing_and_missing_onnx_parser(tmp_path: Path) -> None:
    from wannado.adv.adapters.deployment import OnnxModelAdapter, inspect_quantized_artifact

    x, y = _make_separable_data(40, seed=44)

    class QuantizedInt8FakeNet(nn.Module):
        """FP32 model whose class & submodule names intentionally mimic quantized naming."""

        def __init__(self) -> None:
            super().__init__()
            self.quant_linear = nn.Linear(8, 16)
            self.packed_params_fake = nn.Linear(16, 2)

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return self.packed_params_fake(torch.relu(self.quant_linear(inp)))

    fake_fp32 = QuantizedInt8FakeNet().eval()
    fake_pt = tmp_path / "fake_quant_named_fp32.pt"
    torch.jit.trace(fake_fp32, x[:2]).save(str(fake_pt))
    fake_ad = wrap_torchscript_model(fake_pt)

    ev_fake = inspect_quantized_artifact(fake_ad, num_samples_evaluated=40)
    assert ev_fake["quantization_kind"] == "unquantized_deployment_artifact"
    assert ev_fake["quantization_ops_detected"] == []
    assert ev_fake["observed_low_precision_dtypes"] == []
    assert ev_fake["evidence_sufficient"] is False

    # Strict policy rejects spoofed-name FP32 export
    r_fake = _write_synthetic_run(
        tmp_path / "r_fake_name", fake_fp32, x, y, quant_kind=ev_fake["quantization_kind"], quant_evidence=ev_fake
    )
    strict_q_pol = {"required_pillars": list(ALL_FOUR_PILLARS), "require_real_quantization": True}
    rev_fake = review_evidence(r_fake, strict_q_pol)
    assert rev_fake["admission_decision"] == "HOLD"

    # Real qnnpack qint8 TorchScript directly observes torch.qint8 & quantized::linear_dynamic -> PASS!
    torch.backends.quantized.engine = "qnnpack"
    real_base = _train_model(x, y, seed=9)
    mq = torch.ao.quantization.quantize_dynamic(real_base, {nn.Linear}, dtype=torch.qint8)
    real_pt = tmp_path / "real_qint8_r3.pt"
    torch.jit.script(mq).save(str(real_pt))
    ev_real = inspect_quantized_artifact(wrap_torchscript_model(real_pt), num_samples_evaluated=40)
    assert ev_real["quantization_kind"] == "real_quantized_artifact"
    assert "torch.qint8" in ev_real["observed_low_precision_dtypes"]
    assert any(op.startswith("quantized::") for op in ev_real["quantization_ops_detected"])
    assert ev_real["evidence_sufficient"] is True

    # ONNX without optional `onnx` parser: raw file containing literal "QuantizeLinear" bytes -> insufficient evidence -> HOLD!
    spoof_onnx = tmp_path / "spoof_strings.onnx"
    spoof_onnx.write_bytes(b"header QuantizeLinear DequantizeLinear QLinearMatMul footer")

    class _DummyIO:
        def __init__(self, name: str, t: str) -> None:
            self.name = name
            self.type = t

    class _DummySession:
        def get_inputs(self) -> list[_DummyIO]:
            return [_DummyIO("x", "tensor(float)")]

        def get_outputs(self) -> list[_DummyIO]:
            return [_DummyIO("logits", "tensor(float)")]

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

    dummy_onnx_ad = OnnxModelAdapter.__new__(OnnxModelAdapter)
    dummy_onnx_ad.model_path = spoof_onnx
    dummy_onnx_ad.session = _DummySession()

    real_import = __import__

    def _block_onnx(name: str, *args: object, **kwargs: object) -> object:
        if name == "onnx":
            raise ImportError("onnx not installed")
        return real_import(name, *args, **kwargs)

    with mock.patch("builtins.__import__", side_effect=_block_onnx):
        ev_no_onnx = inspect_quantized_artifact(dummy_onnx_ad, num_samples_evaluated=40)
    assert ev_no_onnx["quantization_kind"] == "insufficient_quantization_evidence"
    assert ev_no_onnx["quantization_ops_detected"] == []
    assert ev_no_onnx["evidence_sufficient"] is False

    r_no_onnx = _write_synthetic_run(
        tmp_path / "r_no_onnx", real_base, x, y, quant_kind=ev_no_onnx["quantization_kind"], quant_evidence=ev_no_onnx
    )
    rev_no_onnx = review_evidence(r_no_onnx, strict_q_pol)
    assert rev_no_onnx["admission_decision"] == "HOLD"
    assert "证据不足" in rev_no_onnx["primary_reason"]


# ---------------------------------------------------------------------------
# Load-bound file identity (TOCTOU resistance) + output-traceable quantization verification
# ---------------------------------------------------------------------------


def test_r4_p02_toctou_overwrite_after_load_never_certifies_overwritten_graph(tmp_path: Path) -> None:
    x, y = _make_separable_data(40, seed=51)
    base_net = _train_model(x, y, seed=13)
    key = "r4-toctou-key"

    class GraphA(nn.Module):
        def __init__(self, net: nn.Module) -> None:
            super().__init__()
            self.net = net

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return self.net(inp)

    class GraphB(nn.Module):
        def __init__(self, net: nn.Module) -> None:
            super().__init__()
            self.net = net

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return self.net(inp) * 2.0 - 0.5

    ga = GraphA(base_net).eval()
    gb = GraphB(base_net).eval()

    orig_a = tmp_path / "orig_a.pt"
    orig_b = tmp_path / "orig_b.pt"
    mutable_path = tmp_path / "deployed_model.pt"
    torch.jit.trace(ga, x[:2]).save(str(orig_a))
    torch.jit.trace(gb, x[:2]).save(str(orig_b))
    shutil.copyfile(orig_a, mutable_path)
    sha_a = hashlib.sha256(orig_a.read_bytes()).hexdigest()
    sha_b = hashlib.sha256(orig_b.read_bytes()).hexdigest()
    assert sha_a != sha_b

    # Step 1: Load Graph A from mutable_path (bytes hashed & loaded ONCE in memory)
    adapter_a = wrap_torchscript_model(mutable_path)
    assert adapter_a.loaded_file_sha256 == sha_a

    # Step 2: Simulate TOCTOU deployment overwrite on the SAME path with same-weights Graph B BEFORE verify!
    shutil.copyfile(orig_b, mutable_path)
    assert hashlib.sha256(mutable_path.read_bytes()).hexdigest() == sha_b

    # Step 3: Run verification on adapter_a -> dossier & native protocol MUST still bind sha_a (bound_at=model_load)!
    run_toctou = tmp_path / "run_toctou"
    verify_robustness_gate(
        model_or_fn=adapter_a,
        x=x,
        y=y,
        eps=0.05,
        norm="linf",
        clip_bounds=(0.0, 1.0),
        goal="sanity",
        samples=40,
        sweep_curve=False,
        seed=42,
        out_dir=run_toctou,
        signing_key=key,
    )
    proto = json.loads((run_toctou / "protocol.json").read_text(encoding="utf-8"))
    doss = json.loads((run_toctou / "conformity_dossier.json").read_text(encoding="utf-8"))
    assert proto["model_file_sha256"] == sha_a
    assert proto["model_loaded_file_sha256"] == sha_a
    assert proto["model_identity_bound_at"] == "model_load"
    assert doss["model_fingerprint"]["file_sha256"] == sha_a
    assert doss["model_fingerprint"]["identity_bound_at"] == "model_load"

    # Step 4: Intake B (from mutated path) vs Intake A (original archive)
    eval_npz = tmp_path / "eval_toctou.npz"
    np.savez(eval_npz, x=x.numpy(), y=y.numpy())
    in_b = tmp_path / "intake_b"
    in_a = tmp_path / "intake_a"
    inspect_assets(mutable_path, eval_npz, out_dir=in_b)
    inspect_assets(orig_a, eval_npz, out_dir=in_a)
    strict_pol = {"required_pillars": ["evasion_and_anti_masking"], "require_file_identity": True}

    # Formal file certification for overwritten Graph B MUST FAIL (0 certifications for B)!
    with pytest.raises(ValueError, match="asset_identity_mismatch:model_file_sha256"):
        build_receipt_pack(
            run_toctou, tmp_path / "pack_b_reject", policy=strict_pol, intake_path=in_b / "intake.json", signing_key=key
        )

    # Original Graph A that actually ran certifies cleanly!
    pack_a = tmp_path / "pack_a_ok"
    build_receipt_pack(
        run_toctou, pack_a, policy=strict_pol, intake_path=in_a / "intake.json", signing_key=key
    )
    ver_a = verify_receipt(pack_a, signing_key=key, require_signature=True, require_file_identity=True)
    assert ver_a["valid"] is True
    assert ver_a["recipient_authenticated_identity"] == "AUTHENTICATED_FILE_IDENTITY"
    assert ver_a["runtime_identity_bound_at"] == "model_load"
    assert ver_a["asset_identity_binding"]["runtime_file_sha256"] == sha_a


def test_r4_p03_output_traceable_quantization_blocks_unused_buffers_fp16_io_and_ort_only(tmp_path: Path) -> None:
    from wannado.adv.adapters.deployment import OnnxModelAdapter, inspect_quantized_artifact

    x, y = _make_separable_data(40, seed=55)
    base = _train_model(x, y, seed=15)
    strict_q_pol = {"required_pillars": list(ALL_FOUR_PILLARS), "require_real_quantization": True}

    # 1) TorchScript with unused registered int8 + float16 buffers -> MUST HOLD!
    class UnusedLowPrecBufferNet(nn.Module):
        def __init__(self, net: nn.Module) -> None:
            super().__init__()
            self.net = net
            self.register_buffer("unused_i8", torch.zeros(16, dtype=torch.int8))
            self.register_buffer("unused_fp16", torch.zeros(16, dtype=torch.float16))

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return self.net(inp)

    m_buf = UnusedLowPrecBufferNet(base).eval()
    pt_buf = tmp_path / "unused_buf.pt"
    torch.jit.script(m_buf).save(str(pt_buf))
    ev_buf = inspect_quantized_artifact(wrap_torchscript_model(pt_buf), num_samples_evaluated=40)
    assert ev_buf["quantization_kind"] == "unquantized_deployment_artifact"
    assert ev_buf["evidence_traceable_to_output"] is False
    assert ev_buf["active_quantization_ops"] == []
    assert ev_buf["active_low_precision_weights"] == []
    assert len(ev_buf["unused_low_precision_buffers"]) == 2
    r_buf = _write_synthetic_run(
        tmp_path / "r_buf", base, x, y, quant_kind=ev_buf["quantization_kind"], quant_evidence=ev_buf
    )
    assert review_evidence(r_buf, strict_q_pol)["admission_decision"] == "HOLD"

    # Eager nn.Module with unused int8 buffer -> MUST also HOLD!
    ev_eager_buf = inspect_quantized_artifact(m_buf, num_samples_evaluated=40)
    assert ev_eager_buf["quantization_kind"] == "unquantized_deployment_artifact"
    assert ev_eager_buf["evidence_sufficient"] is False

    # 2) TorchScript FP16-I/O cast-only wrapper around FP32 body -> MUST HOLD!
    class FP16IOOnlyNet(nn.Module):
        def __init__(self, net: nn.Module) -> None:
            super().__init__()
            self.net = net

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return self.net(inp.float()).half()

    m_io = FP16IOOnlyNet(base).eval()
    pt_io = tmp_path / "fp16_io_only.pt"
    torch.jit.trace(m_io, x[:2].half()).save(str(pt_io))
    ev_io = inspect_quantized_artifact(wrap_torchscript_model(pt_io), num_samples_evaluated=40)
    assert ev_io["quantization_kind"] == "unquantized_deployment_artifact"
    assert ev_io["evidence_traceable_to_output"] is False
    assert ev_io["active_low_precision_weights"] == []
    r_io = _write_synthetic_run(
        tmp_path / "r_io", base, x, y, quant_kind=ev_io["quantization_kind"], quant_evidence=ev_io
    )
    assert review_evidence(r_io, strict_q_pol)["admission_decision"] == "HOLD"

    # 3) ORT-only (onnx parser absent) EVEN WITH float16 session I/O -> insufficient evidence -> HOLD!
    class _FP16IO:
        def __init__(self, name: str, t: str) -> None:
            self.name = name
            self.type = t

    class _FP16Session:
        def get_inputs(self) -> list[_FP16IO]:
            return [_FP16IO("x", "tensor(float16)")]

        def get_outputs(self) -> list[_FP16IO]:
            return [_FP16IO("logits", "tensor(float16)")]

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

    fake_onnx_file = tmp_path / "fp16_io.onnx"
    fake_onnx_file.write_bytes(b"fake-onnx-bytes")
    dummy_ort = OnnxModelAdapter.__new__(OnnxModelAdapter)
    dummy_ort.model_path = fake_onnx_file
    dummy_ort.loaded_file_sha256 = hashlib.sha256(b"fake-onnx-bytes").hexdigest()
    dummy_ort._loaded_onnx_bytes = b"fake-onnx-bytes"
    dummy_ort.output_index = 0
    dummy_ort.session = _FP16Session()

    real_import = __import__

    def _block_onnx(name: str, *args: object, **kwargs: object) -> object:
        if name == "onnx":
            raise ImportError("onnx not installed")
        return real_import(name, *args, **kwargs)

    with mock.patch("builtins.__import__", side_effect=_block_onnx):
        ev_ort_fp16 = inspect_quantized_artifact(dummy_ort, num_samples_evaluated=40)
    assert ev_ort_fp16["quantization_kind"] == "insufficient_quantization_evidence"
    assert ev_ort_fp16["evidence_source"] == "onnxruntime_session_only_no_onnx_parser"
    assert ev_ort_fp16["evidence_sufficient"] is False
    assert ev_ort_fp16["evidence_traceable_to_output"] is False
    assert ev_ort_fp16["session_io_dtypes"] == ["float16"]
    assert ev_ort_fp16["observed_low_precision_dtypes"] == []
    r_ort_fp16 = _write_synthetic_run(
        tmp_path / "r_ort_fp16", base, x, y, quant_kind=ev_ort_fp16["quantization_kind"], quant_evidence=ev_ort_fp16
    )
    rev_ort = review_evidence(r_ort_fp16, strict_q_pol)
    assert rev_ort["admission_decision"] == "HOLD"
    assert "证据不足" in rev_ort["primary_reason"]


# ---------------------------------------------------------------------------
# Unified strict load-bound file identity + shared output selection
# ---------------------------------------------------------------------------


def test_r5_p02_legacy_pack_without_model_load_downgraded_and_onnx_path_fallback_degrades(
    tmp_path: Path,
) -> None:
    from wannado.adv.adapters.deployment import OnnxModelAdapter

    x, y = _make_separable_data(40, seed=61)
    model = _train_model(x, y, seed=17)
    key = "r5-legacy-key"

    pt_legacy = tmp_path / "legacy_model.pt"
    torch.jit.trace(model, x[:2]).save(str(pt_legacy))
    file_sha = hashlib.sha256(pt_legacy.read_bytes()).hexdigest()

    eval_npz = tmp_path / "eval_legacy.npz"
    np.savez(eval_npz, x=x.numpy(), y=y.numpy())
    in_dir = tmp_path / "intake_legacy"
    inspect_assets(pt_legacy, eval_npz, out_dir=in_dir)

    # Simulate an R3-style run (schema 1.2.0, file_sha256 recorded post-run, NO model_load record)
    ts_leg_ad = wrap_torchscript_model(pt_legacy)
    run_leg = _write_synthetic_run(
        tmp_path / "run_legacy", ts_leg_ad, x, y, include_all_four=True, signing_key=key
    )
    doss = json.loads((run_leg / "conformity_dossier.json").read_text(encoding="utf-8"))
    proto = json.loads((run_leg / "protocol.json").read_text(encoding="utf-8"))
    old_mfp = dict(doss["model_fingerprint"])
    old_mfp["kind"] = "file_artifact"
    old_mfp["identity_basis"] = "file_and_state"
    old_mfp["file_sha256"] = file_sha
    old_mfp["sha256"] = file_sha
    old_mfp.pop("identity_bound_at", None)
    old_mfp.pop("loaded_file_sha256", None)
    old_mfp.pop("identity_source", None)
    doss["model_fingerprint"] = old_mfp
    doss.pop("dossier_sha256", None)
    doss.pop("hmac_sha256", None)
    import hmac as _hmac

    from wannado.adv.reporter.conformity import _canonical_json_bytes

    canon = _canonical_json_bytes(doss)
    new_dsha = hashlib.sha256(canon).hexdigest()
    doss["dossier_sha256"] = new_dsha
    doss["hmac_sha256"] = _hmac.new(key.encode("utf-8"), canon, hashlib.sha256).hexdigest()
    (run_leg / "conformity_dossier.json").write_text(json.dumps(doss, indent=2), encoding="utf-8")

    sarif = json.loads((run_leg / "verification_report.sarif").read_text(encoding="utf-8"))
    sarif["runs"][0]["properties"]["dossier_sha256"] = new_dsha
    (run_leg / "verification_report.sarif").write_text(json.dumps(sarif, indent=2), encoding="utf-8")

    proto["schema_version"] = "1.2.0"
    proto["dossier_sha256"] = new_dsha
    proto["model_fingerprint"] = old_mfp
    proto["model_file_sha256"] = file_sha
    proto["model_identity_basis"] = "file_and_state"
    (run_leg / "protocol.json").write_text(json.dumps(proto, indent=2), encoding="utf-8")

    # Packaging directly under strict require_file_identity=True MUST reject R3-style run missing model_load!
    strict_pol = {"required_pillars": list(ALL_FOUR_PILLARS), "require_file_identity": True}
    with pytest.raises(ValueError, match="runtime_file_identity_not_load_bound"):
        build_receipt_pack(
            run_leg,
            tmp_path / "pack_leg_strict_reject",
            policy=strict_pol,
            intake_path=in_dir / "intake.json",
            signing_key=key,
        )

    # Review directly on legacy run under strict_pol MUST HOLD (0 strict file authentications)
    rev_leg = review_evidence(run_leg, strict_pol, intake=in_dir / "intake.json", signing_key=key)
    assert rev_leg["admission_decision"] == "HOLD"
    assert rev_leg["axes"]["archive_authenticity"] == "VERIFIED_SIGNED"
    assert rev_leg["axes"]["evidence_completeness"] == "INCOMPLETE"

    # Historical signed legacy pack (packaged before strict model_load requirement):
    # verify_receipt keeps signature valid, downgrades identity badge to
    # AUTHENTICATED_LEGACY_FILE_SHA_ONLY, and rejects strict file identity!
    p_leg = tmp_path / "pack_leg_sealed"
    build_receipt_pack(
        run_leg,
        p_leg,
        policy={"required_pillars": list(ALL_FOUR_PILLARS), "require_asset_identity": True},
        intake_path=in_dir / "intake.json",
        signing_key=key,
    )
    v_leg = verify_receipt(p_leg, signing_key=key, require_signature=True, require_file_identity=True)
    assert v_leg["signature_valid"] is True
    assert v_leg["historical_digest_valid"] is True
    assert v_leg["model_identity_level"] == "legacy_file_sha_not_load_bound"
    assert v_leg["recipient_authenticated_identity"] == "AUTHENTICATED_LEGACY_FILE_SHA_ONLY"
    assert v_leg["strict_file_identity_verified"] is False
    assert v_leg["recipient_verified_decision"] == "HOLD"
    assert v_leg["admission_decision"] == "HOLD"
    with mock.patch.dict(os.environ, {"ADV_REVIEW_KEY": key}):
        assert (
            cli_main(
                [
                    "receipt",
                    "verify",
                    str(p_leg),
                    "--require-signature",
                    "--require-file-identity",
                    "--key-env",
                    "ADV_REVIEW_KEY",
                ]
            )
            == 1
        )
        assert (
            cli_main(
                ["receipt", "verify", str(p_leg), "--require-signature", "--key-env", "ADV_REVIEW_KEY"]
            )
            == 0
        )
    assert cli_main(["review", str(p_leg), "--require-file-identity"]) == 1
    assert verify_receipt(p_leg, signing_key=key, require_signature=True)["valid"] is True
    assert cli_main(["review", str(p_leg), "--out", str(p_leg)]) == 2

    # ONNX path fallback when bytes load raises (simulating external data with missing onnx parser) -> degrades!
    ext_onnx = tmp_path / "ext.onnx"
    ext_onnx.write_bytes(b"header-only-onnx")

    class _ExtIO:
        def __init__(self, name: str, t: str) -> None:
            self.name = name
            self.type = t

    class _ExtSess:
        def get_inputs(self) -> list[_ExtIO]:
            return [_ExtIO("x", "tensor(float)")]

        def get_outputs(self) -> list[_ExtIO]:
            return [_ExtIO("y", "tensor(float)")]

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

    class _FakeOrtMod:
        @staticmethod
        def InferenceSession(model_or_bytes: object, **_kw: object) -> _ExtSess:
            if not isinstance(model_or_bytes, str):
                raise TypeError("external weights required on path")
            return _ExtSess()

    real_import = __import__

    def _mock_ort_no_onnx(name: str, *args: object, **kwargs: object) -> object:
        if name == "onnxruntime":
            return _FakeOrtMod
        if name == "onnx":
            raise ImportError("onnx not installed")
        return real_import(name, *args, **kwargs)

    with mock.patch("builtins.__import__", side_effect=_mock_ort_no_onnx):
        ad_deg = OnnxModelAdapter(ext_onnx)
    assert ad_deg.loaded_file_sha256 is None
    assert ad_deg.identity_bound_at == "degraded_path_fallback"
    fp_deg = compute_model_fingerprint(ad_deg)
    assert fp_deg["kind"] == "degraded_file_artifact"
    assert fp_deg["file_sha256"] is None


def test_r5_p03_shared_output_selection_eager_unused_fp16_and_ts_tuple(tmp_path: Path) -> None:
    from wannado.adv.adapters.deployment import inspect_quantized_artifact

    x, y = _make_separable_data(40, seed=65)
    base = _train_model(x, y, seed=19)
    strict_q_pol = {"required_pillars": list(ALL_FOUR_PILLARS), "require_real_quantization": True}

    # 1) Eager nn.Module: FP32 main head + UNUSED FP16 auxiliary head -> insufficient evidence -> HOLD!
    class EagerFp32WithUnusedFp16Aux(nn.Module):
        def __init__(self, net: nn.Module) -> None:
            super().__init__()
            self.main = net
            self.unused_fp16_head = nn.Linear(8, 4).half()

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return self.main(inp)

    eager_mixed = EagerFp32WithUnusedFp16Aux(base).eval()
    ev_eager = inspect_quantized_artifact(eager_mixed, num_samples_evaluated=40)
    assert ev_eager["quantization_kind"] == "insufficient_quantization_evidence"
    assert ev_eager["evidence_source"] == "pytorch_eager_untraceable_python_forward"
    assert ev_eager["evidence_traceable_to_output"] is False
    assert ev_eager["active_low_precision_weights"] == []
    r_eager = _write_synthetic_run(
        tmp_path / "r_eager_mixed", base, x, y, quant_kind=ev_eager["quantization_kind"], quant_evidence=ev_eager
    )
    rev_eager = review_evidence(r_eager, strict_q_pol)
    assert rev_eager["admission_decision"] == "HOLD"
    assert "证据不足" in rev_eager["primary_reason"]

    # 2) TorchScript tuple (fp32_head(x), qint8_head(x)): output_index=0 -> HOLD; output_index=1/-1 -> PASS!
    class TupleMixedHeads(nn.Module):
        def __init__(self, fp32_net: nn.Module, q_net: nn.Module) -> None:
            super().__init__()
            self.fp32_head = fp32_net
            self.q_head = q_net

        def forward(self, inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.fp32_head(inp), self.q_head(inp)

    torch.backends.quantized.engine = "qnnpack"
    q_branch = torch.ao.quantization.quantize_dynamic(_train_model(x, y, seed=20), {nn.Linear}, dtype=torch.qint8)
    tuple_mod = TupleMixedHeads(base, q_branch).eval()
    pt_tuple = tmp_path / "tuple_mixed_heads.pt"
    torch.jit.script(tuple_mod).save(str(pt_tuple))

    ev_t0 = inspect_quantized_artifact(wrap_torchscript_model(pt_tuple, output_index=0), num_samples_evaluated=40)
    assert ev_t0["evaluated_output_index"] == 0
    assert ev_t0["evaluated_output_name"] == "tuple[0]"
    assert ev_t0["quantization_kind"] == "unquantized_deployment_artifact"
    assert ev_t0["active_quantization_ops"] == []
    assert ev_t0["active_low_precision_weights"] == []
    r_t0 = _write_synthetic_run(
        tmp_path / "r_tuple_0", base, x, y, quant_kind=ev_t0["quantization_kind"], quant_evidence=ev_t0
    )
    assert review_evidence(r_t0, strict_q_pol)["admission_decision"] == "HOLD"

    ev_t1 = inspect_quantized_artifact(wrap_torchscript_model(pt_tuple, output_index=1), num_samples_evaluated=40)
    ev_tm1 = inspect_quantized_artifact(wrap_torchscript_model(pt_tuple, output_index=-1), num_samples_evaluated=40)
    assert {k: v for k, v in ev_t1.items() if k != "requested_output_index"} == {
        k: v for k, v in ev_tm1.items() if k != "requested_output_index"
    }
    assert ev_t1["evaluated_output_index"] == 1
    assert ev_t1["evaluated_output_name"] == "tuple[1]"
    assert ev_t1["quantization_kind"] == "real_quantized_artifact"
    assert ev_t1["evidence_traceable_to_output"] is True
    assert any(op.startswith("quantized::") for op in ev_t1["active_quantization_ops"])
    assert any(w["dtype"] == "torch.qint8" for w in ev_t1["active_low_precision_weights"])
    r_t1 = _write_synthetic_run(
        tmp_path / "r_tuple_1", base, x, y, quant_kind=ev_t1["quantization_kind"], quant_evidence=ev_t1
    )
    assert review_evidence(r_t1, strict_q_pol)["admission_decision"] == "PASS"


# ---------------------------------------------------------------------------
# Reused-instance output switching + receipt compare output binding
# ---------------------------------------------------------------------------


def test_r6_p03_reused_adapter_output_switching_and_compare_output_binding(tmp_path: Path) -> None:
    from wannado.adv.adapters.deployment import (
        OnnxModelAdapter,
        audit_quantization_shift,
        bind_callable_output_selection,
        inspect_quantized_artifact,
    )

    x, y = _make_separable_data(40, seed=71)
    base = _train_model(x, y, seed=21)
    strict_q_pol = {
        "required_pillars": ["evasion_and_anti_masking", "deployment_quantization_shift"],
        "require_real_quantization": True,
    }

    # 1) Reuse a SINGLE OnnxModelAdapter switching output_index 0 -> 1 -> -2 + mid-flight pin safety
    class _SpyOrtIO:
        def __init__(self, name: str, t: str) -> None:
            self.name = name
            self.type = t

    class _SpyOrtSession:
        def __init__(self, model_a: nn.Module, model_b: nn.Module) -> None:
            self.model_a = model_a
            self.model_b = model_b
            self.run_requests: list[list[str] | None] = []

        def get_inputs(self) -> list[_SpyOrtIO]:
            return [_SpyOrtIO("x", "tensor(float)")]

        def get_outputs(self) -> list[_SpyOrtIO]:
            return [
                _SpyOrtIO("fp32_logits", "tensor(float)"),
                _SpyOrtIO("qdq_int8_logits", "tensor(float)"),
            ]

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

        def run(self, output_names: list[str] | None, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            self.run_requests.append(list(output_names) if output_names is not None else None)
            xt = torch.from_numpy(feed["x"])
            with torch.no_grad():
                out0 = self.model_a(xt).cpu().numpy()
                out1 = self.model_b(xt).cpu().numpy()
            by_name = {"fp32_logits": out0, "qdq_int8_logits": out1}
            if output_names is None:
                return [out0, out1]
            return [by_name[name] for name in output_names]

    torch.backends.quantized.engine = "qnnpack"
    q_branch_0 = torch.ao.quantization.quantize_dynamic(_train_model(x, y, seed=22), {nn.Linear}, dtype=torch.qint8)
    q_branch_1 = torch.ao.quantization.quantize_dynamic(_train_model(x, y, seed=23), {nn.Linear}, dtype=torch.qint8)

    spy_sess = _SpyOrtSession(base, q_branch_1)
    reused_onnx = OnnxModelAdapter.__new__(OnnxModelAdapter)
    reused_onnx.model_path = None
    reused_onnx.loaded_file_sha256 = "c" * 64
    reused_onnx._loaded_onnx_bytes = None
    reused_onnx.input_name = "x"
    reused_onnx._input_dtype_str = "tensor(float)"
    reused_onnx.last_ort_requested_outputs = None
    reused_onnx.session = spy_sess
    reused_onnx.output_index = 0

    with pytest.raises(IndexError):
        reused_onnx.output_index = 9

    for req_idx, exp_idx, exp_name in (
        (0, 0, "fp32_logits"),
        (1, 1, "qdq_int8_logits"),
        (-2, 0, "fp32_logits"),
    ):
        reused_onnx.output_index = req_idx
        spy_sess.run_requests.clear()
        _ = reused_onnx(x[:4])
        assert reused_onnx.resolved_output_index == exp_idx
        assert reused_onnx.evaluated_output_name == exp_name
        assert reused_onnx.last_ort_requested_outputs == [exp_name]
        assert spy_sess.run_requests == [[exp_name]]

        ev = inspect_quantized_artifact(reused_onnx, num_samples_evaluated=40)
        assert ev["requested_output_index"] == req_idx
        assert ev["evaluated_output_index"] == exp_idx
        assert ev["evaluated_output_name"] == exp_name

        spy_sess.run_requests.clear()
        q_rep = audit_quantization_shift(
            base, reused_onnx, x, y, eps=0.05, norm="linf", clip_bounds=(0.0, 1.0), square_queries=20, seed=42
        )
        assert spy_sess.run_requests
        assert all(req == [exp_name] for req in spy_sess.run_requests)
        assert q_rep.quantization_evidence["evaluated_output_index"] == exp_idx
        assert q_rep.quantization_evidence["evaluated_output_name"] == exp_name

    # Mid-flight mutation cannot split a pinned run
    reused_onnx.output_index = 0
    pinned_fn, pinned_sel = bind_callable_output_selection(reused_onnx)
    assert pinned_sel is not None and pinned_sel["evaluated_output_name"] == "fp32_logits"
    reused_onnx.output_index = 1
    spy_sess.run_requests.clear()
    _ = pinned_fn(x[:3])
    assert spy_sess.run_requests == [["fp32_logits"]]

    # 2) Reuse ONE TorchScriptModelAdapter switching 0 -> 1 -> -2 through verify_robustness_gate + review
    class TupleMixedHeads(nn.Module):
        def __init__(self, fp32_net: nn.Module, q_net: nn.Module) -> None:
            super().__init__()
            self.fp32_head = fp32_net
            self.q_head = q_net

        def forward(self, inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.fp32_head(inp), self.q_head(inp)

    pt_mixed = tmp_path / "r6_mixed_tuple.pt"
    torch.jit.script(TupleMixedHeads(base, q_branch_1).eval()).save(str(pt_mixed))
    reused_ts = wrap_torchscript_model(pt_mixed, output_index=0)
    reused_ts_id = id(reused_ts)

    for step_idx, exp_idx, exp_name, exp_verdict in (
        (0, 0, "tuple[0]", "HOLD"),
        (1, 1, "tuple[1]", "PASS"),
        (-2, 0, "tuple[0]", "HOLD"),
    ):
        reused_ts.output_index = step_idx
        assert id(reused_ts) == reused_ts_id
        run_d = tmp_path / f"r6_ts_step_{step_idx}"
        ver_r = verify_robustness_gate(
            model_or_fn=base,
            x=x,
            y=y,
            eps=0.05,
            norm="linf",
            clip_bounds=(0.0, 1.0),
            goal="sanity",
            samples=40,
            sweep_curve=False,
            seed=42,
            quantized_model_or_fn=reused_ts,
            max_quant_robust_drop=0.25,
            out_dir=run_d,
        )
        proto_step = json.loads((run_d / "protocol.json").read_text(encoding="utf-8"))
        q_pp = proto_step["pillar_protocols"]["deployment_quantization_shift"]
        assert q_pp["evaluated_output_index"] == exp_idx
        assert q_pp["evaluated_output_name"] == exp_name
        assert ver_r.protocol is not None
        rev_step = review_evidence(run_d, strict_q_pol)
        assert rev_step["quantization_evidence"]["evaluated_output_name"] == exp_name
        assert rev_step["admission_decision"] == exp_verdict

    # 3) Receipt comparison on a dual-qint8 TorchScript tuple (both outputs real_quantized_artifact PASS):
    #    1 vs -1 -> COMPARABLE (0 false splits); 0 vs 1 and 0 vs -1 -> INCOMPARABLE (0 false comparable)!
    class TupleDualQuant(nn.Module):
        def __init__(self, q0: nn.Module, q1: nn.Module) -> None:
            super().__init__()
            self.q_head_0 = q0
            self.q_head_1 = q1

        def forward(self, inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.q_head_0(inp), self.q_head_1(inp)

    pt_dual_q = tmp_path / "r6_dual_qint8_tuple.pt"
    torch.jit.script(TupleDualQuant(q_branch_0, q_branch_1).eval()).save(str(pt_dual_q))
    key = "r6-compare-key"
    packs: dict[int, Path] = {}
    reused_dual = wrap_torchscript_model(pt_dual_q, output_index=0)
    for idx_choice in (0, 1, -1):
        reused_dual.output_index = idx_choice
        r_dir = tmp_path / f"r6_dual_run_{idx_choice}"
        verify_robustness_gate(
            model_or_fn=base,
            x=x,
            y=y,
            eps=0.05,
            norm="linf",
            clip_bounds=(0.0, 1.0),
            goal="sanity",
            samples=40,
            sweep_curve=False,
            seed=42,
            quantized_model_or_fn=reused_dual,
            max_quant_robust_drop=0.25,
            signing_key=key,
            out_dir=r_dir,
        )
        p_dir = tmp_path / f"r6_dual_pack_{idx_choice}"
        build_receipt_pack(r_dir, p_dir, policy=strict_q_pol, signing_key=key)
        packs[idx_choice] = p_dir

    cmp_same_out = compare_receipts(packs[1], packs[-1], signing_key=key, require_signature=True)
    assert cmp_same_out["status"] == "COMPARABLE"
    assert cmp_same_out["comparable"] is True
    assert cmp_same_out["protocol_matched"]["quantization_evaluated_output"] == {
        "evaluated_output_index": 1,
        "evaluated_output_name": "tuple[1]",
    }

    for cand_k in (1, -1):
        cmp_diff_out = compare_receipts(packs[0], packs[cand_k], signing_key=key, require_signature=True)
        assert cmp_diff_out["status"] == "INCOMPARABLE"
        assert cmp_diff_out["comparable"] is False
        assert cmp_diff_out["affected_incomparable_pillars"] == ["deployment_quantization_shift"]
        assert any(
            "pillar_evaluated_output_mismatch:deployment_quantization_shift" in r
            for r in cmp_diff_out["incomparable_reasons"]
        )
        assert any(
            "pillar_evaluated_output_mismatch:deployment_quantization_shift" in r
            for r in cmp_diff_out["pillar_comparability"]["deployment_quantization_shift"]["reasons"]
        )
    with mock.patch.dict(os.environ, {"ADV_REVIEW_KEY": key}):
        assert (
            cli_main(["receipt", "compare", str(packs[1]), str(packs[-1]), "--key-env", "ADV_REVIEW_KEY"])
            == 0
        )
        assert (
            cli_main(["receipt", "compare", str(packs[0]), str(packs[1]), "--key-env", "ADV_REVIEW_KEY"])
            == 2
        )
