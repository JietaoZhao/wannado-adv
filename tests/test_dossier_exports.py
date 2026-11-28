"""Archived report exports use the same evidence and preserve check-level attribution."""

import hashlib
import hmac
import json

import pytest
import torch

from wannado.adv.audit.backdoor_auditor import BackdoorAuditReport
from wannado.adv.audit.verify_gate import AdvVerifyReport
from wannado.adv.reporter.conformity import (
    build_conformity_dossier,
    export_sarif,
    verify_dossier_integrity,
)


def test_sarif_references_exact_archived_signed_dossier(tmp_path):
    flag = "quant:accuracy_drop"
    quant = {"passed": False, "red_flags": [flag]}
    report = AdvVerifyReport(
        False, 1, "archived/model.pt",
        checks={"budget_and_execution_ok": True, "quantization_shift_ok": False},
        red_flags=[flag], warnings=["few_samples"], quantization=quant,
    )
    dossier = build_conformity_dossier(
        report, quant_report=quant, model_or_fn=torch.nn.Linear(3, 2),
        x_eval=torch.ones(2, 3), y_eval=torch.arange(2), signing_key="testing",
    )
    saved = tmp_path / "conformity_dossier.json"
    saved.write_text(dossier.to_json(), encoding="utf-8")
    report.dossier = json.loads(saved.read_text(encoding="utf-8"))
    assert verify_dossier_integrity(report.dossier, signing_key="testing") == (True, [])
    assert dossier.pillar_coverage["evasion_and_anti_masking"]["status"] == "PASS"
    assert dossier.pillar_coverage["deployment_quantization_shift"]["status"] == "FAIL"
    assert [(f["source"], f["message"]) for f in dossier.findings if f["severity"] == "error"] == [
        ("quantization_shift_auditor", flag)
    ]

    # The same archive may be exported again after the mutable parent report changes.
    report.target_name = "later-display-name"
    report.red_flags.clear()
    for options in ({}, {"quant_report": quant}):
        run = export_sarif(report, artifact_uri="review/interface.py", **options)["runs"][0]
        assert run["properties"]["dossier_sha256"] == dossier.dossier_sha256
        assert run["properties"]["target_name"] == dossier.target_name
        assert not run["properties"]["overall_passed"]
        assert sorted((r["level"], r["ruleId"]) for r in run["results"]) == [
            ("error", flag), ("warning", "few_samples"),
        ]
        assert run["results"][0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] == "review/interface.py"

    report.dossier["target_name"] = "corrupt"
    with pytest.raises(ValueError, match="digest"):
        export_sarif(report)


def test_regression_and_evasion_findings_remain_independent():
    evasion = "budget_exceeded:fixture"
    regression = "regression:clean_acc_dropped:-0.20"
    report = AdvVerifyReport(
        False, 1, "stored", checks={"budget_and_execution_ok": False, "no_robustness_regression_ok": False},
        red_flags=[evasion, regression],
        regression_diff={"passed": False, "regressions": [regression], "deltas": {"clean_acc_delta": -0.2}},
    )
    dossier = build_conformity_dossier(report)
    assert dossier.regression_diff == report.regression_diff
    assert not dossier.overall_passed
    assert dossier.pillar_coverage["evasion_and_anti_masking"]["status"] == "FAIL"
    assert {(f["source"], f["message"]) for f in dossier.findings} == {
        ("evasion_verify_gate", evasion), ("regression_gate", regression),
    }
    assert len(dossier.findings) == 2
    report.checks["budget_and_execution_ok"] = True
    report.red_flags.remove(evasion)
    assert build_conformity_dossier(report).pillar_coverage["evasion_and_anti_masking"]["status"] == "PASS"


def test_detached_export_accepts_explicit_pillar_and_legacy_aggregate():
    report = AdvVerifyReport(False, 1, "legacy", red_flags=["unclassified_error"])
    old = build_conformity_dossier(report)
    assert not old.overall_passed
    assert old.pillar_coverage["evasion_and_anti_masking"]["status"] == "FAIL"
    assert old.pillar_coverage["privacy_mia_and_extraction"]["status"] == "NOT_RUN"
    report.dossier = old.to_dict()
    privacy = {"passed": False, "red_flags": ["privacy:sample"]}
    for attachment in (None, old.to_dict()):
        report.dossier = attachment
        run = export_sarif(report, privacy_report=privacy)["runs"][0]
        assert not run["properties"]["overall_passed"]
        assert {r["ruleId"] for r in run["results"]} == {"unclassified_error", "privacy:sample"}
        assert run["properties"].get("dossier_sha256") != old.dossier_sha256


def test_unclassified_aggregate_failure_stays_red_when_named_checks_pass():
    report = AdvVerifyReport(False, 1, "legacy", checks={"preflight_ok": True})
    assert not build_conformity_dossier(report).overall_passed


def test_class_index_keys_survive_signed_json_round_trip():
    pillar = BackdoorAuditReport(True, False, anomaly_indices={2: 0.1, 10: 0.2})
    report = AdvVerifyReport(True, 0, "multiclass", backdoor=pillar)
    dossier = build_conformity_dossier(report, signing_key="round-trip")
    report.dossier = json.loads(dossier.to_json())
    assert report.dossier["backdoor_summary"]["anomaly_indices"] == {"2": 0.1, "10": 0.2}
    assert verify_dossier_integrity(report.dossier, signing_key="round-trip") == (True, [])
    run = export_sarif(report, backdoor_report=pillar)["runs"][0]
    assert run["properties"]["dossier_sha256"] == dossier.dossier_sha256


def test_legacy_numeric_key_signature_requires_exact_original_evidence_and_key():
    pillar = BackdoorAuditReport(True, False, anomaly_indices={2: 0.1, 10: 0.2}, trigger_l1_norms={10: 1.0, 2: 2.0})
    report = AdvVerifyReport(True, 0, "v1.3.0-archive", backdoor=pillar)
    payload = build_conformity_dossier(report).to_dict()
    del payload["dossier_sha256"], payload["hmac_sha256"]
    # Reproduce the v1.3.0 producer: sort integer keys while sealing, then write JSON.
    payload["backdoor_summary"] = pillar.to_dict()
    wire = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    payload["dossier_sha256"] = hashlib.sha256(wire).hexdigest()
    payload["hmac_sha256"] = hmac.new(b"old-key", wire, hashlib.sha256).hexdigest()
    for archive in (payload, json.loads(json.dumps(payload))):
        report.dossier = archive
        assert verify_dossier_integrity(archive, signing_key="old-key") == (True, [])
        assert not verify_dossier_integrity(archive, signing_key="wrong-key")[0]
        assert export_sarif(report, backdoor_report=pillar)["runs"][0]["properties"]["dossier_sha256"] == payload["dossier_sha256"]
    reloaded = json.loads(json.dumps(payload))
    reloaded["backdoor_summary"]["anomaly_indices"]["10"] = 123.0
    assert not verify_dossier_integrity(reloaded, signing_key="old-key")[0]
    reloaded["backdoor_summary"]["anomaly_indices"] = {"02": 0.1, "10": 0.2}
    assert not verify_dossier_integrity(reloaded, signing_key="old-key")[0]
