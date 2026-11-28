"""Attribute recorded privacy results without running the underlying assessments."""
import hashlib
import hmac
import json

import pytest

from wannado.adv.audit.verify_gate import AdvVerifyReport
from wannado.adv.reporter.conformity import (
    STANDARDS_MAPPING,
    ConformityDossier,
    build_conformity_dossier,
    export_sarif,
    verify_dossier_integrity,
)

EXTRACTION = "privacy:extraction_high_surrogate_fidelity(1.000>=0.90)"
MIA = "privacy:mia_high_auc(loss=0.850,mentr=0.820>=0.80)"
ROW = "privacy_mia_and_extraction"


def archive(summary):
    flags = summary.get("red_flags", []) if summary is not None else []
    passed = summary is None or bool(summary.get("passed", False))
    report = AdvVerifyReport(
        passed, int(not passed), "fixture", red_flags=list(flags), privacy=summary,
        checks={"preflight_ok": True, "privacy_audit_ok": passed},
    )
    dossier = build_conformity_dossier(report, signing_key="fixture")
    report.dossier = json.loads(dossier.to_json())
    assert verify_dossier_integrity(report.dossier, signing_key="fixture") == (True, [])
    return report, dossier


@pytest.mark.parametrize("flags, flagged", [
    ([EXTRACTION], ["model_extraction"]),
    ([MIA, EXTRACTION], ["membership_inference", "model_extraction"]),
    ([], []),
])
def test_privacy_coverage_and_findings_reflect_distinct_recorded_assessments(flags, flagged):
    report, dossier = archive({
        "passed": not flags, "mia_loss_auc": 0.3416, "extraction_agreement_rate": 1.0,
        "extraction_queries_used": 43, "red_flags": flags,
    })
    coverage = dossier.pillar_coverage[ROW]
    assert coverage["status"] == ("FAIL" if flags else "PASS")
    assert dossier.overall_passed == (not flags)
    assert coverage["mitre_atlas"] == ["AML.T0024.000", "AML.T0024.002"]
    assert coverage["nist_ai_100_2_categories"] == ["AML.Privacy.MembershipInference", "AML.Privacy.ModelExtraction"]
    primary = "privacy_extraction" if flagged == ["model_extraction"] else "privacy_mia"
    assert coverage["nist_ai_100_2"] == STANDARDS_MAPPING[primary]["nist_ai_100_2"]
    assert "AML.Privacy.MembershipInference, AML.Privacy.ModelExtraction" in dossier.format_markdown()
    checks = coverage["assessments"]
    assert list(checks) == ["membership_inference", "model_extraction"]
    assert [name for name, state in checks.items() if state == "flagged"] == flagged
    for name, state in checks.items():
        assert state in {"measured", "flagged"}
        assert f"{name}={state}" in dossier.format_markdown()
    sarif = export_sarif(report)["runs"][0]
    assert sarif["properties"]["overall_passed"] == (not flags)
    assert {result["ruleId"] for result in sarif["results"]} == set(flags)


@pytest.mark.parametrize("summary, expected, status", [
    ({"passed": True, "mia_loss_auc": 0.0, "extraction_agreement_rate": None}, {"membership_inference": "measured"}, "PASS"),
    ({"passed": False, "red_flags": [EXTRACTION]}, {"model_extraction": "flagged"}, "FAIL"),
    ({"passed": True, "extraction_agreement_rate": 0.0, "extraction_queries_used": 9}, {"model_extraction": "measured"}, "PASS"),
    ({"passed": True, "extraction_agreement_rate": 0.0, "extraction_queries_used": 0}, {}, "PASS"),
    ({"passed": True, "extraction_agreement_rate": 0.0}, {}, "PASS"),
    (None, {}, "NOT_RUN"),
    ({}, {}, "FAIL"),
    ({"passed": False, "red_flags": ["privacy:unspecified"]}, {}, "FAIL"),
    ({"passed": False, "red_flags": ["privacy:unspecified(mia_and_extraction_not_evaluated)"]}, {}, "FAIL"),
])
def test_missing_legacy_and_disabled_privacy_metrics_do_not_create_measurements(summary, expected, status):
    _, dossier = archive(summary)
    coverage = dossier.pillar_coverage[ROW]
    assert coverage["status"] == status
    assert coverage["assessments"] == expected
    if not expected:
        assert coverage["mitre_atlas"] == []
        assert coverage["nist_ai_100_2_categories"] == []
        assert coverage["nist_ai_100_2"] == "Unspecified"
    if not expected and summary and summary.get("red_flags"):
        assert dossier.findings[0]["standards"]["nist_ai_100_2"] == "Unspecified"


def test_attached_legacy_privacy_archive_keeps_its_original_signed_identity():
    report, dossier = archive({"passed": False, "red_flags": [EXTRACTION]})
    payload = dossier.to_dict()
    payload["pillar_coverage"][ROW] = {"status": "FAIL", **STANDARDS_MAPPING["privacy_mia"]}
    del payload["dossier_sha256"], payload["hmac_sha256"]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    payload["dossier_sha256"] = hashlib.sha256(encoded).hexdigest()
    payload["hmac_sha256"] = hmac.new(b"legacy-fixture", encoded, hashlib.sha256).hexdigest()
    saved = json.dumps(payload)
    report.dossier = json.loads(saved)
    assert verify_dossier_integrity(report.dossier, signing_key="legacy-fixture") == (True, [])
    assert not verify_dossier_integrity(report.dossier, signing_key="other-key")[0]
    assert export_sarif(report)["runs"][0]["properties"]["dossier_sha256"] == payload["dossier_sha256"]
    assert "AML.T0024.000" in ConformityDossier(**report.dossier).format_markdown()
    assert json.dumps(report.dossier) == saved
