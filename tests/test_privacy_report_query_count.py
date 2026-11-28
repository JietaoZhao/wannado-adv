from wannado.adv.audit.privacy_auditor import PrivacyAuditReport


def _report(agreement, fitting_queries):
    return PrivacyAuditReport(
        passed=False,
        risk_level="MEDIUM",
        num_members=64,
        num_non_members=64,
        member_acc=1.0,
        non_member_acc=1.0,
        generalization_gap=0.0,
        mia_loss_auc=0.3416,
        mia_mentr_auc=0.3367,
        mia_confidence_auc=0.3416,
        mia_advantage=0.4219,
        mia_tpr_at_1pct_fpr=0.0,
        mia_tpr_at_5pct_fpr=0.0,
        extraction_agreement_rate=agreement,
        extraction_queries_used=fitting_queries,
    )


def test_privacy_report_distinguishes_agreement_from_fitting_queries():
    report = _report(1.0, 43)
    text = report.format_report()
    assert "surrogate_agreement=100.00% on held-out samples" in text
    assert "query samples used for fitting=43" in text
    assert report.to_dict()["extraction_agreement_rate"] == 1.0
    assert report.to_dict()["extraction_queries_used"] == 43


def test_privacy_report_marks_agreement_unavailable_without_fitting_queries():
    report = _report(0.0, 0)
    text = report.format_report()
    assert "no fitting query samples recorded, held-out agreement unavailable" in text
    assert "surrogate_agreement=0.00%" not in text
    assert report.to_dict()["extraction_agreement_rate"] == 0.0
    assert report.to_dict()["extraction_queries_used"] == 0


def test_privacy_report_shows_measured_zero_agreement_with_fitting_queries():
    text = _report(0.0, 43).format_report()
    assert "surrogate_agreement=0.00% on held-out samples" in text
    assert "query samples used for fitting=43" in text
