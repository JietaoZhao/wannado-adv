"""Check the text rendered for observed audit metrics, without executing any model."""

import pytest

from wannado.adv.audit import carlini_auditor

# The gradient pair is from the archived 16-sample probe. Its two scored
# accuracies were equal, so the accuracy-gap condition supplied no evidence.
ARCHIVED_GRADIENT_NORMS = (3.324533981441391e-10, 8.276598930358887)
GRADIENT_TEXT = "Mean input-gradient L2 norms: CE=3.325e-10, margin=8.277."
ACCURACY_TEXT = "Observed robust accuracies: CE=0.75, DLR=0.5."


@pytest.mark.parametrize(
    ("gradient_norms", "accuracies", "expected_evidence"),
    [
        (ARCHIVED_GRADIENT_NORMS, None, GRADIENT_TEXT),
        (None, (0.75, 0.50), ACCURACY_TEXT),
        (ARCHIVED_GRADIENT_NORMS, (0.75, 0.50), f"{GRADIENT_TEXT} {ACCURACY_TEXT}"),
    ],
    ids=["archived-gradient-only", "accuracy-gap-only", "both-signals"],
)
def test_saturation_report_attributes_only_observed_signals(gradient_norms, accuracies, expected_evidence):
    warning = carlini_auditor._format_saturation_warning(
        gradient_norms=gradient_norms, robust_accuracies=accuracies
    )
    report = carlini_auditor.AuditReport(
        passed=False, red_flags=["softmax_saturation_masking"], recommendations=[warning]
    )
    expected = "Softmax saturation warning. " + expected_evidence
    assert report.to_dict()["recommendations"] == [expected]
    assert expected in report.format_report()
