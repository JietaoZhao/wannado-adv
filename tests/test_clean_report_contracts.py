"""Report output and clean segmentation metrics on rectangular images."""

import json

import pytest
import torch

from wannado.adv.adapters import compute_segmentation_metrics
from wannado.adv.reporter import EvaluationReport


def test_archived_report_escapes_literal_caption_characters(tmp_path):
    name = r"left{ A\B }right #3^~&25%_$"
    report = EvaluationReport(
        model_name=name, dataset_name="split {train", domain="vision", norm="l2", eps=0.0,
        clip_bounds=None, num_samples=2, seed=1, device="cpu", dtype="float32",
        torch_version=str(torch.__version__), clean_acc=1.0, timestamp_utc="2026-01-01T00:00:00Z",
        notes="", preflight=None, audit=None,
    )
    paths = report.save(tmp_path)
    assert json.loads(paths["json"].read_text())["experiment"]["model_name"] == name
    table = paths["latex"].read_text()
    assert r"left\{ A\textbackslash{}B \}right \#3\^{}\~{}\&25\%\_\$" in table
    assert r"split \{train" in table


def test_rectangular_segmentation_preserves_pixel_alignment_and_mask_conventions():
    truth = torch.tensor([[[0, 0, 1], [1, 1, 0]]])
    predicted = torch.tensor([[[0, 1, 1], [0, 1, 0]]])
    scores = torch.nn.functional.one_hot(predicted, num_classes=3).permute(0, 3, 1, 2).float()
    for mask in (truth, truth.unsqueeze(1), truth[0]):
        assert compute_segmentation_metrics(scores, mask) == {"pixel_acc": 0.6667, "miou": 0.5}
    for wrong_shape in (truth[:, :1, :1], truth.transpose(-1, -2)):
        with pytest.raises(ValueError, match="shape"):
            compute_segmentation_metrics(scores, wrong_shape)


@pytest.mark.parametrize("spatial", [(5,), (2, 3, 4)])
def test_aligned_sequence_and_volume_masks_keep_their_spatial_axes(spatial):
    scores = torch.zeros(2, 3, *spatial)
    labels = torch.zeros(2, *spatial, dtype=torch.long)
    expected = {"pixel_acc": 1.0, "miou": 1.0}
    assert compute_segmentation_metrics(scores, labels) == expected
    assert compute_segmentation_metrics(scores, labels.unsqueeze(1)) == expected


def test_empty_segmentation_cohort_does_not_report_nan_accuracy():
    with pytest.raises(ValueError, match="nonempty"):
        compute_segmentation_metrics(torch.empty(0, 2, 3, 5), torch.empty(0, 3, 5))
