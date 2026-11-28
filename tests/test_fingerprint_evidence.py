"""Content fingerprints describe dense tensor evidence independently of batch boundaries."""

import hashlib

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from wannado.adv.reporter.conformity import compute_dataset_fingerprint, compute_model_fingerprint


def test_dense_model_fingerprint_preserves_published_byte_format():
    model = torch.nn.BatchNorm1d(4)
    legacy = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        legacy.update(key.encode())
        legacy.update(str(tuple(tensor.shape)).encode())
        legacy.update(str(tensor.dtype).encode())
        legacy.update(tensor.contiguous().numpy().tobytes())
    assert compute_model_fingerprint(model)["sha256"] == legacy.hexdigest()


def test_model_handles_bfloat16_scalar_and_conjugate_buffers():
    model = torch.nn.Module()
    model.register_buffer("scale", torch.tensor(1.5, dtype=torch.bfloat16))
    weights = torch.tensor([2 + 3j, 1 - 4j])
    model.register_buffer("weights", weights.conj())
    source = torch.arange(8, dtype=torch.float32)
    model.register_buffer("one", source[1::9])
    fingerprint = compute_model_fingerprint(model)["sha256"]
    model.weights = weights.conj().resolve_conj()
    assert compute_model_fingerprint(model)["sha256"] == fingerprint
    model.scale.fill_(2)
    assert compute_model_fingerprint(model)["sha256"] != fingerprint


def test_data_fingerprint_same_slice_at_different_loader_batch_sizes():
    x = torch.arange(342, dtype=torch.float32).reshape(19, 3, 6).transpose(1, 2)
    y = torch.arange(19) % 4
    expected = compute_dataset_fingerprint(x, y, max_samples=15)
    for size in (1, 4, 19):
        loader = DataLoader(TensorDataset(x, y), batch_size=size)
        assert compute_dataset_fingerprint(loader, max_samples=15) == expected
    assert expected["num_samples_hashed"] == 15
    assert expected["scheme"] == "wannado-eval-slice-v2"


def test_data_fingerprint_binds_input_and_label_schema_values_and_order():
    x = torch.arange(24, dtype=torch.int16).reshape(6, 4)
    y = torch.arange(6, dtype=torch.int16)
    baseline = compute_dataset_fingerprint(x, y)["sha256"]
    for samples, labels in (
        (x.reshape(6, 2, 2), y), (x.view(torch.float16), y),
        (x, y[:, None]), (x, y.view(torch.float16)), (x, y.roll(1)), (x.flip(0), y.flip(0)),
    ):
        assert compute_dataset_fingerprint(samples, labels)["sha256"] != baseline
    with pytest.raises(ValueError, match="batch|sample"):
        compute_dataset_fingerprint(x, y[:-1])


def test_data_fingerprint_accepts_bfloat16_with_scalar_labels():
    x = torch.linspace(-0.5, 0.5, steps=20).reshape(5, 4).bfloat16()
    y = torch.arange(5)
    original = compute_dataset_fingerprint(x, y)["sha256"]
    x[-1, 2] = 0.75
    assert compute_dataset_fingerprint(x, y)["sha256"] != original
