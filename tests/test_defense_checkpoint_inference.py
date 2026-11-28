"""Returned checkpoints and merged adapters preserve their measured predictions."""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from wannado.adv import gaussian_augmented_train, inject_lora_adapters, merge_lora_weights


@pytest.mark.parametrize("save_best", [False, True])
def test_gaussian_training_returns_metrics_of_selected_checkpoint(save_best):
    x = torch.tensor([[1.0, 0.4], [-0.7, 0.3], [0.5, -0.4], [-0.8, -0.2]])
    y = torch.ones(4, 1, dtype=torch.long)
    loader = DataLoader(TensorDataset(x, y), batch_size=4)
    validation_y = torch.zeros_like(y)
    model = nn.Linear(2, 2)
    with torch.no_grad():
        model.weight.fill_(0.01)
        model.bias.copy_(torch.tensor([1.0, -1.0]))
    result = gaussian_augmented_train(
        model, loader, epochs=4, sigma=0.1, optimizer=torch.optim.SGD(model.parameters(), lr=0.9),
        eval_data=(x, validation_y), lr_scheduler="cosine", save_best=save_best, seed=10,
    )
    assert [ep["eval_noisy_acc"] for ep in result.history] == [1.0, 0.0, 0.0, 0.0]
    selected = result.history[0] if save_best else result.history[-1]
    assert result.final_clean_acc == selected["eval_clean_acc"]
    assert result.final_adv_acc == selected["eval_noisy_acc"]
    with torch.no_grad():
        assert result.final_clean_acc == (result.model(x).argmax(1) == validation_y.flatten()).float().mean().item()


def _adapted(padding_mode):
    torch.manual_seed(830)
    net = nn.Sequential(
        nn.Conv2d(2, 3, 1),
        nn.Conv2d(3, 4, (3, 2), stride=(1, 2), padding=(2, 1), dilation=(2, 1),
                  padding_mode=padding_mode),
    ).double().eval()
    _, params = inject_lora_adapters(net, rank=2)
    with torch.no_grad():
        for p in params:
            p.add_(torch.randn_like(p) * 0.12)
    return net


@pytest.mark.parametrize("padding_mode", ["zeros", "reflect", "replicate", "circular"])
def test_lora_convolution_checkpoint_merge_preserves_edge_predictions(padding_mode):
    x = torch.randn(3, 2, 7, 9, generator=torch.Generator().manual_seed(9)).double()
    net = _adapted(padding_mode)
    loaded = _adapted(padding_mode)
    loaded.load_state_dict(copy.deepcopy(net.state_dict()))
    with torch.no_grad():
        expected = net(x).clone()
        torch.testing.assert_close(loaded(x), expected)
        merge_lora_weights(loaded)
        torch.testing.assert_close(loaded(x), expected, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("strip_metadata", [False, True])
def test_legacy_nonzero_padding_state_remains_readable_and_merge_rejects_before_mutation(strip_metadata):
    x = torch.randn(3, 2, 7, 9, generator=torch.Generator().manual_seed(9)).double()
    net = _adapted("reflect")
    legacy = copy.deepcopy(net.state_dict())
    # v1 used zero padding for the adapter branch even when the base used reflection.
    legacy._metadata["1"]["version"] = 1
    legacy.pop("1._base_padding_v2", None)
    with torch.no_grad():
        z = net[0](x)
        layer = net[1]
        low = F.conv2d(z, layer.lora_a, stride=(1, 2), padding=(2, 1), dilation=(2, 1))
        expected = layer.base(z) + F.conv2d(low, layer.lora_b) * layer.scaling
    net.load_state_dict(dict(legacy) if strip_metadata else legacy)
    torch.testing.assert_close(net(x), expected)
    saved = copy.deepcopy(net.state_dict())
    assert saved._metadata["1"]["version"] == 1
    assert "1._base_padding_v2" not in saved
    reloaded = _adapted("reflect")
    reloaded.load_state_dict(dict(saved))
    torch.testing.assert_close(reloaded(x), expected)
    with pytest.raises(ValueError, match="legacy"):
        merge_lora_weights(net)
    assert set(net.state_dict()) == set(saved)
    torch.testing.assert_close(net(x), expected)
    for name, value in net.state_dict().items():
        torch.testing.assert_close(value, saved[name], rtol=0, atol=0)


def test_tensor_only_checkpoint_preserves_current_padding_and_plain_layers():
    net = _adapted("reflect")
    x = torch.ones(2, 2, 7, 9, dtype=torch.double)
    expected = net(x).detach()
    saved = dict(net.state_dict())
    loaded = _adapted("reflect")
    loaded.load_state_dict(saved)
    torch.testing.assert_close(loaded(x), expected)
    merge_lora_weights(loaded)
    torch.testing.assert_close(loaded(x), expected, rtol=1e-11, atol=1e-12)
    plain = _adapted("zeros")
    assert not any("_base_padding_v2" in key for key in plain.state_dict())
    plain.load_state_dict(dict(plain.state_dict()))


def test_gaussian_best_checkpoint_restores_nonzero_padding_lora():
    torch.manual_seed(17)
    model = nn.Sequential(_adapted("reflect"), nn.AdaptiveAvgPool2d(1), nn.Flatten())
    data = torch.randn(7, 2, 7, 9, dtype=torch.double)
    labels = torch.arange(7) % 4
    result = gaussian_augmented_train(
        model, data, labels, sigma=0.05, epochs=2, eval_data=(data, labels), save_best=True, seed=11,
    )
    with torch.no_grad():
        outputs = result.model(data)
        assert float((outputs.argmax(1) == labels).float().mean()) == result.final_clean_acc
        merge_lora_weights(result.model)
        torch.testing.assert_close(result.model(data), outputs, rtol=1e-11, atol=1e-12)


def test_untrained_legacy_boundary_adapter_can_still_be_merged():
    net = _adapted("replicate")
    state = dict(net.state_dict())
    state.pop("1._base_padding_v2", None)
    state["1.lora_b"].zero_()
    net.load_state_dict(state)
    x = torch.randn(2, 2, 7, 9, dtype=torch.double)
    with torch.no_grad():
        expected = net(x)
        merge_lora_weights(net)
        torch.testing.assert_close(net(x), expected, rtol=1e-11, atol=1e-12)
