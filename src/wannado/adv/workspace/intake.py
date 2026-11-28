"""Autonomous customer asset intake & forward-parity verification (`wannado-adv intake`).

Takes a trusted local model file or drop directory plus a fixed sample archive and produces
an auditable ``intake.json`` receipt proving which exact artifact and sample set were onboarded,
without ever fabricating a security admission PASS.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import numpy as np
import torch
from torch import nn

from wannado.adv.adapters.deployment import (
    OnnxModelAdapter,
    TorchScriptModelAdapter,
    wrap_onnx_model,
    wrap_torchscript_model,
)
from wannado.adv.core.losses import predict_labels, unwrap_model_outputs
from wannado.adv.core.utils import NormalizedModelWrapper, eval_mode, infer_model_device
from wannado.adv.reporter.conformity import compute_dataset_fingerprint, compute_model_fingerprint

_MODEL_SUFFIXES = (".onnx", ".pt", ".pts", ".pth", ".jit")

CAPABILITY_MATRIX: dict[str, list[str]] = {
    "empirically_supported": [
        "torchscript_classification (.pt/.pts/.jit via TorchScriptModelAdapter)",
        "onnx_classification (.onnx via OnnxModelAdapter when optional onnxruntime is installed)",
        "pytorch_nn_module_in_memory (via Python inspect_assets() or adv_eval/interface.py)",
        "vision_or_vector_preprocessing (mean/std normalization and frozen DRL obs_rms_state)",
    ],
    "requires_victim_interface": [
        "object_detection (DetectionAttackAdapter in adv_eval/interface.py)",
        "semantic_segmentation (SegmentationAttackAdapter in adv_eval/interface.py)",
        "vlm_embeddings (VLMEmbeddingAdapter in adv_eval/interface.py)",
        "tabular_constraints_and_trees (TabularConstraintProjector / TreeEnsembleAdapter)",
        "wireless_complex_rf (complex64 I/Q + PAPR/spectral/OTA transforms)",
        "wannado_drl_trained_policy (embed frozen obs_rms_state in VictimInterface per AGENTS.md)",
    ],
    "unverified": [
        "architectureless_state_dict_weights (raw .pt/.pth state_dict without model class definition)",
        "multi_input_dynamic_graph_runtimes (models requiring heterogeneous dict/tuple inputs)",
        "hardware_in_the_loop_accelerators (NPU/TensorRT/live radio front-ends)",
    ],
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class _FrozenObsRmsWrapper(nn.Module):
    """Differentiable frozen observation-RMS wrapper preserving wannado-drl AGENTS.md contract."""

    mean: torch.Tensor
    var: torch.Tensor

    def __init__(
        self,
        model_or_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        mean: list[float] | torch.Tensor,
        var: list[float] | torch.Tensor,
        clip: float = 10.0,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self._base_model = model_or_fn
        if isinstance(model_or_fn, nn.Module):
            self.base_module: nn.Module | None = model_or_fn
        else:
            self.base_module = None
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("var", torch.as_tensor(var, dtype=torch.float32).clamp(min=0.0))
        self.clip = float(clip)
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = self.mean.to(device=x.device, dtype=x.dtype)
        v = self.var.to(device=x.device, dtype=x.dtype)
        if m.ndim == 1 and x.ndim == 2 and x.shape[1] == m.shape[0]:
            m = m.view(1, -1)
            v = v.view(1, -1)
        normed = (x - m) / torch.sqrt(v + self.eps)
        if self.clip > 0.0:
            normed = normed.clamp(-self.clip, self.clip)
        return unwrap_model_outputs(self._base_model(normed))


def _canonical_preprocessing(preprocessing: Mapping[str, Any] | str | Path | None) -> dict[str, Any]:
    if preprocessing is None:
        return {"mode": "raw_inputs"}
    if isinstance(preprocessing, (str, Path)):
        p = Path(preprocessing).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Preprocessing config not found: {p}")
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise TypeError("Preprocessing config JSON must be a JSON object.")
        return dict(raw)
    return dict(preprocessing)


def build_preprocessing_wrapper(
    model_or_fn: Callable[[torch.Tensor], torch.Tensor],
    preprocessing: Mapping[str, Any] | str | Path | None,
) -> tuple[Callable[[torch.Tensor], torch.Tensor], dict[str, Any]]:
    """Wrap a model with declared normalization or frozen DRL obs_rms_state preprocessing."""
    spec = _canonical_preprocessing(preprocessing)
    mode = str(spec.get("mode", "")).strip().lower()
    if not mode:
        if "obs_rms_state" in spec or ("mean" in spec and "var" in spec):
            mode = "obs_rms_state"
        elif "mean" in spec and "std" in spec:
            mode = "mean_std"
        else:
            mode = "raw_inputs"

    if mode == "raw_inputs":
        norm_spec: dict[str, Any] = {"mode": "raw_inputs"}
        if "clip_bounds" in spec:
            norm_spec["clip_bounds"] = spec["clip_bounds"]
        return model_or_fn, norm_spec

    if mode == "mean_std":
        mean = [float(v) for v in spec["mean"]]
        std = [float(v) for v in spec["std"]]
        if len(mean) == 0 or len(mean) != len(std):
            raise ValueError("mean_std preprocessing requires equal-length non-empty mean and std.")
        if any(s <= 0.0 for s in std):
            raise ValueError("mean_std preprocessing requires strictly positive std entries.")
        wrapped: Callable[[torch.Tensor], torch.Tensor] = NormalizedModelWrapper(
            model_or_fn, mean=mean, std=std
        )
        norm_spec = {"mode": "mean_std", "mean": mean, "std": std}
        if "clip_bounds" in spec:
            norm_spec["clip_bounds"] = spec["clip_bounds"]
        return wrapped, norm_spec

    if mode == "obs_rms_state":
        rms = spec.get("obs_rms_state", spec)
        if not isinstance(rms, Mapping) or "mean" not in rms or "var" not in rms:
            raise ValueError("obs_rms_state preprocessing requires 'mean' and 'var' vectors.")
        mean = [float(v) for v in rms["mean"]]
        var = [float(v) for v in rms["var"]]
        if len(mean) == 0 or len(mean) != len(var):
            raise ValueError("obs_rms_state requires equal-length non-empty mean and var.")
        clip = float(rms.get("clip", spec.get("clip", 10.0)))
        eps = float(rms.get("eps", spec.get("eps", 1e-8)))
        wrapped = _FrozenObsRmsWrapper(model_or_fn, mean=mean, var=var, clip=clip, eps=eps)
        norm_spec = {
            "mode": "obs_rms_state",
            "obs_rms_state": {"mean": mean, "var": var, "clip": clip, "eps": eps},
        }
        return wrapped, norm_spec

    raise ValueError(
        f"Unsupported preprocessing mode '{mode}'. Use 'raw_inputs', 'mean_std', or 'obs_rms_state'."
    )


def _tensor_from_array_like(val: Any) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        return val.detach().clone()
    arr = np.asarray(val)
    return torch.from_numpy(np.ascontiguousarray(arr))


def load_samples_archive(
    samples: str | Path | torch.Tensor | tuple[torch.Tensor, torch.Tensor] | Mapping[str, Any],
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, dict[str, Any]]:
    """Load fixed evaluation inputs, optional labels, and optional reference outputs safely."""
    meta: dict[str, Any] = {"source_kind": "in_memory", "file_sha256": None, "file_name": None}
    ref_out: torch.Tensor | None = None
    placeholder_flagged = False

    if isinstance(samples, torch.Tensor):
        x = samples.detach().clone()
        y: torch.Tensor | None = None
    elif isinstance(samples, tuple) and len(samples) == 2:
        x = _tensor_from_array_like(samples[0])
        y = _tensor_from_array_like(samples[1])
    elif isinstance(samples, Mapping):
        x_key = next((k for k in ("x", "inputs", "observations", "x_eval") if k in samples), None)
        if x_key is None:
            raise ValueError("Samples mapping must contain one of: 'x', 'inputs', 'observations', 'x_eval'.")
        x = _tensor_from_array_like(samples[x_key])
        y_key = next((k for k in ("y", "labels", "targets", "y_eval") if k in samples), None)
        y = _tensor_from_array_like(samples[y_key]) if y_key is not None else None
        r_key = next(
            (k for k in ("reference_outputs", "expected_outputs", "logits", "outputs") if k in samples),
            None,
        )
        if r_key is not None:
            ref_out = _tensor_from_array_like(samples[r_key])
        if bool(samples.get("placeholder", False)):
            placeholder_flagged = True
    elif isinstance(samples, (str, Path)):
        p = Path(samples).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Samples file not found: {p}")
        meta = {
            "source_kind": f"file:{p.suffix.lower()}",
            "file_name": p.name,
            "file_path": str(p),
            "file_sha256": _sha256_file(p),
        }
        suf = p.suffix.lower()
        if suf == ".npz":
            try:
                loaded = np.load(p, allow_pickle=False)
            except (BadZipFile, EOFError, ValueError, OSError) as exc:
                raise ValueError(f"Cannot safely read NPZ archive without pickle ({p.name}): {exc}") from exc
            if not isinstance(loaded, np.lib.npyio.NpzFile):
                raise ValueError(f"Expected an NPZ archive at {p.name}.")
            with loaded as data:
                keys = set(data.files)
                x_key = next((k for k in ("x", "inputs", "observations", "x_eval") if k in keys), None)
                if x_key is None:
                    raise ValueError(
                        f"NPZ archive {p.name} must contain an input array named "
                        "'x', 'inputs', 'observations', or 'x_eval'."
                    )
                x = torch.from_numpy(np.ascontiguousarray(data[x_key]))
                y_key = next((k for k in ("y", "labels", "targets", "y_eval") if k in keys), None)
                y = torch.from_numpy(np.ascontiguousarray(data[y_key])) if y_key is not None else None
                r_key = next(
                    (k for k in ("reference_outputs", "expected_outputs", "logits", "outputs") if k in keys),
                    None,
                )
                if r_key is not None:
                    ref_out = torch.from_numpy(np.ascontiguousarray(data[r_key]))
                if "placeholder" in keys and bool(np.asarray(data["placeholder"]).reshape(-1)[0]):
                    placeholder_flagged = True
        elif suf == ".npy":
            arr = np.load(p, allow_pickle=False)
            x = torch.from_numpy(np.ascontiguousarray(arr))
            y = None
        elif suf in (".pt", ".pth"):
            obj = torch.load(p, map_location="cpu", weights_only=True)
            if isinstance(obj, torch.Tensor):
                x, y = obj.detach().clone(), None
            elif isinstance(obj, Mapping):
                return load_samples_archive(obj)
            else:
                raise ValueError(f"Unsupported tensor payload in {p.name}.")
        else:
            raise ValueError(f"Unsupported samples format '{suf}'. Use .npz, .npy, or .pt.")
    else:
        raise TypeError("samples must be a path, Tensor, (x, y) tuple, or mapping.")

    meta["placeholder_flagged"] = placeholder_flagged
    return x, y, ref_out, meta


def _load_reference_outputs(ref: str | Path | torch.Tensor | np.ndarray) -> tuple[torch.Tensor, str | None]:
    if isinstance(ref, torch.Tensor):
        return ref.detach().clone(), None
    if isinstance(ref, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(ref)), None
    p = Path(ref).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Reference outputs file not found: {p}")
    sha = _sha256_file(p)
    suf = p.suffix.lower()
    if suf == ".npy":
        return torch.from_numpy(np.ascontiguousarray(np.load(p, allow_pickle=False))), sha
    if suf == ".npz":
        with np.load(p, allow_pickle=False) as data:
            r_key = next(
                (k for k in ("reference_outputs", "expected_outputs", "logits", "outputs") if k in data.files),
                data.files[0] if len(data.files) == 1 else None,
            )
            if r_key is None:
                raise ValueError(f"Reference NPZ {p.name} needs 'reference_outputs'/'logits' or a single array.")
            return torch.from_numpy(np.ascontiguousarray(data[r_key])), sha
    if suf in (".pt", ".pth"):
        obj = torch.load(p, map_location="cpu", weights_only=True)
        if not isinstance(obj, torch.Tensor):
            raise ValueError(f"Reference tensor file {p.name} must contain a torch.Tensor.")
        return obj.detach().clone(), sha
    raise ValueError(f"Unsupported reference outputs format '{suf}'.")


def _validate_samples_not_placeholder(x: torch.Tensor, y: torch.Tensor | None, meta: Mapping[str, Any]) -> str | None:
    if x.ndim < 2 or x.shape[0] == 0 or x.numel() == 0:
        return "empty_samples: Evaluation tensor must have shape (N, ...) with N >= 1."
    if not torch.isfinite(x).all():
        return "nonfinite_samples: Evaluation inputs contain NaN or Inf values."
    if y is not None:
        if y.ndim == 0 or y.shape[0] != x.shape[0]:
            return f"label_count_mismatch: Expected {x.shape[0]} labels, got shape {tuple(y.shape)}."
        if y.is_floating_point() and not torch.isfinite(y).all():
            return "nonfinite_labels: Evaluation labels contain NaN or Inf values."
    if bool(meta.get("placeholder_flagged", False)):
        return "placeholder_samples: Sample archive is explicitly marked as placeholder data."
    xf = x.detach().to(torch.float64)
    if x.is_complex():
        xf = torch.cat([x.real.to(torch.float64), x.imag.to(torch.float64)], dim=-1)
    if float(xf.abs().max().item()) == 0.0:
        return "placeholder_samples: All evaluation inputs are identically zero."
    if x.shape[0] >= 2 and float(xf.std(unbiased=False).item()) <= 1e-12:
        return "placeholder_samples: Evaluation inputs are constant (zero variance across all samples)."
    return None


def _discover_model_candidate(
    model_or_dir: str | Path,
    samples_path: Path | None,
) -> tuple[Path | None, str | None]:
    target = Path(model_or_dir).resolve()
    if not target.exists():
        return None, f"model_not_found: Path does not exist: {target}"
    if target.is_file():
        if target.suffix.lower() not in _MODEL_SUFFIXES:
            return None, (
                f"unsupported_model_format: File '{target.name}' is not a supported serialized "
                f"model artifact ({', '.join(_MODEL_SUFFIXES)})."
            )
        return target, None
    if not target.is_dir():
        return None, f"invalid_model_path: Expected a model file or drop directory, got {target}"

    candidates: list[Path] = []
    for entry in sorted(target.iterdir()):
        if not entry.is_file() or entry.is_symlink():
            continue
        if samples_path is not None and entry.resolve() == samples_path.resolve():
            continue
        if entry.suffix.lower() in _MODEL_SUFFIXES:
            candidates.append(entry)

    if len(candidates) == 0:
        return None, (
            f"no_model_found: No serialized model ({', '.join(_MODEL_SUFFIXES)}) found in '{target}'."
        )
    if len(candidates) > 1:
        names = ", ".join(p.name for p in candidates)
        return None, (
            f"ambiguous_multiple_models: Found {len(candidates)} model artifacts in '{target}' "
            f"({names}). Pass the exact model file path or leave a single artifact in the drop directory."
        )
    return candidates[0], None


def _load_serialized_model(
    model_path: Path,
    *,
    device: str = "cpu",
) -> tuple[Callable[[torch.Tensor], torch.Tensor] | None, str, str, str | None]:
    """Return (adapter, format_name, adapter_name, rejection_reason)."""
    suf = model_path.suffix.lower()
    if suf == ".onnx":
        try:
            adapter: Callable[[torch.Tensor], torch.Tensor] = wrap_onnx_model(model_path)
            return adapter, "onnx", "OnnxModelAdapter", None
        except ImportError:
            return (
                None,
                "onnx",
                "OnnxModelAdapter",
                (
                    "missing_optional_dependency:onnxruntime — Install optional `onnxruntime` "
                    "(`pip install onnxruntime`) to onboard .onnx models."
                ),
            )
        except Exception as exc:  # noqa: BLE001
            return None, "onnx", "OnnxModelAdapter", f"onnx_load_failed: {exc}"

    # Try TorchScript first for .pt/.pts/.pth/.jit
    try:
        ts_adapter = wrap_torchscript_model(model_path, device=device)
        return ts_adapter, "torchscript", "TorchScriptModelAdapter", None
    except Exception as ts_exc:  # noqa: BLE001
        # Check if it's a raw weight-only state_dict checkpoint
        reason_detail = str(ts_exc)
        try:
            loaded = torch.load(model_path, map_location="cpu", weights_only=True)
            if isinstance(loaded, Mapping) and loaded and all(isinstance(v, torch.Tensor) for v in loaded.values()):
                return (
                    None,
                    "pytorch_state_dict",
                    "none",
                    (
                        "unrecognized_weight_only_checkpoint: "
                        f"'{model_path.name}' contains raw state_dict weights without model architecture "
                        "(cannot safely instantiate automatically). Export as TorchScript/ONNX or wire "
                        "the model class explicitly in adv_eval/interface.py."
                    ),
                )
        except Exception as sd_exc:  # noqa: BLE001
            reason_detail = f"{reason_detail}; weights_only_probe={sd_exc}"
        return (
            None,
            "unrecognized_pytorch_artifact",
            "none",
            (
                "unrecognized_weight_only_checkpoint: "
                f"'{model_path.name}' is not a valid TorchScript archive ({reason_detail}). "
                "Export as TorchScript/ONNX or provide VictimInterface in adv_eval/interface.py."
            ),
        )


def inspect_assets(
    model_or_dir: str | Path | Callable[[torch.Tensor], torch.Tensor],
    samples: str | Path | torch.Tensor | tuple[torch.Tensor, torch.Tensor] | Mapping[str, Any],
    *,
    reference_outputs: str | Path | torch.Tensor | np.ndarray | None = None,
    preprocessing: Mapping[str, Any] | str | Path | None = None,
    out_dir: str | Path | None = None,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    device: str = "cpu",
) -> dict[str, Any]:
    """Onboard and verify a customer model artifact + fixed evaluation samples before red-teaming."""
    t0 = time.perf_counter()
    reasons: list[str] = []
    warnings: list[str] = []

    samples_path = Path(samples).resolve() if isinstance(samples, (str, Path)) else None
    prep_spec: dict[str, Any] = {"mode": "raw_inputs"}
    prep_sha = hashlib.sha256(
        json.dumps(prep_spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    model_info: dict[str, Any] = {
        "source": str(model_or_dir) if isinstance(model_or_dir, (str, Path)) else type(model_or_dir).__name__,
        "resolved_path": None,
        "format": "unknown",
        "adapter": "none",
        "file_sha256": None,
        "fingerprint": None,
    }
    adapter: Callable[[torch.Tensor], torch.Tensor] | None = None

    if isinstance(model_or_dir, (str, Path)):
        model_file, disc_err = _discover_model_candidate(model_or_dir, samples_path)
        if disc_err is not None or model_file is None:
            reasons.append(disc_err or "no_model_found")
        else:
            model_info["resolved_path"] = str(model_file)
            adapter, fmt, adp_name, load_err = _load_serialized_model(model_file, device=device)
            model_info["format"] = fmt
            model_info["adapter"] = adp_name
            if adapter is not None:
                loaded_sha = getattr(adapter, "loaded_file_sha256", None)
                bound_at = str(getattr(adapter, "identity_bound_at", ""))
                model_info["file_sha256"] = loaded_sha
                model_info["primary_file_sha256"] = getattr(adapter, "primary_file_sha256", None) or loaded_sha
                model_info["identity_bound_at"] = bound_at or None
                model_info["identity_source"] = getattr(adapter, "identity_source", None)
                ext_files = getattr(adapter, "external_data_files", None)
                if ext_files:
                    model_info["external_data_files"] = list(ext_files)
                if loaded_sha is None and bound_at.startswith("degraded_"):
                    warnings.append(
                        "degraded_model_file_identity: External weight files could not be load-bound; "
                        "strict --require-file-identity will HOLD."
                    )
            else:
                model_info["file_sha256"] = _sha256_file(model_file)
            if load_err is not None:
                reasons.append(load_err)
    elif callable(model_or_dir):
        adapter = model_or_dir
        if isinstance(model_or_dir, TorchScriptModelAdapter):
            model_info["format"] = "torchscript"
            model_info["adapter"] = "TorchScriptModelAdapter"
            if model_or_dir.loaded_file_sha256:
                model_info["resolved_path"] = str(model_or_dir.model_path) if model_or_dir.model_path else None
                model_info["file_sha256"] = model_or_dir.loaded_file_sha256
                model_info["identity_bound_at"] = getattr(model_or_dir, "identity_bound_at", "model_load")
                model_info["identity_source"] = getattr(model_or_dir, "identity_source", "loaded_file_bytes")
        elif isinstance(model_or_dir, OnnxModelAdapter):
            model_info["format"] = "onnx"
            model_info["adapter"] = "OnnxModelAdapter"
            model_info["resolved_path"] = str(model_or_dir.model_path) if model_or_dir.model_path else None
            model_info["file_sha256"] = model_or_dir.loaded_file_sha256
            model_info["primary_file_sha256"] = getattr(model_or_dir, "primary_file_sha256", None)
            model_info["identity_bound_at"] = getattr(model_or_dir, "identity_bound_at", None)
            model_info["identity_source"] = getattr(model_or_dir, "identity_source", None)
            if getattr(model_or_dir, "external_data_files", None):
                model_info["external_data_files"] = list(model_or_dir.external_data_files)
        elif isinstance(model_or_dir, nn.Module):
            model_info["format"] = "pytorch_nn_module"
            model_info["adapter"] = type(model_or_dir).__name__
        else:
            model_info["format"] = "custom_callable"
            model_info["adapter"] = type(model_or_dir).__name__
    else:
        reasons.append("invalid_model_argument: Expected a model path, drop directory, or callable.")

    x: torch.Tensor | None = None
    y: torch.Tensor | None = None
    bundled_ref: torch.Tensor | None = None
    sample_meta: dict[str, Any] = {}
    try:
        x, y, bundled_ref, sample_meta = load_samples_archive(samples)
        s_err = _validate_samples_not_placeholder(x, y, sample_meta)
        if s_err is not None:
            reasons.append(s_err)
    except Exception as exc:  # noqa: BLE001
        reasons.append(f"invalid_samples: {exc}")

    ref_tensor: torch.Tensor | None = None
    ref_sha: str | None = None
    if reference_outputs is not None:
        try:
            ref_tensor, ref_sha = _load_reference_outputs(reference_outputs)
        except Exception as exc:  # noqa: BLE001
            reasons.append(f"invalid_reference_outputs: {exc}")
    elif bundled_ref is not None:
        ref_tensor = bundled_ref

    # Wrap preprocessing cleanly
    wrapped_model = adapter
    if adapter is not None:
        try:
            wrapped_model, prep_spec = build_preprocessing_wrapper(adapter, preprocessing)
            prep_sha = hashlib.sha256(
                json.dumps(prep_spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            model_info["fingerprint"] = compute_model_fingerprint(adapter)
        except Exception as exc:  # noqa: BLE001
            reasons.append(f"invalid_preprocessing: {exc}")

    dataset_info: dict[str, Any] = {
        "source_kind": sample_meta.get("source_kind"),
        "file_name": sample_meta.get("file_name"),
        "file_sha256": sample_meta.get("file_sha256"),
        "num_samples": int(x.shape[0]) if x is not None and x.ndim >= 1 else 0,
        "input_shape": list(x.shape) if x is not None else None,
        "input_dtype": str(x.dtype) if x is not None else None,
        "has_labels": y is not None,
        "label_shape": list(y.shape) if y is not None else None,
        "label_dtype": str(y.dtype) if y is not None else None,
        "full_dataset_fingerprint": None,
    }
    if x is not None and not reasons:
        if y is not None:
            fp = compute_dataset_fingerprint(x, y, max_samples=None, scheme="wannado-eval-full-v1")
            fp["all_evaluated_samples"] = True
            dataset_info["full_dataset_fingerprint"] = fp
        else:
            dummy_y = torch.zeros(x.shape[0], dtype=torch.int64)
            fp = compute_dataset_fingerprint(x, dummy_y, max_samples=None, scheme="wannado-eval-full-v1")
            fp["all_evaluated_samples"] = True
            fp["labels_synthesized_for_input_only_hash"] = True
            dataset_info["full_dataset_fingerprint"] = fp

    forward_info: dict[str, Any] = {
        "executed": False,
        "output_shape": None,
        "output_dtype": None,
        "outputs_finite": None,
        "clean_accuracy": None,
        "reference_parity": {
            "checked": False,
            "passed": None,
            "atol": float(atol),
            "rtol": float(rtol),
            "max_abs_diff": None,
            "max_rel_diff": None,
            "reference_sha256": ref_sha,
        },
    }

    if wrapped_model is not None and x is not None and not reasons:
        try:
            dev = infer_model_device(wrapped_model, torch.device(device))
            with eval_mode(wrapped_model), torch.no_grad():
                out = unwrap_model_outputs(wrapped_model(x.to(dev))).detach().cpu()
            finite_ok = bool(torch.isfinite(out).all().item())
            forward_info["executed"] = True
            forward_info["output_shape"] = list(out.shape)
            forward_info["output_dtype"] = str(out.dtype)
            forward_info["outputs_finite"] = finite_ok
            if not finite_ok:
                reasons.append("nonfinite_model_outputs: Clean forward pass produced NaN or Inf.")
            elif y is not None and out.ndim >= 2 and y.dtype in (
                torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8, torch.long
            ):
                preds = predict_labels(out)
                y_cmp = y.squeeze(1) if preds.ndim == 1 and y.ndim == 2 and y.shape[1] == 1 else y
                if preds.shape == y_cmp.shape:
                    forward_info["clean_accuracy"] = round(float((preds == y_cmp).float().mean().item()), 6)

            if ref_tensor is not None and finite_ok:
                ref_cpu = ref_tensor.detach().cpu()
                parity = forward_info["reference_parity"]
                parity["checked"] = True
                if tuple(out.shape) != tuple(ref_cpu.shape):
                    parity["passed"] = False
                    reasons.append(
                        f"reference_parity_shape_mismatch: Model output shape {tuple(out.shape)} "
                        f"!= reference shape {tuple(ref_cpu.shape)}."
                    )
                elif not torch.isfinite(ref_cpu).all():
                    parity["passed"] = False
                    reasons.append("nonfinite_reference_outputs: Reference outputs contain NaN or Inf.")
                else:
                    a64 = out.to(torch.float64)
                    b64 = ref_cpu.to(torch.float64)
                    diff = (a64 - b64).abs()
                    max_abs = float(diff.max().item())
                    denom = b64.abs().clamp(min=1e-12)
                    max_rel = float((diff / denom).max().item())
                    ok_close = bool(torch.allclose(a64, b64, atol=float(atol), rtol=float(rtol)))
                    parity["max_abs_diff"] = max_abs
                    parity["max_rel_diff"] = max_rel
                    parity["passed"] = ok_close
                    if not ok_close:
                        reasons.append(
                            f"reference_parity_failed: max_abs_diff={max_abs:.3e}, max_rel_diff={max_rel:.3e} "
                            f"exceeded tolerance (atol={atol}, rtol={rtol})."
                        )
        except Exception as exc:  # noqa: BLE001
            reasons.append(f"clean_forward_failed: {exc}")

    if x is not None and x.shape[0] < 32 and not reasons:
        warnings.append(
            f"Sample count ({x.shape[0]}) is below recommended minimum (32) for statistical robustness bounds."
        )

    intake_ready = len(reasons) == 0 and bool(forward_info["executed"])
    receipt: dict[str, Any] = {
        "schema_version": "1.0.0",
        "intake_status": "READY" if intake_ready else "REJECTED",
        "admission_decision": "NOT_EVALUATED_INTAKE_ONLY",
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
        "model": model_info,
        "samples": dataset_info,
        "preprocessing": prep_spec,
        "preprocessing_sha256": prep_sha,
        "clean_forward": forward_info,
        "rejection_reasons": reasons,
        "warnings": warnings,
        "capability_matrix": CAPABILITY_MATRIX,
        "next_step": (
            "Run `wannado-adv verify` + `wannado-adv review --policy release.json` to evaluate security pillars."
            if intake_ready
            else "Resolve the listed intake rejection reasons before running security verification."
        ),
    }

    if out_dir is not None:
        out_root = Path(out_dir).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        out_path = out_root / "intake.json"
        out_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        receipt["saved_path"] = str(out_path)

    return receipt


def format_intake_terminal(receipt: Mapping[str, Any]) -> str:
    """Render a crisp terminal summary for `wannado-adv intake`."""
    status = str(receipt.get("intake_status", "REJECTED"))
    model = receipt.get("model", {})
    samples = receipt.get("samples", {})
    fwd = receipt.get("clean_forward", {})
    parity = fwd.get("reference_parity", {})
    lines = [
        (
            f"[wannado-adv intake: {status}] (admission={receipt.get('admission_decision')}, "
            f"elapsed={receipt.get('elapsed_seconds')}s)"
        ),
        (
            f"  Model        : format={model.get('format')} | adapter={model.get('adapter')} | "
            f"sha256={str(model.get('file_sha256') or (model.get('fingerprint') or {}).get('sha256') or '-')[:16]}"
        ),
        (
            f"  Samples      : N={samples.get('num_samples')} | input={samples.get('input_shape')} "
            f"({samples.get('input_dtype')}) | labels={samples.get('has_labels')}"
        ),
        (
            f"  Preprocessing: {receipt.get('preprocessing', {}).get('mode', 'raw_inputs')} "
            f"(sha256={str(receipt.get('preprocessing_sha256', ''))[:16]})"
        ),
    ]
    if fwd.get("executed"):
        acc = fwd.get("clean_accuracy")
        acc_str = f" | clean_acc={acc * 100:.2f}%" if isinstance(acc, (int, float)) else ""
        lines.append(
            f"  Clean Forward: output={fwd.get('output_shape')} ({fwd.get('output_dtype')}) | "
            f"finite={fwd.get('outputs_finite')}{acc_str}"
        )
    if parity.get("checked"):
        p_lbl = "PASS" if parity.get("passed") else "FAIL"
        lines.append(
            f"  Parity Check : {p_lbl} (max_abs={parity.get('max_abs_diff')}, "
            f"max_rel={parity.get('max_rel_diff')}, atol={parity.get('atol')}, rtol={parity.get('rtol')})"
        )
    if receipt.get("rejection_reasons"):
        lines.append("  Rejection Reasons:")
        lines.extend(f"    - {r}" for r in receipt["rejection_reasons"])
    if receipt.get("warnings"):
        lines.append("  Warnings:")
        lines.extend(f"    - {w}" for w in receipt["warnings"])
    if receipt.get("saved_path"):
        lines.append(f"  Receipt JSON : {receipt['saved_path']}")
    lines.append(f"  Next Step    : {receipt.get('next_step')}")
    return "\n".join(lines)


__all__ = [
    "CAPABILITY_MATRIX",
    "build_preprocessing_wrapper",
    "format_intake_terminal",
    "inspect_assets",
    "load_samples_archive",
]
