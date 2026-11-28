"""Production runtime adapters (ONNX / TorchScript) & Quantization-Shift Differential Red-Teaming.

Addresses real-world deployment robustness where FP32 models that pass training-time checks
collapse after FP16/INT8 quantization or export to ONNX Runtime / TorchScript.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from wannado.adv.attacks.blackbox_score.square_andriushchenko2020 import square_attack
from wannado.adv.attacks.first_order.apgd_ce_croce2020 import apgd_ce
from wannado.adv.core.losses import predict_labels, unwrap_model_outputs
from wannado.adv.core.utils import eval_mode, infer_model_device, materialize_eval_tensors


def _resolve_output_index(num_outputs: int, output_index: int) -> int:
    """Normalize negative output indices and reject out-of-range selections."""
    if num_outputs <= 0:
        raise ValueError("Model exposes zero outputs.")
    idx = int(output_index)
    norm_idx = idx + num_outputs if idx < 0 else idx
    if norm_idx < 0 or norm_idx >= num_outputs:
        raise IndexError(
            f"output_index={output_index} out of range for model with {num_outputs} output(s)."
        )
    return norm_idx


def _select_evaluated_output(raw_outputs: Any, output_index: int = 0) -> torch.Tensor:
    """Select and unwrap the exact output tensor evaluated by scoring/auditing."""
    if isinstance(raw_outputs, torch.Tensor):
        _resolve_output_index(1, output_index)
        return raw_outputs
    if isinstance(raw_outputs, (tuple, list)):
        sel = _resolve_output_index(len(raw_outputs), output_index)
        return unwrap_model_outputs(raw_outputs[sel])
    _resolve_output_index(1, output_index)
    return unwrap_model_outputs(raw_outputs)


def _iter_onnx_graph_tensors(graph: Any) -> Any:
    """Yield every TensorProto inside an ONNX graph and its nested subgraphs."""
    yield from getattr(graph, "initializer", ())
    for s_init in getattr(graph, "sparse_initializer", ()):
        if getattr(s_init, "HasField", lambda _n: False)("values"):
            yield s_init.values
        if getattr(s_init, "HasField", lambda _n: False)("indices"):
            yield s_init.indices
    for node in getattr(graph, "node", ()):
        for attr in getattr(node, "attribute", ()):
            if getattr(attr, "HasField", lambda _n: False)("t"):
                yield attr.t
            yield from getattr(attr, "tensors", ())
            if getattr(attr, "HasField", lambda _n: False)("g"):
                yield from _iter_onnx_graph_tensors(attr.g)
            for g_item in getattr(attr, "graphs", ()):
                yield from _iter_onnx_graph_tensors(g_item)


def _bind_and_inline_onnx_bytes(onnx_path: Path, raw_bytes: bytes) -> dict[str, Any]:
    """Bind primary `.onnx` bytes and any external weight files at model load time.

    When an ONNX model references external tensor files, reads and hashes each safe local
    external file once, computes a composite bundle SHA-256 covering both header and external
    weights, and inlines the external tensor bytes so ONNX Runtime never re-reads mutable disk
    paths after load. Degrades explicitly (`loaded_file_sha256=None`) whenever external weights
    cannot be safely resolved or bound.
    """
    main_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        import onnx  # type: ignore[import-not-found]
    except ImportError:
        return {
            "status": "no_onnx_parser",
            "inlined_bytes": raw_bytes,
            "loaded_file_sha256": main_sha,
            "primary_file_sha256": main_sha,
            "external_data_files": [],
            "identity_source": "loaded_file_bytes",
            "identity_bound_at": "model_load",
        }

    try:
        model_proto = onnx.load_from_string(raw_bytes)
        all_tensors = list(_iter_onnx_graph_tensors(model_proto.graph))
        ext_tensors = [t for t in all_tensors if int(getattr(t, "data_location", 0)) == 1]
    except Exception:  # noqa: BLE001
        return {
            "status": "onnx_parse_failed",
            "inlined_bytes": raw_bytes,
            "loaded_file_sha256": main_sha,
            "primary_file_sha256": main_sha,
            "external_data_files": [],
            "identity_source": "loaded_file_bytes",
            "identity_bound_at": "model_load",
        }

    if not ext_tensors:
        return {
            "status": "single_file",
            "inlined_bytes": raw_bytes,
            "loaded_file_sha256": main_sha,
            "primary_file_sha256": main_sha,
            "external_data_files": [],
            "identity_source": "loaded_file_bytes",
            "identity_bound_at": "model_load",
        }

    base_dir = onnx_path.parent.resolve()
    file_bytes_cache: dict[str, bytes] = {}
    tensor_bindings: list[dict[str, Any]] = []

    def _degrade(source: str, note: str) -> dict[str, Any]:
        return {
            "status": "degraded",
            "inlined_bytes": None,
            "loaded_file_sha256": None,
            "primary_file_sha256": main_sha,
            "external_data_files": [],
            "identity_source": source,
            "identity_bound_at": "degraded_incomplete_external_data",
            "note": note,
        }

    for t in ext_tensors:
        ext_map = {str(e.key): str(e.value) for e in getattr(t, "external_data", ())}
        rel_loc = ext_map.get("location", "").strip()
        if not rel_loc:
            return _degrade("onnx_degraded_missing_external_location", "External tensor lacks location.")
        rel_path = Path(rel_loc)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            return _degrade(
                "onnx_degraded_unsafe_external_data",
                f"External tensor location '{rel_loc}' escapes the model directory.",
            )
        ext_p = base_dir / rel_path
        if ext_p.is_symlink():
            return _degrade(
                "onnx_degraded_unsafe_external_data",
                f"External weight path '{rel_loc}' is a symlink.",
            )
        try:
            resolved_ext = ext_p.resolve()
        except OSError:
            return _degrade(
                "onnx_degraded_missing_external_data",
                f"Cannot resolve external weight path '{rel_loc}'.",
            )
        if not resolved_ext.is_relative_to(base_dir) or not resolved_ext.is_file():
            return _degrade(
                "onnx_degraded_missing_external_data",
                f"External weight file '{rel_loc}' is missing or outside model directory.",
            )
        posix_rel = rel_path.as_posix()
        fbytes = file_bytes_cache.get(posix_rel)
        if fbytes is None:
            fbytes = resolved_ext.read_bytes()
            file_bytes_cache[posix_rel] = fbytes
        try:
            offset = int(ext_map.get("offset", "0"))
            length = int(ext_map["length"]) if "length" in ext_map else (len(fbytes) - offset)
        except ValueError:
            return _degrade(
                "onnx_degraded_invalid_external_metadata",
                f"Non-integer external offset/length for tensor '{t.name}'.",
            )
        if offset < 0 or length < 0 or offset + length > len(fbytes):
            return _degrade(
                "onnx_degraded_invalid_external_range",
                f"External tensor '{t.name}' range [{offset}, {offset + length}) exceeds file size.",
            )
        slice_b = fbytes[offset : offset + length]
        t.raw_data = slice_b
        t.ClearField("external_data")
        t.data_location = 0
        tensor_bindings.append(
            {
                "tensor": str(t.name),
                "location": posix_rel,
                "offset": offset,
                "length": length,
                "slice_sha256": hashlib.sha256(slice_b).hexdigest(),
            }
        )

    ext_files_meta = [
        {
            "location": loc,
            "sha256": hashlib.sha256(fbytes).hexdigest(),
            "bytes": len(fbytes),
        }
        for loc, fbytes in sorted(file_bytes_cache.items())
    ]
    bundle_manifest = {
        "scheme": "wannado-onnx-external-bundle-v1",
        "primary_onnx_sha256": main_sha,
        "primary_onnx_bytes": len(raw_bytes),
        "external_files": ext_files_meta,
        "external_tensors": sorted(tensor_bindings, key=lambda x: (x["tensor"], x["location"], x["offset"])),
    }
    composite_sha = hashlib.sha256(
        json.dumps(bundle_manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    try:
        inlined_bytes = model_proto.SerializeToString()
    except Exception as exc:  # noqa: BLE001
        return _degrade("onnx_degraded_serialize_failed", f"Cannot serialize inlined ONNX bundle: {exc}")

    return {
        "status": "bound_external",
        "inlined_bytes": inlined_bytes,
        "loaded_file_sha256": composite_sha,
        "primary_file_sha256": main_sha,
        "external_data_files": ext_files_meta,
        "identity_source": "loaded_onnx_with_external_data",
        "identity_bound_at": "model_load",
    }


class OnnxModelAdapter:
    """Wrap an ONNX model path or ``onnxruntime.InferenceSession`` as a ``wannado-adv`` victim callable.

    Requires optional ``onnxruntime`` only when instantiated (zero mandatory core dependency).
    Reads and hashes the exact loaded file bytes (and resolved external weights) at construction
    time (eliminating TOCTOU drift between evaluation and dossier sealing) and degrades explicitly
    whenever path-fallback loading cannot bind complete external weight files.
    """

    def __init__(
        self,
        model_path_or_session: str | Path | Any,
        *,
        input_name: str | None = None,
        output_index: int = 0,
        providers: Sequence[str] | None = None,
    ) -> None:
        self.model_path: Path | None = None
        self.loaded_file_sha256: str | None = None
        self.primary_file_sha256: str | None = None
        self.loaded_file_name: str | None = None
        self.loaded_file_size: int | None = None
        self.external_data_files: list[dict[str, Any]] = []
        self.identity_source: str = "in_memory_ort_session"
        self.identity_bound_at: str = "in_memory_ort_session"
        self._loaded_onnx_bytes: bytes | None = None

        if isinstance(model_path_or_session, (str, Path)):
            try:
                import onnxruntime as ort  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "OnnxModelAdapter requires optional `onnxruntime` (`pip install onnxruntime`)."
                ) from exc
            p = Path(model_path_or_session).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"ONNX model file not found: {p}")
            raw_bytes = p.read_bytes()
            bind = _bind_and_inline_onnx_bytes(p, raw_bytes)
            self.model_path = p
            self.loaded_file_name = p.name
            self.loaded_file_size = len(raw_bytes)
            self.primary_file_sha256 = bind.get("primary_file_sha256")
            self.external_data_files = list(bind.get("external_data_files") or [])
            self.loaded_file_sha256 = bind.get("loaded_file_sha256")
            self.identity_source = str(bind.get("identity_source", "loaded_file_bytes"))
            self.identity_bound_at = str(bind.get("identity_bound_at", "model_load"))
            self._loaded_onnx_bytes = bind.get("inlined_bytes")
            prov = list(providers) if providers is not None else ["CPUExecutionProvider"]
            if self._loaded_onnx_bytes is not None:
                try:
                    self.session = ort.InferenceSession(self._loaded_onnx_bytes, providers=prov)
                except Exception:  # noqa: BLE001
                    # Fallback to disk path when bytes load fails (e.g. missing `onnx` parser for
                    # external-weight models): MUST degrade because external weights were not load-bound!
                    self.session = ort.InferenceSession(str(p), providers=prov)
                    self.loaded_file_sha256 = None
                    self.external_data_files = []
                    self.identity_source = "onnx_path_fallback_unverified_external_data"
                    self.identity_bound_at = "degraded_path_fallback"
                    self._loaded_onnx_bytes = None
            else:
                self.session = ort.InferenceSession(str(p), providers=prov)
        else:
            self.session = model_path_or_session
            self.identity_source = "in_memory_ort_session"
            self.identity_bound_at = "in_memory_ort_session"

        inputs = self.session.get_inputs()
        if not inputs:
            raise ValueError("ONNX session exposes zero inputs.")
        self.input_name = input_name or str(inputs[0].name)
        self._output_index: int = 0
        self.last_ort_requested_outputs: list[str] | None = None
        self.output_index = int(output_index)
        self._input_dtype_str = str(getattr(inputs[0], "type", "")).lower()

    @property
    def output_index(self) -> int:
        return int(getattr(self, "_output_index", 0))

    @output_index.setter
    def output_index(self, value: int) -> None:
        idx = int(value)
        if hasattr(self, "session"):
            self.resolve_evaluated_output(idx)
        self._output_index = idx

    def resolve_evaluated_output(self, output_index: int | None = None) -> dict[str, Any]:
        """Resolve requested output index (supporting negative indices) against current session/graph."""
        req_idx = int(getattr(self, "_output_index", 0) if output_index is None else output_index)
        sess_outputs = list(self.session.get_outputs()) if hasattr(self.session, "get_outputs") else []
        if sess_outputs:
            res_idx = _resolve_output_index(len(sess_outputs), req_idx)
            return {
                "requested_output_index": req_idx,
                "evaluated_output_index": res_idx,
                "evaluated_output_name": str(sess_outputs[res_idx].name),
            }
        loaded_bytes = getattr(self, "_loaded_onnx_bytes", None)
        if loaded_bytes is not None:
            try:
                import onnx  # type: ignore[import-not-found]

                graph_outputs = list(onnx.load_from_string(loaded_bytes).graph.output)
            except Exception:  # noqa: BLE001
                graph_outputs = []
            if graph_outputs:
                res_idx = _resolve_output_index(len(graph_outputs), req_idx)
                return {
                    "requested_output_index": req_idx,
                    "evaluated_output_index": res_idx,
                    "evaluated_output_name": str(graph_outputs[res_idx].name),
                }
        return {
            "requested_output_index": req_idx,
            "evaluated_output_index": req_idx,
            "evaluated_output_name": None,
        }

    @property
    def resolved_output_index(self) -> int:
        return int(self.resolve_evaluated_output()["evaluated_output_index"])

    @property
    def evaluated_output_name(self) -> str | None:
        name = self.resolve_evaluated_output().get("evaluated_output_name")
        return str(name) if name is not None else None

    def _forward_with_selection(self, x: torch.Tensor, selection: Mapping[str, Any]) -> torch.Tensor:
        x_np = x.detach().cpu().numpy()
        if "float16" in self._input_dtype_str:
            x_np = x_np.astype(np.float16, copy=False)
        elif np.issubdtype(x_np.dtype, np.floating):
            x_np = x_np.astype(np.float32, copy=False)
        eval_name = selection.get("evaluated_output_name")
        if eval_name:
            req_names = [str(eval_name)]
            self.last_ort_requested_outputs = list(req_names)
            outputs = self.session.run(req_names, {self.input_name: x_np})
            out_arr = np.asarray(outputs[0])
        else:
            self.last_ort_requested_outputs = None
            outputs = self.session.run(None, {self.input_name: x_np})
            sel_idx = _resolve_output_index(len(outputs), int(selection["requested_output_index"]))
            out_arr = np.asarray(outputs[sel_idx])
        if np.issubdtype(out_arr.dtype, np.floating):
            return torch.from_numpy(out_arr.astype(np.float32, copy=False)).to(device=x.device)
        return torch.from_numpy(out_arr).to(device=x.device)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_with_selection(x, self.resolve_evaluated_output())


def wrap_onnx_model(
    model_path_or_session: str | Path | Any,
    *,
    input_name: str | None = None,
    output_index: int = 0,
    providers: Sequence[str] | None = None,
) -> OnnxModelAdapter:
    """Convenience constructor wrapping an ``.onnx`` artifact or ``onnxruntime.InferenceSession``."""
    return OnnxModelAdapter(
        model_path_or_session,
        input_name=input_name,
        output_index=output_index,
        providers=providers,
    )


class TorchScriptModelAdapter(nn.Module):
    """Wrap a TorchScript ``.pt`` archive or ``torch.jit.ScriptModule`` cleanly for red-teaming.

    Reads and hashes the exact loaded file bytes once at load time (zero TOCTOU drift between
    model loading and dossier sealing), loads ``torch.jit.load`` directly from those bytes,
    and selects ``output_index`` consistently for inference and quantization inspection.
    """

    def __init__(
        self,
        path_or_module: str | Path | torch.jit.ScriptModule,
        *,
        device: str | torch.device | None = None,
        output_index: int = 0,
    ) -> None:
        super().__init__()
        self.model_path: Path | None = None
        self.loaded_file_sha256: str | None = None
        self.loaded_file_name: str | None = None
        self.loaded_file_size: int | None = None
        self._output_index: int = 0
        self.identity_source: str = "in_memory_script_module"
        self.identity_bound_at: str = "in_memory_script_module"
        if isinstance(path_or_module, (str, Path)):
            p = Path(path_or_module).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"TorchScript archive not found: {p}")
            raw_bytes = p.read_bytes()
            self.model_path = p
            self.loaded_file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            self.loaded_file_name = p.name
            self.loaded_file_size = len(raw_bytes)
            self.identity_source = "loaded_file_bytes"
            self.identity_bound_at = "model_load"
            map_loc = torch.device(device) if device is not None else "cpu"
            self.script_module: torch.jit.ScriptModule = torch.jit.load(
                io.BytesIO(raw_bytes), map_location=map_loc
            )
        else:
            self.script_module = path_or_module
            if device is not None:
                self.script_module = self.script_module.to(torch.device(device))
            self.identity_source = "in_memory_script_module"
            self.identity_bound_at = "in_memory_script_module"
        self.output_index = int(output_index)
        self.eval()

    @property
    def output_index(self) -> int:
        return int(getattr(self, "_output_index", 0))

    @output_index.setter
    def output_index(self, value: int) -> None:
        idx = int(value)
        if hasattr(self, "script_module"):
            self.resolve_evaluated_output(idx)
        self._output_index = idx

    def resolve_evaluated_output(self, output_index: int | None = None) -> dict[str, Any]:
        """Resolve requested output index live against the TorchScript inlined graph return."""
        req_idx = int(self._output_index if output_index is None else output_index)
        try:
            _, sel_idx, eval_name, iso_err = _resolve_ts_target_value(
                self.script_module.inlined_graph, req_idx
            )
            return {
                "requested_output_index": req_idx,
                "evaluated_output_index": sel_idx if iso_err is None else req_idx,
                "evaluated_output_name": eval_name if iso_err is None else None,
                "isolation_error": iso_err,
            }
        except IndexError:
            raise
        except Exception as exc:  # noqa: BLE001
            return {
                "requested_output_index": req_idx,
                "evaluated_output_index": req_idx,
                "evaluated_output_name": None,
                "isolation_error": f"TorchScript IR inspection failed: {exc}",
            }

    @property
    def resolved_output_index(self) -> int:
        return int(self.resolve_evaluated_output()["evaluated_output_index"])

    @property
    def evaluated_output_name(self) -> str | None:
        name = self.resolve_evaluated_output().get("evaluated_output_name")
        return str(name) if name is not None else None

    def _forward_with_selection(self, x: torch.Tensor, selection: Mapping[str, Any]) -> torch.Tensor:
        idx_to_use = (
            int(selection["evaluated_output_index"])
            if selection.get("evaluated_output_name") is not None
            else int(selection["requested_output_index"])
        )
        return _select_evaluated_output(self.script_module(x), idx_to_use)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_with_selection(x, self.resolve_evaluated_output())


def wrap_torchscript_model(
    path_or_module: str | Path | torch.jit.ScriptModule,
    *,
    device: str | torch.device | None = None,
    output_index: int = 0,
) -> TorchScriptModelAdapter:
    """Convenience constructor wrapping a TorchScript module or serialized archive."""
    return TorchScriptModelAdapter(path_or_module, device=device, output_index=output_index)


def _quantize_tensor_symmetric(t: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = float((1 << (int(bits) - 1)) - 1)
    if t.ndim >= 2:
        dims = tuple(range(1, t.ndim))
        max_abs = t.detach().abs().amax(dim=dims, keepdim=True).clamp(min=1e-8)
    else:
        max_abs = t.detach().abs().amax().clamp(min=1e-8)
    scale = max_abs / qmax
    q = torch.round(t / scale).clamp(-qmax, qmax)
    return (q * scale).to(dtype=t.dtype)


class _SimulatedQuantizedWrapper(nn.Module):
    """Pure-PyTorch simulated quantized deployment wrapper (weight/activation INT4/INT8 or FP16)."""

    _is_simulated_quantization: bool = True

    def __init__(self, base_model: nn.Module, *, bits: int = 8, mode: str = "weight_int") -> None:
        super().__init__()
        self.mode = str(mode)
        self.bits = int(bits)
        cloned = copy.deepcopy(base_model)
        cloned.eval()
        if self.mode in ("weight_int", "weight_and_act_int"):
            with torch.no_grad():
                for param in cloned.parameters():
                    if param.is_floating_point() and param.numel() > 1:
                        param.copy_(_quantize_tensor_symmetric(param, bits=self.bits))
        elif self.mode == "fp16":
            cloned = cloned.half()
        else:
            raise ValueError(f"Unsupported simulated quantization mode '{mode}'. Use 'weight_int', 'weight_and_act_int', or 'fp16'.")
        self.model = cloned

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "fp16":
            return unwrap_model_outputs(self.model(x.half())).to(dtype=x.dtype)
        if self.mode == "weight_and_act_int":
            x_q = _quantize_tensor_symmetric(x, bits=self.bits)
            return unwrap_model_outputs(self.model(x_q))
        return unwrap_model_outputs(self.model(x))


def make_simulated_quantized_model(
    model: nn.Module,
    *,
    bits: int = 8,
    mode: str = "weight_int",
) -> nn.Module:
    """Create a pure-PyTorch quantized deployment copy (INT8/INT4 weight/activation or FP16) without external engines."""
    return _SimulatedQuantizedWrapper(model, bits=bits, mode=mode)


@dataclass
class QuantizationShiftReport:
    """Differential FP32-vs-Quantized deployment robustness audit report."""

    passed: bool
    num_samples: int
    norm: str
    eps: float
    fp32_clean_acc: float
    quant_clean_acc: float
    clean_drop_pp: float
    fp32_robust_acc: float
    quant_transfer_robust_acc: float
    quant_direct_robust_acc: float
    quant_worst_case_robust_acc: float
    robustness_drop_pp: float
    clean_prediction_flip_rate: float
    adv_prediction_flip_rate: float
    transfer_asr_fp32_to_quant: float
    red_flags: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    quantization_kind: str = "custom_callable"
    quantization_evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_report(self) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        lines = [
            (
                f"[wannado-adv Quantization-Shift Audit: {verdict}] "
                f"(N={self.num_samples}, norm={self.norm}, eps={self.eps:.4g}, kind={self.quantization_kind})"
            ),
            f"  Clean Acc  : FP32={self.fp32_clean_acc * 100:.2f}% -> Quant={self.quant_clean_acc * 100:.2f}% (drop={self.clean_drop_pp * 100:+.2f}pp)",
            (
                f"  Robust Acc : FP32={self.fp32_robust_acc * 100:.2f}% -> Quant(worst)={self.quant_worst_case_robust_acc * 100:.2f}% "
                f"(transfer={self.quant_transfer_robust_acc * 100:.2f}%, direct={self.quant_direct_robust_acc * 100:.2f}%, drop={self.robustness_drop_pp * 100:+.2f}pp)"
            ),
            f"  Flip Rates : clean_flip={self.clean_prediction_flip_rate * 100:.2f}%, adv_flip={self.adv_prediction_flip_rate * 100:.2f}%",
        ]
        if self.red_flags:
            lines.append("  Red Flags:")
            lines.extend(f"    - {rf}" for rf in self.red_flags)
        if self.recommendations:
            lines.append("  Recommendations:")
            lines.extend(f"    - {rec}" for rec in self.recommendations)
        return "\n".join(lines)


_ONNX_QUANT_OPS: frozenset[str] = frozenset(
    {
        "QuantizeLinear",
        "DequantizeLinear",
        "DynamicQuantizeLinear",
        "QLinearConv",
        "QLinearMatMul",
        "QLinearAdd",
        "QLinearMul",
        "QLinearGlobalAveragePool",
        "QGemm",
        "MatMulInteger",
        "ConvInteger",
    }
)

_TORCH_QUANT_ATEN_OPS: frozenset[str] = frozenset(
    {
        "aten::quantize_per_tensor",
        "aten::quantize_per_channel",
        "aten::quantize_per_tensor_dynamic",
        "aten::dequantize",
    }
)

_ONNX_LOW_PREC_ELEM_TYPES: dict[int, str] = {
    2: "uint8",
    3: "int8",
    10: "float16",
    16: "bfloat16",
    21: "uint4",
    22: "int4",
}

_LOW_PREC_TORCH_DTYPES: frozenset[str] = frozenset(
    {
        "torch.qint8",
        "torch.quint8",
        "torch.qint32",
        "torch.int8",
        "torch.uint8",
        "torch.float16",
        "torch.bfloat16",
    }
)


_TS_METADATA_ONLY_OPS: frozenset[str] = frozenset(
    {
        "aten::size",
        "aten::dim",
        "aten::len",
        "aten::numel",
        "prim::NumToTensor",
    }
)

_ONNX_METADATA_ONLY_OPS: frozenset[str] = frozenset({"Shape", "Size"})


def _iter_ts_nodes(block: Any) -> Any:
    for node in block.nodes():
        yield node
        for sub_block in node.blocks():
            yield from _iter_ts_nodes(sub_block)


def _extract_packed_param_dtypes(obj: Any, dtypes: set[str]) -> None:
    """Directly unpack PyTorch C++ quantized packed params to observe real weight tensor dtypes."""
    if obj is None:
        return
    if hasattr(obj, "unpack") and callable(obj.unpack):
        with contextlib.suppress(Exception):
            unpacked = obj.unpack()
            items = unpacked if isinstance(unpacked, (tuple, list)) else (unpacked,)
            for item in items:
                if isinstance(item, torch.Tensor):
                    dtypes.add(str(item.dtype))
            return
    for unpack_op_name in ("linear_unpack", "conv2d_unpack", "conv1d_unpack", "conv3d_unpack"):
        unpack_op = getattr(getattr(torch.ops, "quantized", None), unpack_op_name, None)
        if unpack_op is None:
            continue
        with contextlib.suppress(Exception):
            unpacked = unpack_op(obj)
            items = unpacked if isinstance(unpacked, (tuple, list)) else (unpacked,)
            for item in items:
                if isinstance(item, torch.Tensor):
                    dtypes.add(str(item.dtype))
            return


def _resolve_ts_target_value(
    inlined_graph: Any,
    output_index: int = 0,
) -> tuple[Any | None, int, str | None, str | None]:
    """Resolve the exact TorchScript output Value corresponding to `output_index`."""
    ret_inputs = list(inlined_graph.return_node().inputs())
    if not ret_inputs:
        return None, 0, None, "TorchScript graph exposes zero return values."
    if len(ret_inputs) == 1:
        root_val = ret_inputs[0]
        t_kind = str(root_val.type().kind())
        if t_kind in ("TupleType", "ListType"):
            prod = root_val.node()
            if str(prod.kind()) not in ("prim::TupleConstruct", "prim::ListConstruct"):
                return (
                    None,
                    0,
                    None,
                    (
                        f"Dynamic TorchScript {t_kind} return ({prod.kind()}) cannot be "
                        "statically isolated to the evaluated output."
                    ),
                )
            elems = list(prod.inputs())
            sel_idx = _resolve_output_index(len(elems), output_index)
            target_val = elems[sel_idx]
            eval_name = f"tuple[{sel_idx}]"
            while str(target_val.type().kind()) in ("TupleType", "ListType"):
                sub_prod = target_val.node()
                if str(sub_prod.kind()) not in ("prim::TupleConstruct", "prim::ListConstruct"):
                    return (
                        None,
                        sel_idx,
                        eval_name,
                        (
                            f"Nested dynamic {target_val.type().kind()} return ({sub_prod.kind()}) "
                            "cannot be statically isolated."
                        ),
                    )
                sub_elems = list(sub_prod.inputs())
                if not sub_elems:
                    break
                target_val = sub_elems[0]
            return target_val, sel_idx, eval_name, None
        if t_kind == "TensorType":
            sel_idx = _resolve_output_index(1, output_index)
            return root_val, sel_idx, "tensor[0]", None
        return (
            None,
            0,
            None,
            f"Unsupported TorchScript return type '{t_kind}' for output-traceable inspection.",
        )

    sel_idx = _resolve_output_index(len(ret_inputs), output_index)
    return ret_inputs[sel_idx], sel_idx, f"return[{sel_idx}]", None


def _collect_ts_output_reachable_nodes(target_val: Any) -> set[Any]:
    """Traverse TorchScript inlined_graph backward from the exact selected output Value."""
    visited: set[Any] = set()
    queue: list[Any] = [target_val.node()]
    while queue:
        node = queue.pop()
        if node in visited:
            continue
        visited.add(node)
        kind = str(node.kind())
        if kind == "prim::TupleIndex":
            n_inputs = list(node.inputs())
            if (
                len(n_inputs) == 2
                and str(n_inputs[0].node().kind()) in ("prim::TupleConstruct", "prim::ListConstruct")
                and str(n_inputs[1].node().kind()) == "prim::Constant"
            ):
                idx_val: int | None = None
                with contextlib.suppress(Exception):
                    if n_inputs[1].node().hasAttribute("value"):
                        idx_val = int(n_inputs[1].node().i("value"))
                if idx_val is not None:
                    tup_elems = list(n_inputs[0].node().inputs())
                    norm_i = _resolve_output_index(len(tup_elems), idx_val)
                    elem_src = tup_elems[norm_i].node()
                    if elem_src not in visited:
                        queue.append(elem_src)
                    if n_inputs[1].node() not in visited:
                        queue.append(n_inputs[1].node())
                    continue
        for inp in node.inputs():
            src = inp.node()
            if src not in visited:
                queue.append(src)
        for sub_block in node.blocks():
            ret = sub_block.returnNode()
            if ret not in visited:
                queue.append(ret)
    return visited


def _inspect_torchscript_quantization(
    adapter: TorchScriptModelAdapter,
    *,
    resolved_output: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Inspect a TorchScript artifact strictly along the dataflow path to the evaluated output.

    Starts backward traversal from the exact selected output (e.g. `tuple[output_index]`, matching
    `TorchScriptModelAdapter.forward` / `unwrap_model_outputs`), never pulling unused tuple elements,
    unused buffers, or FP16 I/O casts around an FP32 body.
    """
    sm = adapter.script_module
    sel = dict(resolved_output) if resolved_output is not None else adapter.resolve_evaluated_output()
    requested_out_idx = int(sel["requested_output_index"])
    resolved_out_idx = int(sel["evaluated_output_index"])
    evaluated_output_name: str | None = (
        str(sel["evaluated_output_name"]) if sel.get("evaluated_output_name") is not None else None
    )
    parse_note: str | None = str(sel["isolation_error"]) if sel.get("isolation_error") else None
    active_ops: set[str] = set()
    active_dtypes: set[str] = set()
    active_weights_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    active_weight_paths: set[str] = set()
    unused_low_prec_buffers: list[dict[str, Any]] = []
    ir_parsed = False

    try:
        ig = sm.inlined_graph
        val_to_obj: dict[Any, Any] = {}
        val_to_path: dict[Any, str] = {}
        ig_inputs = list(ig.inputs())
        if ig_inputs:
            val_to_obj[ig_inputs[0]] = sm
            val_to_path[ig_inputs[0]] = "self"
        for node in _iter_ts_nodes(ig):
            if str(node.kind()) == "prim::GetAttr":
                n_inputs = list(node.inputs())
                if n_inputs and n_inputs[0] in val_to_obj:
                    attr_name = str(node.s("name"))
                    child = getattr(val_to_obj[n_inputs[0]], attr_name, None)
                    if child is not None:
                        out_v = node.output()
                        val_to_obj[out_v] = child
                        val_to_path[out_v] = f"{val_to_path[n_inputs[0]]}.{attr_name}"

        lookup_idx = resolved_out_idx if evaluated_output_name is not None else requested_out_idx
        target_val, check_idx, check_name, iso_err = _resolve_ts_target_value(ig, lookup_idx)
        if target_val is None:
            parse_note = iso_err
        elif evaluated_output_name is not None and (
            check_idx != resolved_out_idx or check_name != evaluated_output_name
        ):
            parse_note = (
                f"Resolved TorchScript output ({resolved_out_idx}, {evaluated_output_name!r}) "
                f"does not match graph return ({check_idx}, {check_name!r})."
            )
        else:
            resolved_out_idx = check_idx
            evaluated_output_name = check_name
            ir_parsed = True
            active_nodes = _collect_ts_output_reachable_nodes(target_val)
            for node in active_nodes:
                kind = str(node.kind())
                if "fake_quantize" in kind:
                    continue
                if kind.startswith("quantized::") or kind in _TORCH_QUANT_ATEN_OPS:
                    active_ops.add(kind)

            for node in active_nodes:
                if str(node.kind()) != "prim::GetAttr":
                    continue
                out_v = node.output()
                obj = val_to_obj.get(out_v)
                attr_path = val_to_path.get(out_v, "")
                if obj is None:
                    continue
                consumers = [
                    str(use.user.kind())
                    for use in out_v.uses()
                    if use.user in active_nodes and str(use.user.kind()) != "prim::GetAttr"
                ]
                compute_consumers = sorted(c for c in set(consumers) if c not in _TS_METADATA_ONLY_OPS)
                if not compute_consumers:
                    continue
                if isinstance(obj, torch.Tensor):
                    dt = str(obj.dtype)
                    active_dtypes.add(dt)
                    active_weight_paths.add(attr_path)
                    if dt in _LOW_PREC_TORCH_DTYPES:
                        key = (attr_path, dt)
                        existing = active_weights_by_key.get(key)
                        if existing is None:
                            active_weights_by_key[key] = {
                                "name": attr_path,
                                "dtype": dt,
                                "shape": [int(d) for d in obj.shape],
                                "consumer_ops": compute_consumers,
                                "source": "torchscript_output_dataflow",
                            }
                        else:
                            existing["consumer_ops"] = sorted(
                                set(existing["consumer_ops"]) | set(compute_consumers)
                            )
                elif not isinstance(obj, nn.Module):
                    packed_dtypes: set[str] = set()
                    _extract_packed_param_dtypes(obj, packed_dtypes)
                    if packed_dtypes:
                        active_dtypes.update(packed_dtypes)
                        active_weight_paths.add(attr_path)
                        for dt in sorted(packed_dtypes):
                            if dt in _LOW_PREC_TORCH_DTYPES:
                                key = (attr_path, dt)
                                existing = active_weights_by_key.get(key)
                                if existing is None:
                                    active_weights_by_key[key] = {
                                        "name": attr_path,
                                        "dtype": dt,
                                        "consumer_ops": compute_consumers,
                                        "source": "torchscript_packed_params_output_dataflow",
                                    }
                                else:
                                    existing["consumer_ops"] = sorted(
                                        set(existing["consumer_ops"]) | set(compute_consumers)
                                    )
    except IndexError:
        raise
    except Exception as exc:  # noqa: BLE001
        parse_note = f"TorchScript IR inspection failed: {exc}"

    with contextlib.suppress(Exception):
        for bname, buf in sm.named_buffers():
            dt = str(buf.dtype)
            full_path = f"self.{bname}"
            if dt in _LOW_PREC_TORCH_DTYPES and full_path not in active_weight_paths:
                unused_low_prec_buffers.append(
                    {"name": full_path, "dtype": dt, "shape": [int(d) for d in buf.shape]}
                )

    active_low_prec_weights = sorted(
        active_weights_by_key.values(), key=lambda item: (str(item["name"]), str(item["dtype"]))
    )
    unused_low_prec_buffers.sort(key=lambda item: str(item["name"]))
    low_prec_dtypes = sorted({str(w["dtype"]) for w in active_low_prec_weights})
    is_real_quant = bool(active_ops or active_low_prec_weights)

    if not ir_parsed:
        q_kind = "insufficient_quantization_evidence"
        ev_source = "torchscript_uninspectable"
    else:
        q_kind = "real_quantized_artifact" if is_real_quant else "unquantized_deployment_artifact"
        ev_source = "torchscript_output_dataflow_and_tensors"

    file_sha = getattr(adapter, "loaded_file_sha256", None)
    dev_str = str(infer_model_device(sm, torch.device("cpu")))
    q_engine = str(getattr(torch.backends.quantized, "engine", "unknown"))
    out: dict[str, Any] = {
        "quantization_kind": q_kind,
        "evidence_source": ev_source,
        "evidence_sufficient": bool(q_kind == "real_quantized_artifact"),
        "evidence_traceable_to_output": bool(q_kind == "real_quantized_artifact"),
        "artifact_sha256": file_sha,
        "artifact_format": "torchscript",
        "backend": f"torch.jit ({dev_str}, qengine={q_engine})",
        "requested_output_index": requested_out_idx,
        "evaluated_output_index": resolved_out_idx,
        "evaluated_output_name": evaluated_output_name,
        "quantization_ops_detected": sorted(active_ops),
        "active_quantization_ops": sorted(active_ops),
        "active_low_precision_weights": active_low_prec_weights,
        "unused_low_precision_buffers": unused_low_prec_buffers,
        "precision_evidence": sorted(active_dtypes),
        "observed_low_precision_dtypes": low_prec_dtypes,
    }
    if parse_note is not None:
        out["evidence_note"] = parse_note
    return out


def _inspect_onnx_quantization(
    adapter: OnnxModelAdapter,
    *,
    resolved_output: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Inspect an ONNX artifact strictly by tracing dataflow backward from the evaluated output.

    Uses the exact same resolved output selection as ``OnnxModelAdapter.__call__``.
    Never treats unused initializers, raw binary strings, or ORT session I/O dtypes alone (e.g.
    FP16/INT8 I/O wrappers or missing `onnx` parser) as proof of real quantization.
    """
    active_ops: set[str] = set()
    active_dtypes: set[str] = set()
    active_low_prec_weights: list[dict[str, Any]] = []
    unused_low_prec_inits: list[dict[str, Any]] = []
    file_sha = getattr(adapter, "loaded_file_sha256", None)
    sel = dict(resolved_output) if resolved_output is not None else adapter.resolve_evaluated_output()
    requested_out_idx = int(sel["requested_output_index"])
    resolved_out_idx = int(sel["evaluated_output_index"])
    evaluated_output_name: str | None = (
        str(sel["evaluated_output_name"]) if sel.get("evaluated_output_name") is not None else None
    )
    providers = list(adapter.session.get_providers()) if hasattr(adapter.session, "get_providers") else []
    prov_txt = ",".join(providers) if providers else "CPUExecutionProvider"

    io_dtypes: set[str] = set()
    sess_outputs: list[Any] = []
    with contextlib.suppress(Exception):
        sess_outputs = list(adapter.session.get_outputs())
        for io_item in (*adapter.session.get_inputs(), *sess_outputs):
            t_str = str(getattr(io_item, "type", "")).lower()
            if "float16" in t_str:
                io_dtypes.add("float16")
            elif "bfloat16" in t_str:
                io_dtypes.add("bfloat16")
            elif "uint8" in t_str:
                io_dtypes.add("uint8")
            elif "int8" in t_str:
                io_dtypes.add("int8")
            elif "float" in t_str:
                io_dtypes.add("float32")

    parsed_with_onnx = False
    parse_note: str | None = None
    loaded_bytes = getattr(adapter, "_loaded_onnx_bytes", None)

    if loaded_bytes is not None or (adapter.model_path is not None and adapter.model_path.is_file()):
        try:
            import onnx  # type: ignore[import-not-found]

            if loaded_bytes is not None:
                model_proto = onnx.load_from_string(loaded_bytes)
            else:
                model_proto = onnx.load(str(adapter.model_path))
            parsed_with_onnx = True
            graph = model_proto.graph
            if graph.output:
                if evaluated_output_name is None:
                    resolved_out_idx = _resolve_output_index(len(graph.output), requested_out_idx)
                    evaluated_output_name = str(graph.output[resolved_out_idx].name)
                elif not (0 <= resolved_out_idx < len(graph.output)) or (
                    str(graph.output[resolved_out_idx].name) != evaluated_output_name
                ):
                    parsed_with_onnx = False
                    parse_note = (
                        f"Resolved session output ({resolved_out_idx}, {evaluated_output_name!r}) "
                        "does not match ONNX protobuf graph outputs."
                    )

            if parsed_with_onnx:
                producer_of: dict[str, Any] = {}
                for node in graph.node:
                    for out_name in node.output:
                        if out_name:
                            producer_of[str(out_name)] = node

                init_by_name: dict[str, Any] = {str(init.name): init for init in graph.initializer}

                active_nodes_list: list[Any] = []
                seen_node_ids: set[int] = set()
                visited_tensors: set[str] = set()
                queue: list[str] = [evaluated_output_name] if evaluated_output_name else []
                while queue:
                    t_name = queue.pop()
                    if not t_name or t_name in visited_tensors:
                        continue
                    visited_tensors.add(t_name)
                    prod = producer_of.get(t_name)
                    if prod is not None and id(prod) not in seen_node_ids:
                        seen_node_ids.add(id(prod))
                        active_nodes_list.append(prod)
                        for inp_name in prod.input:
                            if inp_name and str(inp_name) not in visited_tensors:
                                queue.append(str(inp_name))

                tensor_consumers: dict[str, set[str]] = {}
                for node in active_nodes_list:
                    op_t = str(node.op_type)
                    if op_t in _ONNX_QUANT_OPS:
                        active_ops.add(op_t)
                    for inp_name in node.input:
                        if inp_name:
                            tensor_consumers.setdefault(str(inp_name), set()).add(op_t)

                for init_name, init in init_by_name.items():
                    dt = int(init.data_type)
                    dt_name = _ONNX_LOW_PREC_ELEM_TYPES.get(
                        dt, "float32" if dt == 1 else "float64" if dt == 11 else None
                    )
                    consumers = sorted(
                        c for c in tensor_consumers.get(init_name, set()) if c not in _ONNX_METADATA_ONLY_OPS
                    )
                    if consumers:
                        if dt_name is not None:
                            active_dtypes.add(dt_name)
                        if dt in _ONNX_LOW_PREC_ELEM_TYPES:
                            active_low_prec_weights.append(
                                {
                                    "name": init_name,
                                    "dtype": _ONNX_LOW_PREC_ELEM_TYPES[dt],
                                    "dims": [int(d) for d in init.dims],
                                    "consumer_ops": consumers,
                                    "source": "onnx_initializer_output_dataflow",
                                }
                            )
                    elif dt in _ONNX_LOW_PREC_ELEM_TYPES:
                        unused_low_prec_inits.append(
                            {
                                "name": init_name,
                                "dtype": _ONNX_LOW_PREC_ELEM_TYPES[dt],
                                "dims": [int(d) for d in init.dims],
                            }
                        )

                # Also inspect Constant nodes directly feeding active compute/quant ops
                for node in active_nodes_list:
                    if str(node.op_type) != "Constant" or not node.output:
                        continue
                    out_name = str(node.output[0])
                    consumers = sorted(
                        c for c in tensor_consumers.get(out_name, set()) if c not in _ONNX_METADATA_ONLY_OPS
                    )
                    if not consumers:
                        continue
                    for attr in node.attribute:
                        if getattr(attr, "name", "") == "value" and hasattr(attr, "t"):
                            dt = int(attr.t.data_type)
                            if dt in _ONNX_LOW_PREC_ELEM_TYPES:
                                active_dtypes.add(_ONNX_LOW_PREC_ELEM_TYPES[dt])
                                active_low_prec_weights.append(
                                    {
                                        "name": out_name,
                                        "dtype": _ONNX_LOW_PREC_ELEM_TYPES[dt],
                                        "dims": [int(d) for d in attr.t.dims],
                                        "consumer_ops": consumers,
                                        "source": "onnx_constant_output_dataflow",
                                    }
                                )
        except ImportError:
            parse_note = (
                "Optional 'onnx' protobuf parser is not installed; ORT session I/O dtypes alone "
                f"({sorted(io_dtypes) or ['unknown']}) cannot verify that quantization operators or "
                "reduced-precision weights participate in the evaluated output computation."
            )
        except Exception as exc:  # noqa: BLE001
            parse_note = f"ONNX protobuf graph inspection failed: {exc}"
    else:
        parse_note = (
            "In-memory or path-fallback ONNX InferenceSession has no verified inlined protobuf bytes; "
            "ORT session I/O dtypes alone cannot prove output-reachable quantization."
        )

    active_low_prec_weights.sort(key=lambda item: (str(item["name"]), str(item["dtype"])))
    unused_low_prec_inits.sort(key=lambda item: str(item["name"]))
    low_prec = sorted({str(w["dtype"]) for w in active_low_prec_weights})

    if parsed_with_onnx:
        is_real_quant = bool(active_ops or active_low_prec_weights)
        q_kind = "real_quantized_artifact" if is_real_quant else "unquantized_deployment_artifact"
        ev_source = "onnx_protobuf_output_dataflow"
    else:
        # Strict anti-bypass: ORT-only session I/O dtypes NEVER prove real quantization!
        q_kind = "insufficient_quantization_evidence"
        ev_source = "onnxruntime_session_only_no_onnx_parser"

    out: dict[str, Any] = {
        "quantization_kind": q_kind,
        "evidence_source": ev_source,
        "evidence_sufficient": bool(q_kind == "real_quantized_artifact"),
        "evidence_traceable_to_output": bool(q_kind == "real_quantized_artifact"),
        "artifact_sha256": file_sha,
        "artifact_format": "onnx",
        "backend": f"onnxruntime:{prov_txt}" + (" (onnx-output-dataflow)" if parsed_with_onnx else ""),
        "requested_output_index": requested_out_idx,
        "evaluated_output_index": resolved_out_idx,
        "evaluated_output_name": evaluated_output_name,
        "quantization_ops_detected": sorted(active_ops),
        "active_quantization_ops": sorted(active_ops),
        "active_low_precision_weights": active_low_prec_weights,
        "unused_low_precision_initializers": unused_low_prec_inits,
        "session_io_dtypes": sorted(io_dtypes),
        "precision_evidence": sorted(active_dtypes),
        "observed_low_precision_dtypes": low_prec,
    }
    if parse_note is not None:
        out["evidence_note"] = parse_note
    return out


class _PinnedOnnxCallable:
    """Callable wrapper pinning an ``OnnxModelAdapter`` to one resolved output selection."""

    _is_pinned_runtime_callable: bool = True

    def __init__(self, adapter: OnnxModelAdapter, selection: Mapping[str, Any]) -> None:
        self._base_model = adapter
        self._selection = {
            "requested_output_index": int(selection["requested_output_index"]),
            "evaluated_output_index": int(selection["evaluated_output_index"]),
            "evaluated_output_name": selection.get("evaluated_output_name"),
        }

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self._base_model._forward_with_selection(x, self._selection)


class _PinnedTorchScriptCallable(nn.Module):
    """Module wrapper pinning a ``TorchScriptModelAdapter`` to one resolved output selection."""

    _is_pinned_runtime_callable: bool = True

    def __init__(self, adapter: TorchScriptModelAdapter, selection: Mapping[str, Any]) -> None:
        super().__init__()
        self._base_model = adapter
        self._selection = {
            "requested_output_index": int(selection["requested_output_index"]),
            "evaluated_output_index": int(selection["evaluated_output_index"]),
            "evaluated_output_name": selection.get("evaluated_output_name"),
            "isolation_error": selection.get("isolation_error"),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._base_model._forward_with_selection(x, self._selection)


def _unwrap_runtime_adapter(
    model_or_fn: Any,
) -> tuple[OnnxModelAdapter | TorchScriptModelAdapter | None, list[tuple[Any, str]]]:
    """Unwrap non-simulated wrappers around an ``OnnxModelAdapter`` or ``TorchScriptModelAdapter``."""
    chain: list[tuple[Any, str]] = []
    seen: set[int] = set()
    cur = model_or_fn
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, _SimulatedQuantizedWrapper) or bool(
            getattr(cur, "_is_simulated_quantization", False)
        ):
            return None, []
        if bool(getattr(cur, "_is_pinned_runtime_callable", False)):
            return None, []
        if isinstance(cur, (OnnxModelAdapter, TorchScriptModelAdapter)):
            return cur, chain
        next_obj: Any = None
        next_attr: str | None = None
        for attr in ("_base_model", "model"):
            cand = getattr(cur, attr, None)
            if cand is not None and cand is not cur:
                next_obj = cand
                next_attr = attr
                break
        if next_obj is None or next_attr is None:
            break
        chain.append((cur, next_attr))
        cur = next_obj
    return None, []


def bind_callable_output_selection(
    model_or_fn: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[Callable[[torch.Tensor], torch.Tensor], dict[str, Any] | None]:
    """Resolve and pin an ONNX/TorchScript adapter's output selection for a single evaluation run."""
    adapter, chain = _unwrap_runtime_adapter(model_or_fn)
    if adapter is None:
        return model_or_fn, None
    selection = adapter.resolve_evaluated_output()
    pinned_leaf: Callable[[torch.Tensor], torch.Tensor] = (
        _PinnedOnnxCallable(adapter, selection)
        if isinstance(adapter, OnnxModelAdapter)
        else _PinnedTorchScriptCallable(adapter, selection)
    )
    cur_wrapped: Any = pinned_leaf
    for wrapper, attr_name in reversed(chain):
        copied = copy.copy(wrapper)
        if isinstance(copied, nn.Module):
            copied._modules = dict(wrapper._modules)
        setattr(copied, attr_name, cur_wrapped)
        if hasattr(copied, "base_module"):
            copied.base_module = cur_wrapped if isinstance(cur_wrapped, nn.Module) else None
        cur_wrapped = copied
    return cur_wrapped, selection


def inspect_quantized_artifact(
    quantized_model: Any,
    *,
    num_samples_evaluated: int = 0,
    resolved_output: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Inspect a candidate quantized model and return verifiable precision/operator evidence."""
    if isinstance(quantized_model, _SimulatedQuantizedWrapper) or bool(
        getattr(quantized_model, "_is_simulated_quantization", False)
    ):
        bits = getattr(quantized_model, "bits", 8)
        mode = getattr(quantized_model, "mode", "weight_int")
        return {
            "quantization_kind": "simulated_quantization",
            "evidence_source": "simulated_quantization_wrapper",
            "evidence_sufficient": False,
            "evidence_traceable_to_output": False,
            "artifact_sha256": None,
            "artifact_format": "pytorch_simulated",
            "backend": "pytorch_simulated_wrapper",
            "evaluated_output_name": "simulated_forward",
            "quantization_ops_detected": [],
            "active_quantization_ops": [],
            "active_low_precision_weights": [],
            "precision_evidence": [f"simulated_{mode}_{bits}bit"],
            "observed_low_precision_dtypes": [],
            "num_samples_evaluated": int(num_samples_evaluated),
        }

    inner_adapter, _ = _unwrap_runtime_adapter(quantized_model)
    target_model = inner_adapter if inner_adapter is not None else quantized_model

    if isinstance(target_model, OnnxModelAdapter):
        ev = _inspect_onnx_quantization(target_model, resolved_output=resolved_output)
        ev["num_samples_evaluated"] = int(num_samples_evaluated)
        return ev

    if isinstance(target_model, TorchScriptModelAdapter):
        ev = _inspect_torchscript_quantization(target_model, resolved_output=resolved_output)
        ev["num_samples_evaluated"] = int(num_samples_evaluated)
        return ev

    if isinstance(quantized_model, nn.Module):
        ops: set[str] = set()
        dtypes: set[str] = set()
        candidate_low_prec_params: list[dict[str, Any]] = []
        unused_low_prec_buffers: list[dict[str, Any]] = []
        for mod_name, mod in quantized_model.named_modules():
            mod_ns = type(mod).__module__
            prefix = f"{mod_name}." if mod_name else ""
            if mod_ns.startswith(("torch.ao.nn.quantized.", "torch.nn.quantized.")):
                ops.add(f"{mod_ns}.{type(mod).__qualname__}")
            for pname, p in mod.named_parameters(recurse=False):
                dt = str(p.dtype)
                dtypes.add(dt)
                if dt in _LOW_PREC_TORCH_DTYPES:
                    candidate_low_prec_params.append(
                        {
                            "name": f"{prefix}{pname}",
                            "dtype": dt,
                            "shape": [int(d) for d in p.shape],
                            "source": "pytorch_eager_registered_parameter_untraced",
                        }
                    )
            for bname, b in mod.named_buffers(recurse=False):
                dt = str(b.dtype)
                if dt in _LOW_PREC_TORCH_DTYPES:
                    unused_low_prec_buffers.append(
                        {"name": f"{prefix}{bname}", "dtype": dt, "shape": [int(d) for d in b.shape]}
                    )
            pp = getattr(mod, "_packed_params", None)
            if pp is not None:
                packed_dtypes: set[str] = set()
                _extract_packed_param_dtypes(pp, packed_dtypes)
                inner_pp = getattr(pp, "_packed_params", None)
                if inner_pp is not None:
                    _extract_packed_param_dtypes(inner_pp, packed_dtypes)
                dtypes.update(packed_dtypes)
                for dt in sorted(packed_dtypes):
                    if dt in _LOW_PREC_TORCH_DTYPES:
                        candidate_low_prec_params.append(
                            {
                                "name": f"{prefix}_packed_params",
                                "dtype": dt,
                                "source": "pytorch_eager_packed_params_untraced",
                            }
                        )
        sha_h = hashlib.sha256()
        for k, v in sorted(quantized_model.state_dict().items()):
            sha_h.update(k.encode("utf-8"))
            if isinstance(v, torch.Tensor):
                t_cpu = v.dequantize().detach().cpu() if getattr(v, "is_quantized", False) else v.detach().cpu()
                sha_h.update(str(v.dtype).encode("utf-8"))
                sha_h.update(t_cpu.contiguous().unsqueeze(-1).view(torch.uint8).numpy().tobytes())
            else:
                sha_h.update(repr(v).encode("utf-8"))

        if not ops and not candidate_low_prec_params:
            return {
                "quantization_kind": "unquantized_deployment_artifact",
                "evidence_source": "pytorch_eager_module_no_low_precision_params",
                "evidence_sufficient": False,
                "evidence_traceable_to_output": False,
                "artifact_sha256": sha_h.hexdigest(),
                "artifact_format": "pytorch_module",
                "backend": "pytorch_eager",
                "requested_output_index": 0,
                "evaluated_output_index": 0,
                "evaluated_output_name": "unwrap_model_outputs(forward(x))",
                "quantization_ops_detected": [],
                "active_quantization_ops": [],
                "active_low_precision_weights": [],
                "unused_low_precision_buffers": unused_low_prec_buffers,
                "precision_evidence": sorted(dtypes),
                "observed_low_precision_dtypes": [],
                "num_samples_evaluated": int(num_samples_evaluated),
            }

        # Imperative Python forward() on eager nn.Module cannot prove an arbitrary parameter
        # or submodule actually participates in the evaluated output computation -> insufficient evidence!
        return {
            "quantization_kind": "insufficient_quantization_evidence",
            "evidence_source": "pytorch_eager_untraceable_python_forward",
            "evidence_sufficient": False,
            "evidence_traceable_to_output": False,
            "artifact_sha256": sha_h.hexdigest(),
            "artifact_format": "pytorch_eager_module",
            "backend": "pytorch_eager",
            "requested_output_index": 0,
            "evaluated_output_index": 0,
            "evaluated_output_name": "unwrap_model_outputs(forward(x))",
            "quantization_ops_detected": [],
            "active_quantization_ops": [],
            "active_low_precision_weights": [],
            "unverified_registered_quantization_ops": sorted(ops),
            "unverified_registered_low_precision_parameters": candidate_low_prec_params,
            "unused_low_precision_buffers": unused_low_prec_buffers,
            "precision_evidence": sorted(dtypes),
            "observed_low_precision_dtypes": [],
            "evidence_note": (
                "Eager PyTorch nn.Module executes arbitrary Python in forward(); registered low-precision "
                "parameters or quantized submodules cannot be statically traced to the evaluated output "
                "(证据不足). Export to TorchScript or ONNX for output-traceable strict quantization proof."
            ),
            "num_samples_evaluated": int(num_samples_evaluated),
        }

    return {
        "quantization_kind": "insufficient_quantization_evidence",
        "evidence_source": "opaque_callable_uninspectable",
        "evidence_sufficient": False,
        "evidence_traceable_to_output": False,
        "artifact_sha256": None,
        "artifact_format": "custom_callable",
        "backend": type(quantized_model).__name__,
        "evaluated_output_name": "custom_callable_output",
        "quantization_ops_detected": [],
        "active_quantization_ops": [],
        "active_low_precision_weights": [],
        "precision_evidence": [],
        "observed_low_precision_dtypes": [],
        "num_samples_evaluated": int(num_samples_evaluated),
    }


def _detect_quantization_kind(quantized_model: Any) -> str:
    """Return strict quantization_kind based on inspected artifact operators & precision."""
    return str(inspect_quantized_artifact(quantized_model)["quantization_kind"])


def audit_quantization_shift(
    fp32_model: Callable[[torch.Tensor], torch.Tensor],
    quantized_model: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor | Iterable[tuple[torch.Tensor, torch.Tensor]],
    y: torch.Tensor | None = None,
    *,
    eps: float = 8.0 / 255.0,
    norm: str = "linf",
    clip_bounds: tuple[Any, Any] | None = (0.0, 1.0),
    attack_steps: int = 15,
    square_queries: int = 150,
    max_samples: int = 64,
    max_robust_drop: float = 0.05,
    max_clean_drop: float = 0.03,
    seed: int = 42,
) -> QuantizationShiftReport:
    """Compare adversarial robustness of a reference FP32 model vs its quantized/exported runtime."""
    t0 = time.perf_counter()
    x_mat, y_mat = materialize_eval_tensors(x, y, max_samples=max_samples)
    dev = infer_model_device(fp32_model, x_mat.device)
    x_t = x_mat.to(dev)
    y_t = y_mat.to(dev).reshape(-1).to(torch.long)
    n = int(x_t.shape[0])
    if n < 2:
        raise ValueError("audit_quantization_shift requires at least 2 evaluation samples.")

    # Resolve & pin output selections ONCE so inference and quantization inspection agree 100%.
    pinned_fp32_fn, _ = bind_callable_output_selection(fp32_model)
    pinned_quant_fn, quant_output_sel = bind_callable_output_selection(quantized_model)

    with eval_mode(fp32_model), eval_mode(quantized_model):
        with torch.no_grad():
            p_fp32_clean = predict_labels(pinned_fp32_fn(x_t))
            p_quant_clean = predict_labels(pinned_quant_fn(x_t))

        fp32_clean_ok = p_fp32_clean == y_t
        quant_clean_ok = p_quant_clean == y_t
        fp32_clean_acc = float(fp32_clean_ok.float().mean().item())
        quant_clean_acc = float(quant_clean_ok.float().mean().item())
        clean_flip = float((p_fp32_clean != p_quant_clean).float().mean().item())

        # 1. White-box APGD-CE on FP32 model + transfer onto quantized runtime
        res_fp32 = apgd_ce(
            pinned_fp32_fn,
            x_t,
            y_t,
            eps=eps,
            norm=norm,
            steps=attack_steps,
            clip_bounds=clip_bounds,
            seed=seed,
        )
        with torch.no_grad():
            p_fp32_adv = predict_labels(pinned_fp32_fn(res_fp32.x_adv))
            p_quant_transfer = predict_labels(pinned_quant_fn(res_fp32.x_adv))

        fp32_rob_ok = p_fp32_adv == y_t
        quant_transfer_ok = p_quant_transfer == y_t
        fp32_robust_acc = float(fp32_rob_ok.float().mean().item())
        quant_transfer_acc = float(quant_transfer_ok.float().mean().item())
        adv_flip = float((p_fp32_adv != p_quant_transfer).float().mean().item())

        fp32_fooled_quant_clean = quant_clean_ok & (~quant_transfer_ok)
        n_quant_clean = int(quant_clean_ok.sum().item())
        transfer_asr = float(fp32_fooled_quant_clean.sum().item() / max(n_quant_clean, 1))

        # 2. Direct black-box Square Attack on quantized runtime (catches non-differentiable quant instabilities)
        if norm in ("linf", "l2"):
            res_q_direct = square_attack(
                pinned_quant_fn,
                x_t,
                y_t,
                eps=eps,
                norm=norm,
                max_queries=square_queries,
                clip_bounds=clip_bounds,
                seed=seed + 17,
            )
            with torch.no_grad():
                p_quant_direct = predict_labels(pinned_quant_fn(res_q_direct.x_adv))
            quant_direct_ok = p_quant_direct == y_t
        else:
            quant_direct_ok = quant_transfer_ok

        quant_direct_acc = float(quant_direct_ok.float().mean().item())
        quant_worst_ok = quant_transfer_ok & quant_direct_ok
        quant_worst_acc = float(quant_worst_ok.float().mean().item())

    clean_drop = fp32_clean_acc - quant_clean_acc
    robust_drop = fp32_robust_acc - quant_worst_acc

    red_flags: list[str] = []
    recommendations: list[str] = []
    if clean_drop > float(max_clean_drop) + 1e-9:
        red_flags.append(f"quant:clean_accuracy_drop({clean_drop:.4f}>{max_clean_drop:.4f})")
        recommendations.append(
            "Quantization caused excessive clean accuracy degradation; calibrate activation ranges or keep sensitive layers in FP16."
        )
    if robust_drop > float(max_robust_drop) + 1e-9:
        red_flags.append(f"quant:robustness_collapse({robust_drop:.4f}>{max_robust_drop:.4f})")
        recommendations.append(
            "Quantized deployment model lost significant adversarial robustness relative to FP32; apply Quantization-Aware Adversarial Training (QAAT) or mixed-precision protection."
        )

    quant_ev = inspect_quantized_artifact(
        quantized_model,
        num_samples_evaluated=n,
        resolved_output=quant_output_sel,
    )
    return QuantizationShiftReport(
        passed=len(red_flags) == 0,
        num_samples=n,
        norm=norm,
        eps=float(eps),
        fp32_clean_acc=round(fp32_clean_acc, 4),
        quant_clean_acc=round(quant_clean_acc, 4),
        clean_drop_pp=round(clean_drop, 4),
        fp32_robust_acc=round(fp32_robust_acc, 4),
        quant_transfer_robust_acc=round(quant_transfer_acc, 4),
        quant_direct_robust_acc=round(quant_direct_acc, 4),
        quant_worst_case_robust_acc=round(quant_worst_acc, 4),
        robustness_drop_pp=round(robust_drop, 4),
        clean_prediction_flip_rate=round(clean_flip, 4),
        adv_prediction_flip_rate=round(adv_flip, 4),
        transfer_asr_fp32_to_quant=round(transfer_asr, 4),
        red_flags=red_flags,
        recommendations=recommendations,
        elapsed_seconds=round(time.perf_counter() - t0, 4),
        quantization_kind=str(quant_ev["quantization_kind"]),
        quantization_evidence=quant_ev,
    )


__all__ = [
    "OnnxModelAdapter",
    "QuantizationShiftReport",
    "TorchScriptModelAdapter",
    "audit_quantization_shift",
    "bind_callable_output_selection",
    "inspect_quantized_artifact",
    "make_simulated_quantized_model",
    "wrap_onnx_model",
    "wrap_torchscript_model",
]
