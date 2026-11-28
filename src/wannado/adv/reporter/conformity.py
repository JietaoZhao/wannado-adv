"""Enterprise Conformity Dossier, Regulatory Mapping, Cryptographic Integrity & SARIF 2.1.0 Export.

Bridges adversarial robustness results (Evasion + Carlini 2.0, Backdoor/Poisoning, Privacy/MIA,
and Quantization-Shift Differential Audits) to verifiable compliance and CI/CD artifacts:
  - NIST AI 100-2 (E2025) Adversarial ML Taxonomy
  - MITRE ATLAS Technique IDs
  - EU AI Act Article 15 (Accuracy, Robustness & Cybersecurity) Clauses
  - Tamper-evident SHA-256 / HMAC-SHA256 model, dataset, and verdict fingerprints
  - Stateful baseline PR regression gating (`compare_verdicts`)
  - Native SARIF 2.1.0 output for GitHub Code Scanning / GitLab Security tabs
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import subprocess
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from wannado.adv.core.utils import iter_eval_batches

if TYPE_CHECKING:
    from wannado.adv.audit.verify_gate import AdvVerifyReport

# Grounded mappings aligned with NIST AI 100-2 (E2025), MITRE ATLAS, and EU AI Act Article 15.
STANDARDS_MAPPING: dict[str, dict[str, Any]] = {
    "evasion_whitebox": {
        "nist_ai_100_2": "AML.Evasion.WhiteBox",
        "mitre_atlas": ["AML.T0043", "AML.T0015"],
        "eu_ai_act": ["Article 15(1)", "Article 15(5)"],
        "pillar": "evasion",
    },
    "evasion_blackbox": {
        "nist_ai_100_2": "AML.Evasion.BlackBox",
        "mitre_atlas": ["AML.T0043.002", "AML.T0015"],
        "eu_ai_act": ["Article 15(1)", "Article 15(5)"],
        "pillar": "evasion",
    },
    "evasion_adaptive_anti_masking": {
        "nist_ai_100_2": "AML.Evasion.AdaptiveEvaluation",
        "mitre_atlas": ["AML.T0043", "AML.T0015"],
        "eu_ai_act": ["Article 15(4)", "Article 15(5)"],
        "pillar": "evasion",
    },
    "quantization_shift": {
        "nist_ai_100_2": "AML.Evasion.DeploymentShift",
        "mitre_atlas": ["AML.T0015"],
        "eu_ai_act": ["Article 15(1)", "Article 15(4)"],
        "pillar": "evasion",
    },
    "backdoor_poisoning": {
        "nist_ai_100_2": "AML.Poisoning.Backdoor",
        "mitre_atlas": ["AML.T0020", "AML.T0018"],
        "eu_ai_act": ["Article 15(5)"],
        "pillar": "poisoning_backdoor",
    },
    "privacy_mia": {
        "nist_ai_100_2": "AML.Privacy.MembershipInference",
        "mitre_atlas": ["AML.T0024.000"],
        "eu_ai_act": ["Article 15(5)"],
        "pillar": "privacy_confidentiality",
    },
    "privacy_extraction": {
        "nist_ai_100_2": "AML.Privacy.ModelExtraction",
        "mitre_atlas": ["AML.T0024.002"],
        "eu_ai_act": ["Article 15(5)"],
        "pillar": "privacy_confidentiality",
    },
    "regression_gate": {
        "nist_ai_100_2": "AML.Lifecycle.ContinuousVerification",
        "mitre_atlas": ["AML.T0015"],
        "eu_ai_act": ["Article 15(1)", "Article 15(4)"],
        "pillar": "lifecycle_governance",
    },
}


def map_flag_to_standards(flag: str) -> dict[str, Any]:
    """Map any wannado-adv gate red flag to NIST AI 100-2, MITRE ATLAS, and EU AI Act Art. 15."""
    lower = flag.lower()
    if lower.startswith("privacy:"):
        # Classify the rule name; its diagnostic text can mention unrelated checks.
        rule = lower.partition(":")[2].split("(", 1)[0]
        if rule.startswith("extraction"):
            return dict(STANDARDS_MAPPING["privacy_extraction"])
        if rule.startswith(("mia_", "membership")) or rule == "mia":
            return dict(STANDARDS_MAPPING["privacy_mia"])
        return {**STANDARDS_MAPPING["privacy_mia"], "nist_ai_100_2": "Unspecified", "mitre_atlas": []}
    if lower.startswith("backdoor:") or "trojan" in lower or "strip" in lower:
        return dict(STANDARDS_MAPPING["backdoor_poisoning"])
    if "extraction" in lower:
        return dict(STANDARDS_MAPPING["privacy_extraction"])
    if "mia" in lower:
        return dict(STANDARDS_MAPPING["privacy_mia"])
    if lower.startswith("quant:") or "quantization" in lower:
        return dict(STANDARDS_MAPPING["quantization_shift"])
    if lower.startswith("regression:"):
        return dict(STANDARDS_MAPPING["regression_gate"])
    if lower.startswith("carlini:") or "masking" in lower or "obfuscat" in lower:
        return dict(STANDARDS_MAPPING["evasion_adaptive_anti_masking"])
    if "blackbox" in lower or "hard_label" in lower:
        return dict(STANDARDS_MAPPING["evasion_blackbox"])
    return dict(STANDARDS_MAPPING["evasion_whitebox"])


def _dense_tensor_bytes(tensor: torch.Tensor) -> bytes:
    """Read logical values in C order without converting the source dtype."""
    if tensor.layout != torch.strided or tensor.is_quantized or tensor.is_meta:
        raise ValueError("Fingerprinting requires a dense, materialized, non-quantized tensor.")
    dense = tensor.detach().cpu().resolve_conj().resolve_neg().contiguous()
    # The new trailing axis has unit stride even for scalars and singleton slices.
    return dense.unsqueeze(-1).view(torch.uint8).numpy().tobytes()


def _resolve_loaded_file_identity(model_or_fn: Any) -> dict[str, Any] | None:
    """Resolve load-time-bound file bytes identity without re-opening mutable disk paths."""
    seen: set[int] = set()
    cur: Any = model_or_fn
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        raw_sha = getattr(cur, "loaded_file_sha256", None)
        if isinstance(raw_sha, str) and len(raw_sha) == 64:
            file_name = getattr(cur, "loaded_file_name", None)
            if file_name is None:
                raw_path = getattr(cur, "model_path", None)
                file_name = Path(str(raw_path)).name if raw_path is not None else None
            ext_files = getattr(cur, "external_data_files", None)
            return {
                "file_sha256": raw_sha,
                "primary_file_sha256": getattr(cur, "primary_file_sha256", None) or raw_sha,
                "external_data_files": list(ext_files) if ext_files else [],
                "file_name": str(file_name) if file_name is not None else None,
                "file_size_bytes": getattr(cur, "loaded_file_size", None),
                "identity_source": str(getattr(cur, "identity_source", "loaded_file_bytes")),
                "identity_bound_at": str(getattr(cur, "identity_bound_at", "model_load")),
            }
        next_obj = None
        for attr in ("_base_model", "model", "module"):
            cand = getattr(cur, attr, None)
            if cand is not None and cand is not cur:
                next_obj = cand
                break
        cur = next_obj
    return None


def _resolve_degraded_file_identity(model_or_fn: Any) -> dict[str, Any] | None:
    """Detect adapters that loaded via disk path fallback without complete file-byte binding."""
    seen: set[int] = set()
    cur: Any = model_or_fn
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        bound_at = getattr(cur, "identity_bound_at", None)
        if isinstance(bound_at, str) and bound_at.startswith("degraded_"):
            file_name = getattr(cur, "loaded_file_name", None)
            if file_name is None:
                raw_path = getattr(cur, "model_path", None)
                file_name = Path(str(raw_path)).name if raw_path is not None else None
            return {
                "identity_bound_at": bound_at,
                "identity_source": str(getattr(cur, "identity_source", "degraded_path_fallback")),
                "primary_file_sha256": getattr(cur, "primary_file_sha256", None),
                "file_name": str(file_name) if file_name is not None else None,
            }
        next_obj = None
        for attr in ("_base_model", "model", "module"):
            cand = getattr(cur, attr, None)
            if cand is not None and cand is not cur:
                next_obj = cand
                break
        cur = next_obj
    return None


def _hash_torch_module_state(model: nn.Module) -> tuple[str, int, int]:
    hasher = hashlib.sha256()
    state = model.state_dict()
    param_count = 0
    for key in sorted(state.keys()):
        tensor = state[key]
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Cannot fingerprint non-tensor model state entry {key!r}.")
        hasher.update(key.encode("utf-8"))
        hasher.update(str(tuple(tensor.shape)).encode("utf-8"))
        hasher.update(str(tensor.dtype).encode("utf-8"))
        hasher.update(_dense_tensor_bytes(tensor))
        param_count += int(tensor.numel())
    return hasher.hexdigest(), len(state), param_count


def compute_model_fingerprint(model_or_fn: Any) -> dict[str, Any]:
    """Compute a deterministic SHA-256 fingerprint using load-bound file bytes or in-memory state."""
    loaded_info = _resolve_loaded_file_identity(model_or_fn)
    if loaded_info is not None:
        file_sha = str(loaded_info["file_sha256"])
        state_sha: str | None = None
        num_tensors: int | None = None
        num_elements: int | None = None
        if isinstance(model_or_fn, nn.Module):
            try:
                state_sha, num_tensors, num_elements = _hash_torch_module_state(model_or_fn)
            except (TypeError, ValueError):
                state_sha = None
        fp: dict[str, Any] = {
            "kind": "file_artifact",
            "identity_basis": "loaded_file_and_state" if state_sha is not None else "loaded_file_only",
            "identity_bound_at": loaded_info["identity_bound_at"],
            "identity_source": loaded_info["identity_source"],
            "class_name": type(model_or_fn).__name__,
            "file_name": loaded_info["file_name"],
            "file_size_bytes": loaded_info["file_size_bytes"],
            "file_sha256": file_sha,
            "loaded_file_sha256": file_sha,
            "primary_file_sha256": loaded_info["primary_file_sha256"],
            "state_sha256": state_sha,
            "sha256": file_sha,
        }
        if loaded_info.get("external_data_files"):
            fp["external_data_files"] = loaded_info["external_data_files"]
        if num_tensors is not None:
            fp["num_tensors"] = num_tensors
            fp["num_elements"] = num_elements
        return fp

    degraded_info = _resolve_degraded_file_identity(model_or_fn)
    if degraded_info is not None:
        desc = (
            f"degraded:{degraded_info['identity_source']}:{degraded_info['file_name']}:"
            f"{degraded_info['primary_file_sha256']}"
        )
        return {
            "kind": "degraded_file_artifact",
            "identity_basis": "degraded_unverified_external_data",
            "identity_bound_at": degraded_info["identity_bound_at"],
            "identity_source": degraded_info["identity_source"],
            "class_name": type(model_or_fn).__name__,
            "file_name": degraded_info["file_name"],
            "primary_file_sha256": degraded_info["primary_file_sha256"],
            "file_sha256": None,
            "loaded_file_sha256": None,
            "state_sha256": None,
            "sha256": hashlib.sha256(desc.encode("utf-8")).hexdigest(),
        }

    if isinstance(model_or_fn, nn.Module):
        state_sha, num_tensors, param_count = _hash_torch_module_state(model_or_fn)
        return {
            "kind": "torch_module",
            "identity_basis": "state_dict_only",
            "identity_bound_at": "fingerprint_time_in_memory",
            "identity_source": "in_memory_state_dict",
            "class_name": type(model_or_fn).__name__,
            "num_tensors": num_tensors,
            "num_elements": param_count,
            "file_sha256": None,
            "loaded_file_sha256": None,
            "state_sha256": state_sha,
            "sha256": state_sha,
        }

    # Deterministic fallback for sklearn / custom callable wrappers
    hasher = hashlib.sha256()
    descriptor = f"{type(model_or_fn).__module__}.{type(model_or_fn).__qualname__}"
    est = getattr(model_or_fn, "estimator", None)
    if est is not None and hasattr(est, "get_params"):
        try:
            descriptor += ":" + json.dumps(est.get_params(deep=False), sort_keys=True, default=str)
        except Exception:  # noqa: BLE001
            descriptor += ":" + repr(est)
    hasher.update(descriptor.encode("utf-8"))
    return {
        "kind": "callable_adapter",
        "identity_basis": "descriptor_only",
        "identity_bound_at": "fingerprint_time_descriptor",
        "identity_source": "callable_descriptor_only",
        "scope": "descriptor_only",
        "class_name": type(model_or_fn).__name__,
        "file_sha256": None,
        "loaded_file_sha256": None,
        "state_sha256": None,
        "sha256": hasher.hexdigest(),
    }


_DATASET_FINGERPRINT_LIMIT = 256


def compute_dataset_fingerprint(
    x_or_loader: torch.Tensor | Iterable[tuple[torch.Tensor, torch.Tensor]],
    y: torch.Tensor | None = None,
    *,
    max_samples: int | None = _DATASET_FINGERPRINT_LIMIT,
    scheme: str = "wannado-eval-slice-v2",
) -> dict[str, Any]:
    """Hash the ordered input/label pairs, independent of their loader batch boundaries.

    Version 2 hashes three streams: per-sample schema, input bytes, and label bytes.
    Its digest is comparable only with fingerprints bearing the same scheme.
    """
    schemas = hashlib.sha256()
    inputs = hashlib.sha256()
    labels = hashlib.sha256()
    n_total = 0
    x_shape: tuple[int, ...] = ()
    x_dtype = ""
    y_dtype = ""
    for xb, yb in iter_eval_batches(x_or_loader, y, batch_size=64, max_samples=max_samples):
        if xb.ndim == 0 or yb.ndim == 0 or xb.shape[0] != yb.shape[0]:
            raise ValueError("Input and label batches must contain the same number of samples.")
        count = int(xb.shape[0])
        if count == 0:
            continue
        if n_total == 0:
            x_shape = tuple(xb.shape[1:])
            x_dtype = str(xb.dtype)
            y_dtype = str(yb.dtype)
        schema = [str(xb.dtype), list(xb.shape[1:]), str(yb.dtype), list(yb.shape[1:])]
        record = json.dumps(schema, separators=(",", ":")).encode("ascii") + b"\n"
        schemas.update(record * count)
        inputs.update(_dense_tensor_bytes(xb))
        labels.update(_dense_tensor_bytes(yb))
        n_total += count
    hasher = hashlib.sha256(scheme.encode("ascii") + b"\0")
    for stream in (schemas, inputs, labels):
        hasher.update(stream.digest())
    return {
        "scheme": scheme,
        "num_samples_hashed": n_total,
        "sample_shape": list(x_shape),
        "x_dtype": x_dtype,
        "y_dtype": y_dtype,
        "sha256": hasher.hexdigest(),
    }


def get_git_provenance(repo_dir: str | Path | None = None) -> dict[str, Any]:
    """Collect best-effort non-blocking git commit / branch / dirty metadata."""
    cwd = str(Path(repo_dir).resolve()) if repo_dir is not None else None
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
            ).strip()
        )
        return {"commit_sha": sha, "branch": branch, "dirty": dirty}
    except Exception:  # noqa: BLE001
        return {"commit_sha": None, "branch": None, "dirty": None}


def _metric_value(name: str, raw: Any) -> float | None:
    """Read an optional JSON scalar, including numeric strings in legacy reports."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise TypeError(name)
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(name)
    if name in ("worst_case_robust_acc", "clean_acc") and not 0 <= value <= 1:
        raise ValueError(name)
    if name == "worst_case_output_l2_drift" and value < 0:
        raise ValueError(name)
    return value


def compare_verdicts(
    current: Mapping[str, Any],
    baseline: Mapping[str, Any],
    *,
    max_robust_regression: float = 0.02,
    max_clean_regression: float = 0.02,
    max_drift_increase: float = 0.10,
) -> dict[str, Any]:
    """Compare shared decision metrics and fail if evidence required by the baseline is lost.

    Flat legacy summaries are supported. AURC is descriptive and cannot decide a gate alone.
    """
    tolerances = {
        "max_robust_regression": float(max_robust_regression),
        "max_clean_regression": float(max_clean_regression),
        "max_drift_increase": float(max_drift_increase),
    }
    for name, tolerance in tolerances.items():
        if not math.isfinite(tolerance):
            raise ValueError(f"{name} must be finite.")

    regressions: list[str] = []
    deltas: dict[str, float] = {}
    cur_s = current.get("summary", current) if isinstance(current, Mapping) else None
    base_s = baseline.get("summary", baseline) if isinstance(baseline, Mapping) else None
    if not isinstance(cur_s, Mapping) or not isinstance(base_s, Mapping):
        regressions.append("regression:invalid_summary")
        return {"passed": False, "deltas": deltas, "regressions": regressions, "tolerances": tolerances}

    if cur_s.get("task_type") and base_s.get("task_type") and cur_s["task_type"] != base_s["task_type"]:
        regressions.append("regression:incompatible_task_type")

    # Only the first three metrics have a decision threshold. Legacy baselines may
    # contain just one of them. New measurements can be added to later summaries.
    metrics = (
        ("worst_case_robust_acc", "worst_case_robust_acc", tolerances["max_robust_regression"]),
        ("clean_acc", "clean_acc", tolerances["max_clean_regression"]),
        ("worst_case_output_l2_drift", "output_l2_drift", tolerances["max_drift_increase"]),
        ("aurc", "aurc", None),
    )
    compared_decision_metric = False
    for metric, delta_name, limit in metrics:
        try:
            previous = _metric_value(metric, base_s.get(metric))
            measured = _metric_value(metric, cur_s.get(metric))
        except (TypeError, ValueError, OverflowError):
            regressions.append(f"regression:invalid_metric:{metric}")
            continue
        if previous is None or measured is None:
            if previous is not None and limit is not None:
                regressions.append(f"regression:missing_current_metric:{metric}")
            continue
        delta = measured - previous
        if not math.isfinite(delta):
            regressions.append(f"regression:invalid_delta:{metric}")
            continue
        deltas[f"{delta_name}_delta"] = round(delta, 6)
        if limit is None:
            continue
        compared_decision_metric = True
        tolerance = abs(limit)
        if metric == "worst_case_output_l2_drift":
            if delta > tolerance + 1e-9:
                regressions.append(f"regression:{delta_name}_increased:{delta:+.4f}>+{tolerance:.4f}")
        elif delta < -tolerance - 1e-9:
            regressions.append(f"regression:{delta_name}_dropped:{delta:+.4f}<-{tolerance:.4f}")

    if not compared_decision_metric:
        regressions.append("regression:no_comparable_decision_metrics")
    return {"passed": not regressions, "deltas": deltas, "regressions": regressions, "tolerances": tolerances}


_IMPROVEMENT_METRIC_ALIASES: dict[str, str] = {
    "robust_acc": "worst_case_robust_acc",
    "worst_case_robust_acc": "worst_case_robust_acc",
    "clean_acc": "clean_acc",
    "output_drift": "worst_case_output_l2_drift",
    "output_l2_drift": "worst_case_output_l2_drift",
    "drift": "worst_case_output_l2_drift",
    "worst_case_output_l2_drift": "worst_case_output_l2_drift",
}


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def normalize_improvement_criteria(
    raw_criteria: Mapping[str, Any] | str | Path,
    *,
    default_metric: str = "worst_case_robust_acc",
) -> dict[str, Any]:
    """Normalize and validate an improvement criterion from a dict or JSON file."""
    raw: dict[str, Any]
    if isinstance(raw_criteria, (str, Path)):
        p = Path(raw_criteria).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Improvement criteria JSON file not found: {p}")
        loaded = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(loaded, Mapping):
            raise TypeError("Improvement criteria JSON must be an object.")
        inner = loaded.get("improvement_criteria")
        raw = dict(inner) if isinstance(inner, Mapping) else dict(loaded)
    elif isinstance(raw_criteria, Mapping):
        raw = dict(raw_criteria)
    else:
        raise TypeError("improvement_criteria must be a mapping or path to a JSON file.")

    raw_metric = str(raw.get("metric", default_metric)).strip()
    metric = _IMPROVEMENT_METRIC_ALIASES.get(raw_metric, raw_metric)
    if metric not in ("worst_case_robust_acc", "clean_acc", "worst_case_output_l2_drift"):
        raise ValueError(
            f"Unsupported improvement_criteria metric '{raw_metric}'. "
            "Allowed: worst_case_robust_acc (robust_acc), clean_acc, worst_case_output_l2_drift (output_drift)."
        )
    default_dir = "lower" if metric == "worst_case_output_l2_drift" else "higher"
    direction = str(raw.get("direction", default_dir)).lower()
    if direction not in ("higher", "lower"):
        raise ValueError(f"improvement_criteria direction must be 'higher' or 'lower', got {direction!r}.")
    raw_gain = raw.get("min_gain", 1e-6)
    if isinstance(raw_gain, bool):
        raise TypeError("improvement_criteria min_gain must be a finite number > 0, not bool.")
    min_gain = float(raw_gain)
    if not math.isfinite(min_gain) or min_gain <= 0.0:
        raise ValueError("improvement_criteria min_gain must be finite and strictly positive (> 0).")
    return {
        "metric": metric,
        "direction": direction,
        "min_gain": min_gain,
        "require_model_change": bool(raw.get("require_model_change", True)),
    }


def build_pre_measurement_criteria_binding(
    raw_criteria: Mapping[str, Any] | str | Path,
    *,
    default_metric: str = "worst_case_robust_acc",
) -> dict[str, Any]:
    """Bind normalized improvement criteria and its SHA-256 digest before measurement starts."""
    norm = normalize_improvement_criteria(raw_criteria, default_metric=default_metric)
    crit_sha = hashlib.sha256(_canonical_json_bytes(norm)).hexdigest()
    return {
        "criteria": norm,
        "criteria_sha256": crit_sha,
        "binding_stage": "pre_measurement",
        "bound_before_measurement_at_utc": datetime.now(timezone.utc).isoformat(),
    }


@dataclass
class ConformityDossier:
    """Tamper-evident regulatory & engineering conformity evidence dossier."""

    schema_version: str
    generated_at_utc: str
    target_name: str
    overall_passed: bool
    model_fingerprint: dict[str, Any] | None
    dataset_fingerprint: dict[str, Any] | None
    git_provenance: dict[str, Any]
    pillar_coverage: dict[str, dict[str, Any]]
    findings: list[dict[str, Any]] = field(default_factory=list)
    evasion_summary: dict[str, Any] = field(default_factory=dict)
    backdoor_summary: dict[str, Any] | None = None
    privacy_summary: dict[str, Any] | None = None
    quantization_summary: dict[str, Any] | None = None
    regression_diff: dict[str, Any] | None = None
    pre_measurement_criteria: dict[str, Any] | None = None
    dossier_sha256: str = ""
    hmac_sha256: str | None = None

    def _unsigned_payload(self) -> dict[str, Any]:
        raw = asdict(self)
        raw.pop("dossier_sha256", None)
        raw.pop("hmac_sha256", None)
        if raw.get("pre_measurement_criteria") is None:
            raw.pop("pre_measurement_criteria", None)
        return raw

    def seal(self, signing_key: str | bytes | None = None) -> ConformityDossier:
        """Compute canonical SHA-256 digest and optional HMAC-SHA256 signature."""
        canon = _canonical_json_bytes(self._unsigned_payload())
        self.dossier_sha256 = hashlib.sha256(canon).hexdigest()
        if signing_key is not None:
            key_b = signing_key.encode("utf-8") if isinstance(signing_key, str) else bytes(signing_key)
            self.hmac_sha256 = hmac.new(key_b, canon, hashlib.sha256).hexdigest()
        else:
            self.hmac_sha256 = None
        return self

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        if raw.get("pre_measurement_criteria") is None:
            raw.pop("pre_measurement_criteria", None)
        return raw

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False) + "\n"

    def format_markdown(self) -> str:
        verdict = "PASS" if self.overall_passed else "FAIL"
        lines = [
            f"# Model Security & Conformity Dossier — `{self.target_name}` ({verdict})",
            "",
            "## 1. Cryptographic Provenance & Integrity",
            f"- **Generated (UTC)**: `{self.generated_at_utc}`",
            f"- **Dossier SHA-256**: `{self.dossier_sha256}`",
            f"- **HMAC Signature**: `{'SIGNED (' + self.hmac_sha256[:16] + '...)' if self.hmac_sha256 else 'unsigned (SHA-256 digest only)'}`",
        ]
        if self.model_fingerprint is not None:
            label = (
                "Model Descriptor Only" if self.model_fingerprint.get("kind") == "callable_adapter"
                else "Model Fingerprint"
            )
            lines.append(
                f"- **{label}**: `{self.model_fingerprint.get('class_name')}` "
                f"(SHA-256 `{str(self.model_fingerprint.get('sha256', ''))[:16]}...`)"
            )
        fp = self.dataset_fingerprint
        if fp is not None:
            if fp.get("status") == "unavailable":
                lines.append(f"- **Eval Slice Evidence**: unavailable (`{fp['reason']}`).")
            else:
                count = str(fp["num_samples_hashed"])
                label = "Supplied Dataset Fingerprint"
                if fp.get("scope") == "reported_tensor_prefix":
                    count += f" of {fp['reported_num_samples']} samples (cap {fp['max_samples']})"
                    label = "Eval Slice Fingerprint"
                lines.append(f"- **{label}**: `{count}` (SHA-256 `{fp['sha256'][:16]}...`)")
        if self.git_provenance.get("commit_sha"):
            lines.append(
                f"- **Git Revision**: `{self.git_provenance['commit_sha'][:12]}` "
                f"(branch `{self.git_provenance.get('branch')}`, dirty=`{self.git_provenance.get('dirty')}`)"
            )

        lines.extend(
            [
                "",
                "## 2. EU AI Act Article 15 / NIST AI 100-2 / MITRE ATLAS Coverage Matrix",
                "| Threat Pillar | Status | NIST AI 100-2 | MITRE ATLAS | EU AI Act |",
                "| --- | :---: | --- | --- | --- |",
            ]
        )
        for pillar_name, info in self.pillar_coverage.items():
            st = str(info.get("status", "NOT_RUN"))
            nist = ", ".join(info.get("nist_ai_100_2_categories", [])) or str(info.get("nist_ai_100_2", "-"))
            atlas = ", ".join(info.get("mitre_atlas", []))
            eu = ", ".join(info.get("eu_ai_act", []))
            lines.append(f"| `{pillar_name}` | **{st}** | `{nist}` | `{atlas}` | {eu} |")

        privacy = self.pillar_coverage.get("privacy_mia_and_extraction", {})
        if "assessments" in privacy and privacy.get("status") != "NOT_RUN":
            detail = ", ".join(f"{name}={state}" for name, state in privacy["assessments"].items())
            lines.extend(["", "- **Privacy assessments**: " + (detail or "Unspecified in the supplied report.")])

        if self.regression_diff is not None:
            lines.extend(["", "## 3. Baseline PR Regression Diff"])
            for k, v in self.regression_diff.get("deltas", {}).items():
                lines.append(f"- `{k}`: `{v}`")
            for reg in self.regression_diff.get("regressions", []):
                lines.append(f"- **REGRESSION**: `{reg}`")

        lines.extend(["", "## 4. Structured Security Findings"])
        if not self.findings:
            lines.append("- Zero blocking red flags detected across executed pillars.")
        else:
            for f in self.findings:
                lines.append(
                    f"- **[{f['severity'].upper()}]** `{f['rule_id']}` "
                    f"(NIST: `{f['standards']['nist_ai_100_2']}`, ATLAS: `{','.join(f['standards']['mitre_atlas'])}`) — {f['message']}"
                )
        lines.append("")
        return "\n".join(lines)


def _pillar_summary(report: Any | None) -> dict[str, Any] | None:
    if report is None:
        return None
    payload = dict(report.to_dict() if hasattr(report, "to_dict") else report)
    # The wire format uses string keys, including class IDs in per-class statistics.
    return json.loads(json.dumps(payload))


def _privacy_coverage(summary: Mapping[str, Any], findings: list[dict[str, Any]]) -> dict[str, Any]:
    """Describe recorded checks separately from blocking findings in the combined privacy pillar."""
    flagged = {
        finding["standards"]["nist_ai_100_2"] for finding in findings
        if finding["source"] == "privacy_auditor" and finding["severity"] == "error"
    }

    def has_rate(field: str) -> bool:
        value = summary.get(field)
        return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1

    mia_measured = any(has_rate(k) for k in (
        "mia_loss_auc", "mia_mentr_auc", "mia_confidence_auc", "mia_advantage",
        "mia_tpr_at_1pct_fpr", "mia_tpr_at_5pct_fpr",
    ))
    queries = summary.get("extraction_queries_used")
    extraction_measured = type(queries) is int and queries > 0 and has_rate("extraction_agreement_rate")
    assessments = {}
    nist = []
    atlas = []
    for name, mapping, measured in (
        ("membership_inference", STANDARDS_MAPPING["privacy_mia"], mia_measured),
        ("model_extraction", STANDARDS_MAPPING["privacy_extraction"], extraction_measured),
    ):
        blocked = mapping["nist_ai_100_2"] in flagged
        if measured or blocked:
            assessments[name] = "flagged" if blocked else "measured"
            nist.append(mapping["nist_ai_100_2"])
            atlas.extend(mapping["mitre_atlas"])
    return {
        **STANDARDS_MAPPING["privacy_mia"],
        "nist_ai_100_2": next((category for category in nist if category in flagged), nist[0] if nist else "Unspecified"),
        "nist_ai_100_2_categories": nist,
        "mitre_atlas": atlas,
        "assessments": assessments,
    }


def _dossier_dataset_fingerprint(
    report: AdvVerifyReport,
    x: torch.Tensor | Iterable[tuple[torch.Tensor, torch.Tensor]] | None,
    y: torch.Tensor | None,
) -> dict[str, Any] | None:
    """Describe a supplied archive or fingerprint the reported tensor prefix, capped at 256."""
    if x is None:
        return None
    if report.red_team is None:
        return compute_dataset_fingerprint(x, y)

    count = report.red_team.num_samples
    scope = {"reported_num_samples": count, "max_samples": _DATASET_FINGERPRINT_LIMIT}
    limit = min(count, _DATASET_FINGERPRINT_LIMIT)
    if not isinstance(x, torch.Tensor):
        # A second traversal could be shuffled, have different transforms, or already be exhausted.
        reason = "evaluated_iterable_not_captured"
    elif count <= 0:
        reason = "no_evaluated_samples"
    elif y is None or x.ndim == 0 or y.ndim == 0 or min(len(x), len(y)) < limit:
        reason = "insufficient_tensor_samples"
    else:
        return {
            **compute_dataset_fingerprint(x, y, max_samples=limit),
            **scope, "scope": "reported_tensor_prefix",
        }
    return {**scope, "status": "unavailable", "reason": reason}


def build_conformity_dossier(
    verify_report: AdvVerifyReport,
    *,
    backdoor_report: Any | None = None,
    privacy_report: Any | None = None,
    quant_report: Any | None = None,
    model_or_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    x_eval: torch.Tensor | Iterable[tuple[torch.Tensor, torch.Tensor]] | None = None,
    y_eval: torch.Tensor | None = None,
    regression_diff: dict[str, Any] | None = None,
    pre_measurement_criteria: dict[str, Any] | None = None,
    signing_key: str | bytes | None = None,
    repo_dir: str | Path | None = None,
) -> ConformityDossier:
    """Assemble and cryptographically seal a NIST AI 100-2 / EU AI Act Art. 15 conformity dossier."""
    backdoor_summary = _pillar_summary(verify_report.backdoor if backdoor_report is None else backdoor_report)
    privacy_summary = _pillar_summary(verify_report.privacy if privacy_report is None else privacy_report)
    quant_summary = _pillar_summary(verify_report.quantization if quant_report is None else quant_report)
    if regression_diff is None:
        regression_diff = verify_report.regression_diff

    findings: list[dict[str, Any]] = []
    # Gate red_flags already includes errors from these reports. Preserve their original sources.
    sources: dict[str, str] = {}
    for summary, source in (
        (backdoor_summary, "backdoor_auditor"),
        (privacy_summary, "privacy_auditor"),
        (quant_summary, "quantization_shift_auditor"),
    ):
        if summary is not None:
            sources.update((flag, source) for flag in summary.get("red_flags", []))
    if regression_diff is not None:
        sources.update((flag, "regression_gate") for flag in regression_diff.get("regressions", []))

    errors = dict.fromkeys([*verify_report.red_flags, *sources])
    for severity, flags in (("error", errors), ("warning", dict.fromkeys(verify_report.warnings))):
        for flag in flags:
            findings.append(
                {
                    "rule_id": ":".join(flag.split(":", 2)[:2]),
                    "source": sources.get(flag, "evasion_verify_gate"),
                    "severity": severity,
                    "message": flag,
                    "standards": map_flag_to_standards(flag),
                }
            )

    ancillary_checks = {
        "backdoor_audit_ok", "privacy_audit_ok", "quantization_shift_ok", "no_robustness_regression_ok"
    }
    evasion_checks = [passed for name, passed in verify_report.checks.items() if name not in ancillary_checks]
    evasion_passed = all(evasion_checks) if evasion_checks else verify_report.passed
    if any(flag not in sources for flag in verify_report.red_flags):
        evasion_passed = False
    pillar_coverage = {
        "evasion_and_anti_masking": {
            "status": "PASS" if evasion_passed else "FAIL",
            **STANDARDS_MAPPING["evasion_adaptive_anti_masking"],
        },
    }
    for name, mapping, summary in (
        ("poisoning_and_backdoor", "backdoor_poisoning", backdoor_summary),
        ("privacy_mia_and_extraction", "privacy_mia", privacy_summary),
        ("deployment_quantization_shift", "quantization_shift", quant_summary),
    ):
        status = "NOT_RUN" if summary is None else ("PASS" if summary.get("passed", False) else "FAIL")
        standards = STANDARDS_MAPPING[mapping]
        if mapping == "privacy_mia":
            standards = _privacy_coverage(summary or {}, findings)
        pillar_coverage[name] = {"status": status, **standards}
    overall_passed = (
        verify_report.passed
        and not errors
        and all(pillar["status"] != "FAIL" for pillar in pillar_coverage.values())
        and (regression_diff is None or bool(regression_diff.get("passed", False)))
    )

    model_fp = compute_model_fingerprint(model_or_fn) if model_or_fn is not None else None
    data_fp = _dossier_dataset_fingerprint(verify_report, x_eval, y_eval)

    dossier = ConformityDossier(
        schema_version="1.3.0",
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        target_name=verify_report.target_name,
        overall_passed=overall_passed,
        model_fingerprint=model_fp,
        dataset_fingerprint=data_fp,
        git_provenance=get_git_provenance(repo_dir),
        pillar_coverage=pillar_coverage,
        findings=findings,
        evasion_summary=dict(verify_report.summary),
        backdoor_summary=backdoor_summary,
        privacy_summary=privacy_summary,
        quantization_summary=quant_summary,
        regression_diff=regression_diff,
        pre_measurement_criteria=(
            dict(pre_measurement_criteria) if pre_measurement_criteria is not None else None
        ),
    )
    return dossier.seal(signing_key=signing_key)


def _legacy_class_index_bytes(unsigned: dict[str, Any]) -> bytes | None:
    # v1.3.0 sorted integer class IDs before JSON converted them to strings.
    summary = unsigned.get("backdoor_summary")
    if unsigned.get("schema_version") != "1.3.0" or not isinstance(summary, dict):
        return None
    restored = dict(summary)
    changed = False
    for name in ("anomaly_indices", "trigger_l1_norms", "trigger_target_asrs"):
        values = summary.get(name)
        if not isinstance(values, dict) or not values:
            continue
        try:
            indexed = {int(key): value for key, value in values.items()}
        except (TypeError, ValueError):
            return None
        if {str(key) for key in indexed} != set(values):
            return None
        restored[name] = indexed
        changed = True
    if not changed:
        return None
    return _canonical_json_bytes({**unsigned, "backdoor_summary": restored})


def verify_dossier_integrity(
    dossier_or_dict: ConformityDossier | Mapping[str, Any],
    *,
    signing_key: str | bytes | None = None,
) -> tuple[bool, list[str]]:
    """Verify that a serialized ConformityDossier has not been tampered with after sealing."""
    data = dossier_or_dict.to_dict() if isinstance(dossier_or_dict, ConformityDossier) else dict(dossier_or_dict)
    recorded_sha = str(data.get("dossier_sha256", ""))
    recorded_hmac = data.get("hmac_sha256")
    unsigned = {k: v for k, v in data.items() if k not in ("dossier_sha256", "hmac_sha256")}
    canon = _canonical_json_bytes(unsigned)
    expected_sha = hashlib.sha256(canon).hexdigest()

    errors: list[str] = []
    if recorded_sha.isascii() and not hmac.compare_digest(recorded_sha, expected_sha):
        legacy = _legacy_class_index_bytes(unsigned)
        if legacy is not None and hmac.compare_digest(recorded_sha, hashlib.sha256(legacy).hexdigest()):
            canon = legacy
            expected_sha = recorded_sha

    if not recorded_sha.isascii() or not hmac.compare_digest(recorded_sha, expected_sha):
        errors.append(f"SHA-256 digest mismatch: expected {expected_sha}, recorded {recorded_sha}")

    if signing_key is not None:
        if not recorded_hmac:
            errors.append("Signing key supplied, but dossier contains no HMAC-SHA256 signature.")
        else:
            key_b = signing_key.encode("utf-8") if isinstance(signing_key, str) else bytes(signing_key)
            expected_hmac = hmac.new(key_b, canon, hashlib.sha256).hexdigest()
            if not isinstance(recorded_hmac, str) or not recorded_hmac.isascii() or not hmac.compare_digest(recorded_hmac, expected_hmac):
                errors.append("HMAC-SHA256 signature verification failed (invalid key or tampered payload).")
    return len(errors) == 0, errors


def export_sarif(
    verify_report: AdvVerifyReport,
    *,
    backdoor_report: Any | None = None,
    privacy_report: Any | None = None,
    quant_report: Any | None = None,
    artifact_uri: str = "adv_eval/interface.py",
) -> dict[str, Any]:
    """Export findings as a valid SARIF 2.1.0 JSON object for GitHub Security / GitLab CI tabs."""
    from wannado.adv import __version__

    dossier = verify_report.dossier
    if dossier is not None:
        valid, errors = verify_dossier_integrity(dossier)
        if not valid:
            raise ValueError("Cannot export SARIF from a dossier with an invalid digest: " + ", ".join(errors))
        # Gate callers pass the pillar objects used to seal the attached dossier. Existing
        # callers may also explicitly request a different set of evidence for a separate export.
        for report, key in (
            (backdoor_report, "backdoor_summary"),
            (privacy_report, "privacy_summary"),
            (quant_report, "quantization_summary"),
        ):
            if report is not None and _pillar_summary(report) != _pillar_summary(dossier.get(key)):
                dossier = None
                break
    if dossier is None:
        dossier = build_conformity_dossier(
            verify_report,
            backdoor_report=backdoor_report,
            privacy_report=privacy_report,
            quant_report=quant_report,
        ).to_dict()
    rules_by_id: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for finding in dossier["findings"]:
        rule_id = str(finding["rule_id"])
        std = finding["standards"]
        if rule_id not in rules_by_id:
            rules_by_id[rule_id] = {
                "id": rule_id,
                "name": rule_id.replace(":", "_"),
                "shortDescription": {"text": f"Adversarial ML security check: {rule_id}"},
                "properties": {
                    "tags": [
                        "security",
                        "adversarial-ml",
                        std["nist_ai_100_2"],
                        *std["mitre_atlas"],
                        *std["eu_ai_act"],
                    ]
                },
            }
        results.append(
            {
                "ruleId": rule_id,
                "level": "error" if finding["severity"] == "error" else "warning",
                "message": {
                    "text": (
                        f"{finding['message']} "
                        f"[NIST={std['nist_ai_100_2']}; ATLAS={','.join(std['mitre_atlas'])}; "
                        f"EU_AI_Act={','.join(std['eu_ai_act'])}]"
                    )
                },
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": artifact_uri},
                        }
                    }
                ],
            }
        )

    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "wannado-adv",
                        "version": __version__,
                        "informationUri": "https://github.com/JietaoZhao/wannado-adv",
                        "rules": list(rules_by_id.values()),
                    }
                },
                "results": results,
                "properties": {
                    "target_name": dossier["target_name"],
                    "overall_passed": dossier["overall_passed"],
                    "dossier_sha256": dossier["dossier_sha256"],
                },
            }
        ],
    }


__all__ = [
    "STANDARDS_MAPPING",
    "ConformityDossier",
    "build_conformity_dossier",
    "compare_verdicts",
    "compute_dataset_fingerprint",
    "compute_model_fingerprint",
    "export_sarif",
    "get_git_provenance",
    "map_flag_to_standards",
    "verify_dossier_integrity",
]
