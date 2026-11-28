"""Policy-driven admission review & offline HTML report renderer (`wannado-adv review`).

Separates three orthogonal release-gate axes so compliance officers never mistake a partial
1-pillar scan, a simulated quantization check, or an unsigned archive for full release readiness:
  1. ``model_risk``             — Executed pillar outcomes, blocking findings/warnings, and policy thresholds
  2. ``evidence_completeness``  — Coverage of every pillar, real-quantization proof, and asset identity required by policy
  3. ``archive_authenticity``   — Cryptographic SHA-256 / HMAC integrity and SARIF dossier binding
"""

from __future__ import annotations

import hashlib
import html
import json
import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from wannado.adv.reporter.conformity import verify_dossier_integrity

ALL_FOUR_PILLARS: tuple[str, ...] = (
    "evasion_and_anti_masking",
    "poisoning_and_backdoor",
    "privacy_mia_and_extraction",
    "deployment_quantization_shift",
)

PILLAR_LABELS: dict[str, str] = {
    "evasion_and_anti_masking": "Evasion & Anti-Masking (Carlini 2.0)",
    "poisoning_and_backdoor": "Poisoning & Backdoor (Neural Cleanse / STRIP)",
    "privacy_mia_and_extraction": "Privacy (MIA & Model Extraction)",
    "deployment_quantization_shift": "Deployment Quantization Shift",
}

PILLAR_NEXT_STEPS: dict[str, str] = {
    "evasion_and_anti_masking": "Run `wannado-adv verify --interface ./adv_eval/interface.py` to generate evasion evidence.",
    "poisoning_and_backdoor": "Re-run `wannado-adv verify` with `--check-backdoor` (or `audit_backdoor()`).",
    "privacy_mia_and_extraction": "Supply training member samples (`member_data`) to `verify_robustness_gate()` / `audit_privacy()`.",
    "deployment_quantization_shift": "Supply a real quantized deployment artifact (`quantized_model_or_fn`) or `--check-quant` (simulated).",
}

_LOW_PRECISION_TOKENS = (
    "torch.qint8",
    "torch.quint8",
    "torch.qint32",
    "torch.int8",
    "torch.uint8",
    "torch.float16",
    "torch.bfloat16",
    "int8",
    "uint8",
    "int4",
    "uint4",
    "float16",
    "bfloat16",
)

_UNVERIFIED_QUANT_SOURCES: frozenset[str] = frozenset(
    {
        "onnxruntime_session_only_no_onnx_parser",
        "onnxruntime_session_io_dtypes",
        "pytorch_eager_untraceable_python_forward",
        "torchscript_uninspectable",
        "opaque_callable_uninspectable",
        "simulated_quantization_wrapper",
    }
)

_POLICY_IMPROVEMENT_METRIC_ALIASES: dict[str, str] = {
    "robust_acc": "worst_case_robust_acc",
    "worst_case_robust_acc": "worst_case_robust_acc",
    "clean_acc": "clean_acc",
    "output_drift": "worst_case_output_l2_drift",
    "output_l2_drift": "worst_case_output_l2_drift",
    "drift": "worst_case_output_l2_drift",
    "worst_case_output_l2_drift": "worst_case_output_l2_drift",
}


def _normalize_policy_improvement_criteria(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise TypeError("Policy improvement_criteria must be a JSON object or null.")
    raw_metric = str(raw.get("metric", "worst_case_robust_acc")).strip()
    metric = _POLICY_IMPROVEMENT_METRIC_ALIASES.get(raw_metric, raw_metric)
    if metric not in ("worst_case_robust_acc", "clean_acc", "worst_case_output_l2_drift"):
        raise ValueError(
            f"Unsupported policy improvement_criteria metric '{raw_metric}'. "
            "Allowed: worst_case_robust_acc (robust_acc), clean_acc, worst_case_output_l2_drift (output_drift)."
        )
    default_dir = "lower" if metric == "worst_case_output_l2_drift" else "higher"
    direction = str(raw.get("direction", default_dir)).lower()
    if direction not in ("higher", "lower"):
        raise ValueError(f"Policy improvement_criteria direction must be 'higher' or 'lower', got {direction!r}.")
    min_gain = float(raw.get("min_gain", 1e-6))
    if isinstance(raw.get("min_gain"), bool) or not math.isfinite(min_gain) or min_gain <= 0.0:
        raise ValueError("Policy improvement_criteria min_gain must be a finite number > 0.")
    return {
        "metric": metric,
        "direction": direction,
        "min_gain": min_gain,
        "require_model_change": bool(raw.get("require_model_change", True)),
    }


def _canonical_policy_sha256(pol: Mapping[str, Any]) -> str:
    body: dict[str, Any] = {}
    for k, v in pol.items():
        if k == "policy_sha256":
            continue
        if k == "require_file_identity" and not v:
            continue
        if k == "improvement_criteria" and v is None:
            continue
        body[k] = v
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_release_policy(policy: Mapping[str, Any] | str | Path | None) -> dict[str, Any]:
    """Load and normalize a release admission policy (default: all 4 pillars required)."""
    raw: dict[str, Any]
    if policy is None:
        raw = {}
    elif isinstance(policy, (str, Path)):
        p = Path(policy).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Release policy file not found: {p}")
        loaded = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(loaded, Mapping):
            raise TypeError("Release policy JSON must be an object.")
        raw = dict(loaded)
    elif isinstance(policy, Mapping):
        raw = dict(policy)
    else:
        raise TypeError("policy must be a file path, mapping, or None.")

    req_raw = raw.get("required_pillars", list(ALL_FOUR_PILLARS))
    if isinstance(req_raw, str) and req_raw.lower() == "all":
        required_pillars = list(ALL_FOUR_PILLARS)
    elif isinstance(req_raw, Sequence) and not isinstance(req_raw, (str, bytes)):
        required_pillars = []
        for item in req_raw:
            name = str(item)
            if name not in ALL_FOUR_PILLARS:
                raise ValueError(
                    f"Unknown required pillar '{name}'. Valid pillars: {', '.join(ALL_FOUR_PILLARS)}."
                )
            if name not in required_pillars:
                required_pillars.append(name)
        if not required_pillars:
            raise ValueError("Release policy must declare at least one required pillar.")
    else:
        raise ValueError("required_pillars must be a list of pillar names or 'all'.")

    thresholds = dict(raw.get("thresholds", {}))
    allowed_threshold_keys = (
        "min_clean_acc",
        "min_robust_acc",
        "max_output_drift",
        "max_quant_robust_drop",
        "max_robust_regression",
        "max_clean_regression",
        "max_drift_increase",
    )
    for k in allowed_threshold_keys:
        if k in raw and k not in thresholds:
            thresholds[k] = raw[k]

    cleaned_thresholds: dict[str, float] = {}
    for tk, tv in thresholds.items():
        if tk not in allowed_threshold_keys:
            raise ValueError(f"Unsupported policy threshold '{tk}'. Allowed: {', '.join(allowed_threshold_keys)}.")
        if tv is None:
            continue
        if isinstance(tv, bool) or not isinstance(tv, (int, float)) or not math.isfinite(float(tv)):
            raise ValueError(f"Policy threshold '{tk}' must be a finite number, got {tv!r}.")
        cleaned_thresholds[tk] = float(tv)

    req_file_id = bool(raw.get("require_file_identity", False))
    imp_crit = _normalize_policy_improvement_criteria(raw.get("improvement_criteria"))
    normalized: dict[str, Any] = {
        "policy_name": str(raw.get("policy_name", raw.get("name", "default-four-pillar-release"))),
        "required_pillars": required_pillars,
        "require_real_quantization": bool(raw.get("require_real_quantization", False)),
        "require_signature": bool(raw.get("require_signature", False)),
        "require_asset_identity": bool(raw.get("require_asset_identity", False) or req_file_id),
        "require_file_identity": req_file_id,
        "allow_warnings": bool(raw.get("allow_warnings", True)),
        "thresholds": cleaned_thresholds,
        "improvement_criteria": imp_crit,
    }
    normalized["policy_sha256"] = _canonical_policy_sha256(normalized)
    return normalized


def _find_sarif_in_dir(run_dir: Path) -> Path | None:
    for name in ("verification_report.sarif", "verification_report.sarif.json"):
        p = run_dir / name
        if p.is_file():
            return p
    for p in sorted(run_dir.glob("*.sarif*")):
        if p.is_file():
            return p
    return None


def _extract_quantization_evidence(
    dossier: Mapping[str, Any],
    protocol: Mapping[str, Any] | None,
) -> tuple[str, dict[str, Any] | None]:
    q_sum = dossier.get("quantization_summary")
    if q_sum is None:
        return "not_run", None
    ev: dict[str, Any] | None = None
    if isinstance(q_sum, Mapping) and isinstance(q_sum.get("quantization_evidence"), Mapping):
        ev = dict(q_sum["quantization_evidence"])
    elif isinstance(protocol, Mapping) and isinstance(protocol.get("quantization_evidence"), Mapping):
        ev = dict(protocol["quantization_evidence"])
    kind = ""
    if ev and ev.get("quantization_kind"):
        kind = str(ev["quantization_kind"])
    elif isinstance(q_sum, Mapping) and q_sum.get("quantization_kind"):
        kind = str(q_sum["quantization_kind"])
    elif isinstance(protocol, Mapping) and protocol.get("quantization_kind"):
        kind = str(protocol["quantization_kind"])
    else:
        kind = "unspecified_or_custom"
    return kind, ev


def _has_verified_real_quantization(kind: str, ev: Mapping[str, Any] | None) -> tuple[bool, str]:
    if kind == "insufficient_quantization_evidence":
        note = ev.get("evidence_note") if isinstance(ev, Mapping) else None
        return (
            False,
            "Insufficient quantization evidence (证据不足): "
            + (str(note) if note else "Unable to verify quantized operators or reduced-precision weights."),
        )
    if kind != "real_quantized_artifact":
        return False, f"Recorded quantization_kind is '{kind}', not 'real_quantized_artifact'."
    if not isinstance(ev, Mapping):
        return False, "Missing quantization_evidence block proving real quantized artifact metadata."
    ev_src = str(ev.get("evidence_source", ""))
    if ev_src in _UNVERIFIED_QUANT_SOURCES or ev.get("evidence_sufficient") is False:
        return (
            False,
            f"Insufficient quantization evidence (证据不足): evidence_source='{ev_src}' does not prove real quantization.",
        )
    if ev.get("evidence_traceable_to_output") is False:
        return (
            False,
            (
                "Insufficient quantization evidence (证据不足): observed low-precision metadata could not be traced "
                "to the evaluated output computation."
            ),
        )
    if "evaluated_output_name" in ev and not ev.get("evaluated_output_name"):
        return False, "Missing evaluated_output_name in quantization_evidence."
    if not ev.get("artifact_sha256"):
        return False, "Missing quantized artifact SHA-256 in quantization_evidence."
    if not ev.get("artifact_format") or not ev.get("backend"):
        return False, "Missing artifact_format or backend in quantization_evidence."
    raw_ops = ev.get("active_quantization_ops") if "active_quantization_ops" in ev else ev.get("quantization_ops_detected")
    ops = [str(o) for o in (raw_ops or []) if str(o)]
    has_active_weights_field = "active_low_precision_weights" in ev
    active_weights = [w for w in (ev.get("active_low_precision_weights") or []) if isinstance(w, Mapping)]
    if has_active_weights_field:
        if not ops and not active_weights:
            return (
                False,
                (
                    "Artifact lacks output-reachable quantization operators or active reduced-precision weights "
                    "(仅低精度接口或未使用张量不构成严格量化证据)."
                ),
            )
    else:
        precs = [str(p).lower() for p in (ev.get("precision_evidence") or []) if str(p)]
        obs_low = [str(p).lower() for p in (ev.get("observed_low_precision_dtypes") or []) if str(p)]
        has_low_prec = bool(obs_low) or any(p in _LOW_PRECISION_TOKENS for p in precs)
        if not ops and not has_low_prec:
            return False, "Artifact lacks directly observed quantization operators or reduced-precision weights."
    n_eval = ev.get("num_samples_evaluated")
    if not isinstance(n_eval, int) or isinstance(n_eval, bool) or n_eval <= 0:
        return False, "Missing positive num_samples_evaluated in quantization_evidence."
    return True, "Verified real quantized deployment artifact."


def _load_run_bundle(
    run_or_dossier: str | Path | Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None, Path | None]:
    """Return (dossier_dict, sarif_dict_or_none, protocol_dict_or_none, run_dir_or_none)."""
    if isinstance(run_or_dossier, Mapping):
        if "pillar_coverage" in run_or_dossier and "dossier_sha256" in run_or_dossier:
            return dict(run_or_dossier), None, None, None
        if isinstance(run_or_dossier.get("dossier"), Mapping):
            proto = run_or_dossier.get("protocol")
            return (
                dict(run_or_dossier["dossier"]),
                None,
                dict(proto) if isinstance(proto, Mapping) else None,
                None,
            )
        raise ValueError("Mapping must be a ConformityDossier dict or AdvVerifyReport dict with 'dossier'.")

    p = Path(run_or_dossier).resolve()
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected JSON object in {p}")
        run_dir = p.parent
        dossier = dict(data["dossier"]) if isinstance(data.get("dossier"), Mapping) else dict(data)
    elif p.is_dir():
        run_dir = p
        d_path = p / "conformity_dossier.json"
        if not d_path.is_file():
            v_path = p / "verification_verdict.json"
            if v_path.is_file():
                v_data = json.loads(v_path.read_text(encoding="utf-8"))
                if isinstance(v_data.get("dossier"), Mapping):
                    dossier = dict(v_data["dossier"])
                else:
                    raise FileNotFoundError(f"Neither conformity_dossier.json nor embedded dossier found in {p}")
            else:
                raise FileNotFoundError(f"conformity_dossier.json not found in {p}")
        else:
            dossier = json.loads(d_path.read_text(encoding="utf-8"))
    else:
        raise FileNotFoundError(f"Evidence path not found: {p}")

    sarif_dict: dict[str, Any] | None = None
    sarif_path = _find_sarif_in_dir(run_dir)
    if sarif_path is not None:
        try:
            loaded_s = json.loads(sarif_path.read_text(encoding="utf-8"))
            if isinstance(loaded_s, Mapping):
                sarif_dict = dict(loaded_s)
        except (OSError, ValueError):
            sarif_dict = {"_parse_error": str(sarif_path.name)}

    proto_dict: dict[str, Any] | None = None
    proto_path = run_dir / "protocol.json"
    if proto_path.is_file():
        loaded_p = json.loads(proto_path.read_text(encoding="utf-8"))
        if isinstance(loaded_p, Mapping):
            proto_dict = dict(loaded_p)

    return dossier, sarif_dict, proto_dict, run_dir


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _as_map(val: Any) -> Mapping[str, Any]:
    return val if isinstance(val, Mapping) else {}


def _parse_semver(ver: Any) -> tuple[int, int, int]:
    parts = str(ver or "0.0.0").split(".")
    out: list[int] = []
    for idx in range(3):
        try:
            out.append(int(parts[idx]))
        except (IndexError, ValueError):
            out.append(0)
    return out[0], out[1], out[2]


def verify_asset_identity_binding(
    intake: Mapping[str, Any],
    protocol: Mapping[str, Any] | None,
    dossier: Mapping[str, Any],
    *,
    require_file_identity: bool = False,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Verify intake.json, protocol.json, and conformity_dossier.json refer to the same run & assets.

    Enforces strict same-kind model identity matching: when intake inspected an on-disk model file,
    the runtime side MUST independently record a matching `file_sha256` (state_dict matching alone
    cannot substitute for file identity on schema >= 1.2.0 or under `require_file_identity=True`).
    """
    errors: list[str] = []
    if intake.get("intake_status") != "READY":
        errors.append(f"asset_identity_mismatch:intake_not_ready (status={intake.get('intake_status')!r})")
    proto = _as_map(protocol)
    if not proto:
        errors.append("asset_identity_mismatch:missing_protocol_json")

    in_model = _as_map(intake.get("model"))
    in_mfp = _as_map(in_model.get("fingerprint"))
    in_file_sha = (
        in_model.get("file_sha256")
        or in_mfp.get("file_sha256")
        or (in_mfp.get("sha256") if in_mfp.get("kind") == "file_artifact" else None)
    )
    in_state_sha = in_mfp.get("state_sha256") or (
        in_mfp.get("sha256") if in_mfp.get("kind") == "torch_module" else None
    )

    proto_mfp = _as_map(proto.get("model_fingerprint"))
    doss_mfp = _as_map(dossier.get("model_fingerprint"))
    proto_msha = proto_mfp.get("sha256")
    doss_msha = doss_mfp.get("sha256")

    proto_file_sha = (
        proto.get("model_file_sha256")
        or proto_mfp.get("file_sha256")
        or (proto_mfp.get("sha256") if proto_mfp.get("kind") == "file_artifact" else None)
    )
    doss_file_sha = doss_mfp.get("file_sha256") or (
        doss_mfp.get("sha256") if doss_mfp.get("kind") == "file_artifact" else None
    )
    run_file_sha = proto_file_sha or doss_file_sha

    proto_state_sha = (
        proto.get("model_state_sha256")
        or proto_mfp.get("state_sha256")
        or (proto_mfp.get("sha256") if proto_mfp.get("kind") == "torch_module" else None)
    )
    doss_state_sha = doss_mfp.get("state_sha256") or (
        doss_mfp.get("sha256") if doss_mfp.get("kind") == "torch_module" else None
    )
    run_state_sha = proto_state_sha or doss_state_sha

    if proto_msha and doss_msha and proto_msha != doss_msha:
        errors.append(
            f"asset_identity_mismatch:model (protocol={str(proto_msha)[:16]} != dossier={str(doss_msha)[:16]})"
        )
    if proto_file_sha and doss_file_sha and proto_file_sha != doss_file_sha:
        errors.append(
            f"asset_identity_mismatch:model_file_sha256 "
            f"(protocol={str(proto_file_sha)[:16]} != dossier={str(doss_file_sha)[:16]})"
        )

    proto_semver = _parse_semver(proto.get("schema_version", "1.0.0"))
    is_legacy_proto = proto_semver < (1, 2, 0)
    runtime_identity_bound_at = (
        proto.get("model_identity_bound_at")
        or proto_mfp.get("identity_bound_at")
        or doss_mfp.get("identity_bound_at")
    )
    runtime_identity_source = (
        proto.get("model_identity_source")
        or proto_mfp.get("identity_source")
        or doss_mfp.get("identity_source")
    )
    intake_identity_source = in_mfp.get("identity_source") or in_model.get("identity_source")
    intake_identity_bound_at = in_mfp.get("identity_bound_at") or in_model.get("identity_bound_at")
    is_strict_load_bound = (runtime_identity_bound_at == "model_load") and (
        runtime_identity_source in (None, "loaded_file_bytes", "loaded_onnx_with_external_data")
    )
    model_identity_level = "unverified"
    matched_file_sha: str | None = None

    if in_file_sha and run_file_sha:
        if in_file_sha != run_file_sha:
            errors.append(
                f"asset_identity_mismatch:model_file_sha256 "
                f"(intake_file={str(in_file_sha)[:16]} != runtime_file={str(run_file_sha)[:16]})"
            )
            model_identity_level = "file_hash_mismatch"
        elif is_strict_load_bound:
            matched_file_sha = str(run_file_sha)
            model_identity_level = "file_bytes_verified"
            if in_state_sha and run_state_sha and in_state_sha != run_state_sha:
                errors.append(
                    f"asset_identity_mismatch:model_state_sha256 "
                    f"(intake_state={str(in_state_sha)[:16]} != runtime_state={str(run_state_sha)[:16]})"
                )
        else:
            matched_file_sha = str(run_file_sha)
            model_identity_level = "legacy_file_sha_not_load_bound"
            if in_state_sha and run_state_sha and in_state_sha != run_state_sha:
                errors.append(
                    f"asset_identity_mismatch:model_state_sha256 "
                    f"(intake_state={str(in_state_sha)[:16]} != runtime_state={str(run_state_sha)[:16]})"
                )
            if require_file_identity:
                errors.append(
                    "asset_identity_mismatch:runtime_file_identity_not_load_bound "
                    "(strict file identity requires runtime identity_bound_at='model_load', "
                    f"got {runtime_identity_bound_at!r})"
                )
    elif in_file_sha and not run_file_sha:
        if require_file_identity or not is_legacy_proto:
            extra_deg = (
                f" ({runtime_identity_bound_at}: {runtime_identity_source})"
                if str(runtime_identity_bound_at or "").startswith("degraded_")
                else ""
            )
            errors.append(
                "asset_identity_mismatch:missing_runtime_file_sha256 "
                f"(intake recorded file_sha256={str(in_file_sha)[:16]}, "
                f"but runtime did not independently record a loaded model file_sha256{extra_deg})"
            )
            model_identity_level = (
                "degraded_unverified_external_data"
                if str(runtime_identity_bound_at or "").startswith("degraded_")
                else "unverified_missing_runtime_file_hash"
            )
        else:
            if not in_state_sha or not run_state_sha or in_state_sha != run_state_sha:
                errors.append(
                    f"asset_identity_mismatch:model "
                    f"(intake_state={str(in_state_sha)[:16]} != runtime_state={str(run_state_sha)[:16]})"
                )
                model_identity_level = "state_hash_mismatch"
            else:
                model_identity_level = "legacy_state_dict_only"
    elif not in_file_sha and not run_file_sha:
        if str(intake_identity_bound_at or "").startswith("degraded_") or str(
            runtime_identity_bound_at or ""
        ).startswith("degraded_"):
            model_identity_level = "degraded_unverified_external_data"
            errors.append(
                "asset_identity_mismatch:degraded_unverified_external_data "
                "(path fallback could not load-bind complete ONNX external weight files)"
            )
        elif not in_state_sha or not run_state_sha:
            errors.append("asset_identity_mismatch:model_fingerprint_missing")
            model_identity_level = "missing"
        elif in_state_sha != run_state_sha:
            errors.append(
                f"asset_identity_mismatch:model "
                f"(intake_state={str(in_state_sha)[:16]} != runtime_state={str(run_state_sha)[:16]})"
            )
            model_identity_level = "state_hash_mismatch"
        else:
            model_identity_level = "state_dict_only_in_memory"
            if require_file_identity:
                errors.append(
                    "asset_identity_mismatch:in_memory_state_only "
                    "(policy requires file_sha256 identity, but only in-memory state_dict match is available)"
                )
    else:
        # Runtime has file_sha256, intake does not
        if require_file_identity:
            extra_in_deg = (
                f" ({intake_identity_bound_at})"
                if str(intake_identity_bound_at or "").startswith("degraded_")
                else ""
            )
            errors.append(
                "asset_identity_mismatch:missing_intake_file_sha256 "
                f"(runtime loaded file_sha256={str(run_file_sha)[:16]}, "
                f"but intake has no bound file_sha256{extra_in_deg})"
            )
            model_identity_level = (
                "degraded_unverified_external_data"
                if str(intake_identity_bound_at or "").startswith("degraded_")
                else "unverified_missing_intake_file_hash"
            )
        elif in_state_sha and run_state_sha and in_state_sha == run_state_sha:
            model_identity_level = "state_dict_only_in_memory"
        else:
            errors.append(
                f"asset_identity_mismatch:model "
                f"(intake={str(in_state_sha)[:16]} != runtime_file={str(run_file_sha)[:16]})"
            )
            model_identity_level = "mismatch"

    in_samples = _as_map(intake.get("samples"))
    in_ds_fp = _as_map(in_samples.get("full_dataset_fingerprint"))
    proto_ds_fp = _as_map(proto.get("dataset_full_fingerprint"))
    in_ds_sha = in_ds_fp.get("sha256")
    proto_ds_sha = proto_ds_fp.get("sha256")
    if not in_ds_sha or not proto_ds_sha:
        errors.append("asset_identity_mismatch:samples_fingerprint_missing")
    elif in_ds_sha != proto_ds_sha or in_ds_fp.get("num_samples_hashed") != proto_ds_fp.get("num_samples_hashed"):
        errors.append(
            "asset_identity_mismatch:samples_and_labels "
            f"(intake N={in_ds_fp.get('num_samples_hashed')} sha={str(in_ds_sha)[:16]} != "
            f"protocol N={proto_ds_fp.get('num_samples_hashed')} sha={str(proto_ds_sha)[:16]})"
        )

    in_prep = intake.get("preprocessing_sha256")
    proto_prep = proto.get("preprocessing_sha256")
    if not in_prep or not proto_prep or in_prep != proto_prep:
        errors.append(
            f"asset_identity_mismatch:preprocessing (intake={str(in_prep)[:16]} != protocol={str(proto_prep)[:16]})"
        )

    proto_dsha = proto.get("dossier_sha256")
    doss_sha = dossier.get("dossier_sha256")
    if proto_dsha and doss_sha and proto_dsha != doss_sha:
        errors.append(
            f"asset_identity_mismatch:run_protocol (protocol dossier={str(proto_dsha)[:16]} != dossier={str(doss_sha)[:16]})"
        )

    consistent = len(errors) == 0
    return (
        consistent,
        errors,
        {
            "consistent": consistent,
            "verified": consistent,
            "model_identity_level": model_identity_level,
            "runtime_identity_bound_at": runtime_identity_bound_at,
            "runtime_identity_source": runtime_identity_source,
            "intake_identity_source": intake_identity_source,
            "intake_file_sha256": in_file_sha,
            "runtime_file_sha256": run_file_sha,
            "intake_state_sha256": in_state_sha,
            "runtime_state_sha256": run_state_sha,
            "model_file_sha256": matched_file_sha,
            "model_fingerprint_sha256": doss_msha,
            "dataset_sha256": proto_ds_sha,
            "num_samples": proto_ds_fp.get("num_samples_hashed"),
            "preprocessing_sha256": proto_prep,
            "dossier_sha256": doss_sha,
        },
    )


def review_evidence(
    run_or_dossier: str | Path | Mapping[str, Any],
    policy: Mapping[str, Any] | str | Path | None = None,
    *,
    intake: Mapping[str, Any] | str | Path | None = None,
    out_dir: str | Path | None = None,
    signing_key: str | bytes | None = None,
    require_signature: bool = False,
    require_asset_identity: bool = False,
    require_file_identity: bool = False,
) -> dict[str, Any]:
    """Evaluate existing verification evidence against an explicit release policy."""
    pol = load_release_policy(policy)
    eff_require_sig = bool(require_signature or pol["require_signature"])
    eff_require_file_id = bool(require_file_identity or pol.get("require_file_identity", False))
    eff_require_identity = bool(require_asset_identity or pol["require_asset_identity"] or eff_require_file_id)
    dossier, sarif_dict, protocol_dict, source_dir = _load_run_bundle(run_or_dossier)

    # 1. Archive Authenticity (independent axis)
    auth_errors: list[str] = []
    digest_ok, d_errs = verify_dossier_integrity(dossier, signing_key=signing_key)
    auth_errors.extend(d_errs)
    has_hmac = bool(dossier.get("hmac_sha256"))
    if eff_require_sig and signing_key is None:
        if not has_hmac:
            auth_errors.append("Policy requires a signed archive, but conformity_dossier.json has no HMAC.")
        else:
            auth_errors.append("Policy requires signature verification, but no signing key was supplied.")
    if sarif_dict is not None:
        if "_parse_error" in sarif_dict:
            auth_errors.append(f"Corrupt SARIF JSON file: {sarif_dict['_parse_error']}")
        else:
            runs = sarif_dict.get("runs", [])
            sarif_sha = (
                runs[0].get("properties", {}).get("dossier_sha256")
                if isinstance(runs, list) and runs and isinstance(runs[0], Mapping)
                else None
            )
            if sarif_sha and sarif_sha != dossier.get("dossier_sha256"):
                auth_errors.append(
                    f"SARIF dossier_sha256 ({sarif_sha}) does not match conformity_dossier.json "
                    f"({dossier.get('dossier_sha256')})."
                )

    if auth_errors:
        archive_authenticity = (
            "MISSING_SIGNATURE"
            if (digest_ok and eff_require_sig and not has_hmac and len(auth_errors) == 1)
            else "INVALID"
        )
    elif signing_key is not None and has_hmac:
        archive_authenticity = "VERIFIED_SIGNED"
    else:
        archive_authenticity = "VERIFIED_DIGEST_ONLY"

    # 2. Four-pillar coverage + Evidence Completeness (independent axis)
    raw_cov = dossier.get("pillar_coverage", {})
    req_set = set(pol["required_pillars"])
    quant_kind, quant_ev = _extract_quantization_evidence(dossier, protocol_dict)

    pillars: dict[str, dict[str, Any]] = {}
    missing_evidence: list[dict[str, Any]] = []
    failing_pillars: list[str] = []
    covered_pillars: list[str] = []
    excluded_pillars: list[str] = []

    for pname in ALL_FOUR_PILLARS:
        info = raw_cov.get(pname, {}) if isinstance(raw_cov, Mapping) else {}
        status = str(info.get("status", "NOT_RUN")).upper()
        if status not in ("PASS", "FAIL", "NOT_RUN"):
            status = "FAIL"
        is_req = pname in req_set
        entry: dict[str, Any] = {
            "label": PILLAR_LABELS[pname],
            "status": status,
            "required": is_req,
            "nist_ai_100_2": info.get("nist_ai_100_2"),
            "eu_ai_act": info.get("eu_ai_act", []),
        }
        if pname == "deployment_quantization_shift":
            entry["quantization_kind"] = quant_kind if status != "NOT_RUN" else "not_run"
            entry["quantization_evidence"] = quant_ev if status != "NOT_RUN" else None
        if pname == "privacy_mia_and_extraction" and isinstance(info.get("assessments"), Mapping):
            entry["assessments"] = dict(info["assessments"])
        pillars[pname] = entry

        if is_req:
            if status == "NOT_RUN":
                missing_evidence.append(
                    {
                        "pillar": pname,
                        "label": PILLAR_LABELS[pname],
                        "reason": f"Required pillar '{pname}' was NOT_RUN.",
                        "next_step": PILLAR_NEXT_STEPS[pname],
                    }
                )
            else:
                covered_pillars.append(pname)
        else:
            excluded_pillars.append(pname)

        if status == "FAIL":
            failing_pillars.append(pname)

    if (
        pol["require_real_quantization"]
        and "deployment_quantization_shift" in req_set
        and pillars["deployment_quantization_shift"]["status"] != "NOT_RUN"
    ):
        real_q_ok, real_q_msg = _has_verified_real_quantization(quant_kind, quant_ev)
        if not real_q_ok:
            missing_evidence.append(
                {
                    "pillar": "deployment_quantization_shift",
                    "label": PILLAR_LABELS["deployment_quantization_shift"],
                    "reason": f"Policy requires a real quantized artifact: {real_q_msg}",
                    "next_step": (
                        "Supply a real quantized artifact (e.g. ONNX QDQ/INT8 or PyTorch qint8/FP16) "
                        "to `audit_quantization_shift()`."
                    ),
                }
            )

    intake_obj: Mapping[str, Any] | None = None
    if intake is not None:
        if isinstance(intake, Mapping):
            intake_obj = intake
        else:
            p_in = Path(intake).resolve()
            if p_in.is_dir():
                p_in = p_in / "intake.json"
            if not p_in.is_file():
                raise FileNotFoundError(f"Intake receipt not found: {p_in}")
            loaded_in = json.loads(p_in.read_text(encoding="utf-8"))
            if not isinstance(loaded_in, Mapping):
                raise TypeError(f"intake.json must be a JSON object: {p_in}")
            intake_obj = loaded_in
    elif source_dir is not None and (source_dir / "intake.json").is_file():
        loaded_in = json.loads((source_dir / "intake.json").read_text(encoding="utf-8"))
        if isinstance(loaded_in, Mapping):
            intake_obj = loaded_in

    asset_identity_binding: dict[str, Any] | None = None
    asset_identity_errors: list[str] = []
    if intake_obj is not None:
        id_ok, id_errs, id_bind = verify_asset_identity_binding(
            intake_obj, protocol_dict, dossier, require_file_identity=eff_require_file_id
        )
        asset_identity_binding = id_bind
        asset_identity_errors.extend(id_errs)
        if not id_ok:
            for err in id_errs:
                missing_evidence.append(
                    {
                        "pillar": "asset_identity",
                        "label": "Customer Asset Identity Binding",
                        "reason": err,
                        "next_step": (
                            "Re-run `wannado-adv intake` and `verify_robustness_gate()` on the exact same "
                            "model file, ordered evaluation samples, and preprocessing configuration."
                        ),
                    }
                )
    elif eff_require_identity:
        binding = protocol_dict.get("asset_identity_binding") if isinstance(protocol_dict, Mapping) else None
        run_bound_meta = (
            protocol_dict.get("model_identity_bound_at")
            or _as_map(protocol_dict.get("model_fingerprint")).get("identity_bound_at")
            or _as_map(dossier.get("model_fingerprint")).get("identity_bound_at")
            if isinstance(protocol_dict, Mapping)
            else _as_map(dossier.get("model_fingerprint")).get("identity_bound_at")
        )
        bind_ok_existing = (
            isinstance(binding, Mapping)
            and binding.get("verified") is True
            and (
                not eff_require_file_id
                or (
                    binding.get("model_identity_level") == "file_bytes_verified"
                    and run_bound_meta == "model_load"
                )
            )
        )
        if bind_ok_existing and isinstance(binding, Mapping):
            asset_identity_binding = dict(binding)
        else:
            missing_evidence.append(
                {
                    "pillar": "asset_identity",
                    "label": "Customer Asset Identity Binding",
                    "reason": (
                        "Policy requires verified customer file identity binding (file_bytes_verified)."
                        if eff_require_file_id
                        else "Policy requires verified customer asset identity binding (intake.json <-> protocol.json)."
                    ),
                    "next_step": (
                        "Run `wannado-adv intake` on the exact model file and pass `--intake intake.json` "
                        "to `wannado-adv review` / `receipt pack`."
                    ),
                }
            )

    # 3. Model Risk & Policy Enforcement (every accepted policy field actively enforced!)
    risk_reasons: list[str] = []
    threshold_failures: list[str] = []
    policy_violations: list[str] = []
    enforced_policy_fields: list[str] = [
        "required_pillars",
        "require_real_quantization",
        "require_signature",
        "require_asset_identity",
        "allow_warnings",
    ]

    evasion_summary = dossier.get("evasion_summary", {}) if isinstance(dossier.get("evasion_summary"), Mapping) else {}
    thresholds = pol["thresholds"]

    clean_acc = _finite_float(evasion_summary.get("clean_acc"))
    robust_acc = _finite_float(evasion_summary.get("worst_case_robust_acc"))
    drift = _finite_float(evasion_summary.get("worst_case_output_l2_drift"))

    if "min_clean_acc" in thresholds:
        enforced_policy_fields.append("thresholds.min_clean_acc")
        thr = thresholds["min_clean_acc"]
        if clean_acc is None:
            threshold_failures.append(f"threshold:missing_clean_acc (required >= {thr:.4f})")
        elif clean_acc < thr - 1e-12:
            threshold_failures.append(f"threshold:clean_acc {clean_acc:.4f} < {thr:.4f}")

    if "min_robust_acc" in thresholds:
        enforced_policy_fields.append("thresholds.min_robust_acc")
        thr = thresholds["min_robust_acc"]
        if robust_acc is None:
            threshold_failures.append(f"threshold:missing_worst_case_robust_acc (required >= {thr:.4f})")
        elif robust_acc < thr - 1e-12:
            threshold_failures.append(f"threshold:worst_case_robust_acc {robust_acc:.4f} < {thr:.4f}")

    if "max_output_drift" in thresholds:
        enforced_policy_fields.append("thresholds.max_output_drift")
        thr = thresholds["max_output_drift"]
        if drift is None:
            threshold_failures.append(f"threshold:missing_output_l2_drift (required <= {thr:.4f})")
        elif drift > thr + 1e-12:
            threshold_failures.append(f"threshold:output_l2_drift {drift:.4f} > {thr:.4f}")

    quant_summary = dossier.get("quantization_summary")
    if "max_quant_robust_drop" in thresholds:
        enforced_policy_fields.append("thresholds.max_quant_robust_drop")
        thr = thresholds["max_quant_robust_drop"]
        q_drop = _finite_float(quant_summary.get("robustness_drop_pp")) if isinstance(quant_summary, Mapping) else None
        if q_drop is None:
            threshold_failures.append(f"threshold:missing_quant_robustness_drop (required <= {thr:.4f})")
        elif q_drop > thr + 1e-12:
            threshold_failures.append(f"threshold:quant_robustness_drop {q_drop:.4f} > {thr:.4f}")

    # Enforce policy regression thresholds against regression_diff deltas (including missing measurement -> HOLD!)
    reg_diff = dossier.get("regression_diff")
    regression_summary: dict[str, Any] | None = None
    reg_deltas: dict[str, Any] = {}
    if isinstance(reg_diff, Mapping):
        reg_passed = bool(reg_diff.get("passed", False))
        reg_deltas = dict(reg_diff.get("deltas", {}))
        regression_summary = {
            "passed": reg_passed,
            "deltas": reg_deltas,
            "regressions": list(reg_diff.get("regressions", [])),
        }
        if not reg_passed:
            risk_reasons.append("Baseline regression gate failed: " + "; ".join(regression_summary["regressions"]))

    for thr_key, delta_key, is_upper in (
        ("max_robust_regression", "worst_case_robust_acc_delta", False),
        ("max_clean_regression", "clean_acc_delta", False),
        ("max_drift_increase", "output_l2_drift_delta", True),
    ):
        if thr_key not in thresholds:
            continue
        enforced_policy_fields.append(f"thresholds.{thr_key}")
        tol = abs(thresholds[thr_key])
        d_val = _finite_float(reg_deltas.get(delta_key)) if isinstance(reg_diff, Mapping) else None
        if d_val is None:
            threshold_failures.append(f"threshold:missing_regression_measurement:{delta_key} (policy {thr_key}={tol:.4f})")
        elif is_upper:
            if d_val > tol + 1e-12:
                threshold_failures.append(f"threshold:{thr_key} violated: {delta_key}={d_val:+.4f} > +{tol:.4f}")
        elif d_val < -tol - 1e-12:
            threshold_failures.append(f"threshold:{thr_key} violated: {delta_key}={d_val:+.4f} < -{tol:.4f}")

    all_findings = [f for f in dossier.get("findings", []) if isinstance(f, Mapping)]
    blocking_findings = [f for f in all_findings if f.get("severity") == "error"]
    warning_findings = [f for f in all_findings if f.get("severity") == "warning"]

    if not pol["allow_warnings"] and warning_findings:
        msg = (
            f"policy:warnings_disallowed ({len(warning_findings)} warning(s) present while allow_warnings=false: "
            + "; ".join(str(w.get("message", w.get("rule_id"))) for w in warning_findings)
            + ")"
        )
        policy_violations.append(msg)

    for pname in failing_pillars:
        risk_reasons.append(f"Pillar '{pname}' status is FAIL.")
    risk_reasons.extend(threshold_failures)
    risk_reasons.extend(policy_violations)
    if not failing_pillars and not threshold_failures and not policy_violations and blocking_findings:
        for bf in blocking_findings:
            risk_reasons.append(str(bf.get("message", bf.get("rule_id"))))

    if not risk_reasons and not dossier.get("overall_passed", False):
        risk_reasons.append("Archived conformity dossier recorded overall_passed=False.")

    model_risk = "PASS" if not risk_reasons else "FAIL"
    evidence_completeness = "COMPLETE" if not missing_evidence else "INCOMPLETE"

    # 4. Overall Admission Decision & Scope
    auth_ok = archive_authenticity in ("VERIFIED_SIGNED", "VERIFIED_DIGEST_ONLY")
    admitted = model_risk == "PASS" and evidence_completeness == "COMPLETE" and auth_ok
    admission_decision = "PASS" if admitted else "HOLD"
    if len(pol["required_pillars"]) == len(ALL_FOUR_PILLARS):
        decision_scope = "full_four_pillar" if evidence_completeness == "COMPLETE" else "incomplete_four_pillar"
    else:
        decision_scope = "scoped_subset" if evidence_completeness == "COMPLETE" else "incomplete_scoped_subset"

    primary_reasons: list[str] = []
    if not auth_ok:
        primary_reasons.extend(f"Archive authenticity ({archive_authenticity}): {e}" for e in auth_errors)
    if missing_evidence:
        primary_reasons.extend(m["reason"] for m in missing_evidence)
    primary_reasons.extend(risk_reasons)
    if not primary_reasons:
        if decision_scope == "scoped_subset":
            primary_reasons.append(
                "Scoped release policy satisfied for: "
                + ", ".join(pol["required_pillars"])
                + f" ({len(excluded_pillars)} pillar(s) excluded by policy)."
            )
        else:
            primary_reasons.append("All four security pillars executed and passed policy thresholds.")

    next_steps: list[str] = []
    if not auth_ok:
        next_steps.append("Obtain an untampered conformity dossier and verify with the trusted signing key.")
    for m in missing_evidence:
        next_steps.append(m["next_step"])
    for pname in failing_pillars:
        next_steps.append(f"Remediate blocking findings in '{pname}' and re-run verification under the same protocol.")
    for tf in threshold_failures:
        next_steps.append(f"Satisfy policy threshold: {tf}.")
    for pv in policy_violations:
        next_steps.append(f"Resolve policy violation: {pv}.")
    if admitted and decision_scope == "scoped_subset":
        next_steps.append(
            "Note: This PASS is restricted to policy-declared pillars; run remaining pillars before general release."
        )
    elif admitted:
        next_steps.append("Archive is ready for signed receipt packaging (`wannado-adv receipt pack`).")

    decision: dict[str, Any] = {
        "schema_version": "1.1.0",
        "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_name": dossier.get("target_name", "unknown"),
        "admission_decision": admission_decision,
        "decision_scope": decision_scope,
        "primary_reason": primary_reasons[0],
        "primary_reasons": primary_reasons,
        "axes": {
            "model_risk": model_risk,
            "evidence_completeness": evidence_completeness,
            "archive_authenticity": archive_authenticity,
        },
        "policy": pol,
        "enforced_policy_fields": enforced_policy_fields,
        "pillars": pillars,
        "covered_pillars": covered_pillars,
        "excluded_pillars": excluded_pillars,
        "missing_evidence": missing_evidence,
        "quantization_kind": quant_kind,
        "quantization_evidence": quant_ev,
        "evasion_metrics": {
            "clean_acc": clean_acc,
            "worst_case_robust_acc": robust_acc,
            "worst_case_output_l2_drift": drift,
            "strongest_attack_id": evasion_summary.get("strongest_attack_id"),
        },
        "regression_diff": regression_summary,
        "threshold_failures": threshold_failures,
        "policy_violations": policy_violations,
        "authenticity_errors": auth_errors,
        "blocking_findings_count": len(blocking_findings),
        "blocking_findings": blocking_findings,
        "warning_findings_count": len(warning_findings),
        "warning_findings": warning_findings,
        "dossier_sha256": dossier.get("dossier_sha256"),
        "dossier_signed": has_hmac,
        "model_fingerprint": dossier.get("model_fingerprint"),
        "dataset_fingerprint": dossier.get("dataset_fingerprint"),
        "asset_identity_binding": asset_identity_binding,
        "asset_identity_errors": asset_identity_errors,
        "next_steps": next_steps,
    }

    target_out = Path(out_dir).resolve() if out_dir is not None else source_dir
    if target_out is not None and out_dir is not None:
        target_out.mkdir(parents=True, exist_ok=True)
        dec_path = target_out / "decision.json"
        html_path = target_out / "review.html"
        dec_path.write_text(json.dumps(decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        html_path.write_text(
            render_review_html(decision, dossier=dossier, protocol=protocol_dict),
            encoding="utf-8",
        )
        decision["saved_files"] = {"decision_json": str(dec_path), "review_html": str(html_path)}

    return decision


def format_review_terminal(decision: Mapping[str, Any]) -> str:
    """Render first-screen compliance review output consistent with decision.json and review.html."""
    axes = decision["axes"]
    lines = [
        "======================================================================",
        (
            f"[wannado-adv review] ADMISSION: {decision['admission_decision']} "
            f"(scope={decision['decision_scope']})"
        ),
        f"  Target               : {decision['target_name']}",
        (
            f"  Policy               : {decision['policy']['policy_name']} "
            f"(allow_warnings={decision['policy'].get('allow_warnings')}, "
            f"require_real_quant={decision['policy'].get('require_real_quantization')})"
        ),
        f"  Primary Reason       : {decision['primary_reason']}",
        f"  1) Model Risk        : {axes['model_risk']}",
        f"  2) Evidence Complete : {axes['evidence_completeness']}",
        f"  3) Archive Integrity : {axes['archive_authenticity']}",
        "----------------------------------------------------------------------",
        "  Four-Pillar Status:",
    ]
    for pname in ALL_FOUR_PILLARS:
        p = decision["pillars"][pname]
        req_lbl = "required" if p["required"] else "excluded_by_policy"
        extra = ""
        if pname == "deployment_quantization_shift":
            qev = p.get("quantization_evidence") or {}
            qsha = str(qev.get("artifact_sha256") or "-")[:12]
            qops = list(qev.get("active_quantization_ops") or qev.get("quantization_ops_detected") or [])
            qwts = [
                f"{w.get('name')}:{w.get('dtype')}"
                for w in (qev.get("active_low_precision_weights") or [])[:4]
                if isinstance(w, Mapping)
            ]
            op_txt = ",".join(qops[:4]) if qops else "none"
            wt_txt = f" | weights={','.join(qwts)}" if qwts else ""
            out_nm = qev.get("evaluated_output_name")
            out_txt = f" | output={out_nm}" if out_nm else ""
            extra = (
                f" | quant_kind={p.get('quantization_kind', 'not_run')} | "
                f"artifact={qsha}{out_txt} | active_ops={op_txt}{wt_txt}"
            )
        lines.append(f"    - {pname:<30s}: {p['status']:<7s} ({req_lbl}{extra})")

    em = decision.get("evasion_metrics", {})
    if em.get("clean_acc") is not None or em.get("worst_case_robust_acc") is not None:
        lines.append(
            f"  Evasion Metrics      : clean_acc={em.get('clean_acc')}, "
            f"worst_case_robust_acc={em.get('worst_case_robust_acc')}, "
            f"strongest={em.get('strongest_attack_id')}"
        )
    reg = decision.get("regression_diff")
    if isinstance(reg, Mapping):
        deltas = reg.get("deltas", {})
        delta_txt = ", ".join(
            f"{k}={v:+.4f}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in deltas.items()
        )
        lines.append(
            f"  Regression Diff      : {'PASS' if reg.get('passed') else 'FAIL'}"
            + (f" ({delta_txt})" if delta_txt else "")
        )
    if decision.get("missing_evidence"):
        lines.append("  Missing Evidence:")
        for m in decision["missing_evidence"]:
            lines.append(f"    - [{m['pillar']}] {m['reason']}")
    if decision.get("policy_violations"):
        lines.append("  Policy Violations:")
        for pv in decision["policy_violations"]:
            lines.append(f"    - {pv}")
    if decision.get("blocking_findings"):
        lines.append(f"  Blocking Findings ({len(decision['blocking_findings'])}):")
        for bf in decision["blocking_findings"]:
            lines.append(f"    - [{bf.get('source')}] {bf.get('message')}")
    if decision.get("warning_findings"):
        lines.append(f"  Warnings ({len(decision['warning_findings'])}):")
        for wf in decision["warning_findings"]:
            lines.append(f"    - [{wf.get('source')}] {wf.get('message')}")
    if decision.get("next_steps"):
        lines.append("  Next Steps:")
        for ns in decision["next_steps"]:
            lines.append(f"    - {ns}")
    lines.append("======================================================================")
    return "\n".join(lines)


def render_review_html(
    decision: Mapping[str, Any],
    *,
    dossier: Mapping[str, Any] | None = None,
    protocol: Mapping[str, Any] | None = None,
    receipt_manifest: Mapping[str, Any] | None = None,
) -> str:
    """Render a self-contained offline HTML executive review report (zero external CDN links)."""
    esc = html.escape
    admit = str(decision.get("admission_decision", "HOLD"))
    badge_bg = "#146c43" if admit == "PASS" else "#b02a37"
    axes = decision.get("axes", {})

    pillar_rows: list[str] = []
    for pname in ALL_FOUR_PILLARS:
        p = decision["pillars"][pname]
        st = str(p["status"])
        st_color = "#146c43" if st == "PASS" else ("#b02a37" if st == "FAIL" else "#6c757d")
        req_str = "Required" if p["required"] else "Excluded by policy"
        if pname == "deployment_quantization_shift":
            qev = p.get("quantization_evidence") or {}
            q_note = f"<code>{esc(str(p.get('quantization_kind', 'not_run')))}</code>"
            if qev.get("artifact_sha256"):
                out_str = f"output={esc(str(qev['evaluated_output_name']))} | " if qev.get("evaluated_output_name") else ""
                q_note += (
                    f"<br><small>fmt={esc(str(qev.get('artifact_format')))} | "
                    f"backend={esc(str(qev.get('backend')))} | "
                    f"{out_str}"
                    f"ops={esc(','.join(qev.get('quantization_ops_detected') or ['none']))} | "
                    f"sha256={esc(str(qev.get('artifact_sha256'))[:12])}</small>"
                )
        else:
            q_note = "-"
        pillar_rows.append(
            "<tr>"
            f"<td><code>{esc(pname)}</code><br><small>{esc(str(p['label']))}</small></td>"
            f"<td><strong style='color:{st_color}'>{esc(st)}</strong></td>"
            f"<td>{esc(req_str)}</td>"
            f"<td>{q_note}</td>"
            "</tr>"
        )

    reg_html = ""
    reg = decision.get("regression_diff")
    if isinstance(reg, Mapping):
        deltas = reg.get("deltas", {})
        d_items = "".join(
            f"<li><code>{esc(str(k))}</code>: <strong>{v:+.4f}</strong></li>"
            if isinstance(v, (int, float))
            else f"<li><code>{esc(str(k))}</code>: {esc(str(v))}</li>"
            for k, v in deltas.items()
        )
        r_status = "PASS" if reg.get("passed") else "FAIL"
        reg_html = (
            "<section><h2>Baseline Regression Comparison</h2>"
            f"<p>Status: <strong>{esc(r_status)}</strong></p>"
            f"<ul>{d_items or '<li>No metric deltas recorded.</li>'}</ul></section>"
        )

    missing_items = "".join(
        f"<li><strong>{esc(str(m['pillar']))}</strong>: {esc(str(m['reason']))} "
        f"<em>({esc(str(m['next_step']))})</em></li>"
        for m in decision.get("missing_evidence", [])
    )
    missing_html = (
        f"<section><h2>Missing Required Evidence</h2><ul>{missing_items}</ul></section>"
        if missing_items
        else ""
    )

    pv_items = "".join(f"<li>{esc(str(pv))}</li>" for pv in decision.get("policy_violations", []))
    pv_html = f"<section><h2>Policy Violations</h2><ul>{pv_items}</ul></section>" if pv_items else ""

    finding_items = "".join(
        f"<li><code>{esc(str(f.get('rule_id')))}</code> ({esc(str(f.get('source')))}): "
        f"{esc(str(f.get('message')))}</li>"
        for f in decision.get("blocking_findings", [])
    )
    findings_html = (
        f"<section><h2>Blocking Security Findings ({len(decision.get('blocking_findings', []))})</h2>"
        f"<ul>{finding_items or '<li>Zero blocking findings recorded.</li>'}</ul></section>"
    )

    warn_items = "".join(
        f"<li><code>{esc(str(w.get('rule_id')))}</code> ({esc(str(w.get('source')))}): "
        f"{esc(str(w.get('message')))}</li>"
        for w in decision.get("warning_findings", [])
    )
    warn_html = (
        f"<section><h2>Warnings ({len(decision.get('warning_findings', []))})</h2><ul>{warn_items}</ul></section>"
        if warn_items
        else ""
    )

    next_items = "".join(f"<li>{esc(str(s))}</li>" for s in decision.get("next_steps", []))
    model_fp = decision.get("model_fingerprint") or (dossier.get("model_fingerprint") if dossier else None) or {}
    proto_html = ""
    if isinstance(protocol, Mapping):
        ds_fp = protocol.get("dataset_full_fingerprint") or {}
        proto_html = (
            "<section><h2>Evaluation Protocol Binding</h2><ul>"
            f"<li>Seed: <code>{esc(str(protocol.get('seed')))}</code> | "
            f"Goal: <code>{esc(str(protocol.get('goal')))}</code> | "
            f"Norm/Eps: <code>{esc(str(protocol.get('norm')))}</code> / <code>{esc(str(protocol.get('eps')))}</code></li>"
            f"<li>Samples Evaluated: <code>{esc(str(protocol.get('samples_evaluated')))}</code> | "
            f"Full Dataset SHA-256: <code>{esc(str(ds_fp.get('sha256', '-')))}</code></li>"
            f"<li>Preprocessing SHA-256: <code>{esc(str(protocol.get('preprocessing_sha256', '-')))}</code></li>"
            "</ul></section>"
        )

    manifest_html = ""
    if isinstance(receipt_manifest, Mapping):
        manifest_html = (
            "<section><h2>Portable Receipt Manifest</h2><ul>"
            f"<li>Manifest SHA-256: <code>{esc(str(receipt_manifest.get('manifest_sha256', '-')))}</code></li>"
            f"<li>HMAC Signed: <code>{esc(str(bool(receipt_manifest.get('hmac_sha256'))))}</code></li>"
            "</ul></section>"
        )

    return (
        "<!DOCTYPE html>\n<html lang='en'>\n<head>\n<meta charset='utf-8'>\n"
        f"<title>wannado-adv Release Review — {esc(str(decision.get('target_name')))}</title>\n"
        "<style>"
        "body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;"
        "max-width:960px;margin:2rem auto;padding:0 1.25rem;color:#1f2937;line-height:1.5;}"
        "header{border-bottom:2px solid #e5e7eb;padding-bottom:1rem;margin-bottom:1.5rem;}"
        ".badge{display:inline-block;padding:0.25rem 0.75rem;border-radius:6px;color:#fff;font-weight:700;}"
        ".grid{display:grid;grid-template-columns:repeat(3,1fr);gap:0.75rem;margin:1rem 0;}"
        ".card{background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:0.75rem 1rem;}"
        "table{width:100%;border-collapse:collapse;margin:1rem 0;}"
        "th,td{text-align:left;border:1px solid #cbd5e1;padding:0.5rem 0.75rem;vertical-align:top;}"
        "th{background:#f1f5f9;} code{background:#f1f5f9;padding:0.1rem 0.3rem;border-radius:4px;font-size:0.9em;}"
        "</style>\n</head>\n<body>\n"
        "<header>"
        f"<span class='badge' style='background:{badge_bg}'>ADMISSION: {esc(admit)}</span> "
        f"<span>Scope: <code>{esc(str(decision.get('decision_scope')))}</code></span>"
        f"<h1>{esc(str(decision.get('target_name')))}</h1>"
        f"<p><strong>Primary Reason:</strong> {esc(str(decision.get('primary_reason')))}</p>"
        f"<p>Policy: <code>{esc(str(decision.get('policy', {}).get('policy_name')))}</code> | "
        f"Dossier SHA-256: <code>{esc(str(decision.get('dossier_sha256', '-')))}</code> | "
        f"Model Fingerprint: <code>{esc(str(model_fp.get('sha256', '-'))[:24])}</code></p>"
        "</header>\n"
        "<div class='grid'>"
        f"<div class='card'><div>Model Risk</div><strong>{esc(str(axes.get('model_risk')))}</strong></div>"
        f"<div class='card'><div>Evidence Completeness</div><strong>{esc(str(axes.get('evidence_completeness')))}</strong></div>"
        f"<div class='card'><div>Archive Authenticity</div><strong>{esc(str(axes.get('archive_authenticity')))}</strong></div>"
        "</div>\n"
        "<section><h2>Four-Pillar Security Matrix</h2>"
        "<table><thead><tr><th>Pillar</th><th>Status</th><th>Policy Scope</th><th>Quantization Evidence</th></tr></thead>"
        f"<tbody>{''.join(pillar_rows)}</tbody></table></section>\n"
        f"{reg_html}\n{missing_html}\n{pv_html}\n{findings_html}\n{warn_html}\n{proto_html}\n{manifest_html}\n"
        f"<section><h2>Next Steps</h2><ul>{next_items}</ul></section>\n"
        "</body>\n</html>\n"
    )


__all__ = [
    "ALL_FOUR_PILLARS",
    "PILLAR_LABELS",
    "format_review_terminal",
    "load_release_policy",
    "render_review_html",
    "review_evidence",
]
