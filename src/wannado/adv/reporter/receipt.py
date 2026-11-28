"""Portable offline signed receipt packs & protocol-bound comparison (`wannado-adv receipt`).

Bundles every reviewable artifact (``review.html``, ``decision.json``, ``protocol.json``,
``conformity_dossier.json``, ``verification_report.sarif``, ``paper_table.tex``,
``references.bib``, and optional ``intake.json``) with a relative-path SHA-256 / HMAC
``receipt_manifest.json``. Enforces:
  - Strict asset/run identity binding (`intake.json` <-> `protocol.json` <-> `conformity_dossier.json`)
  - Clean separation of sender claims vs recipient-authenticated verdicts (`UNTRUSTED` on bad sig/tamper,
    explicit digest-only disclaimer when unsigned)
  - Three independent comparison outcomes: ``comparable``, ``regression_passed``, and
    ``formal_improvement_claim`` (plus per-pillar comparability across pillar-specific datasets & policies)
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import shutil
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from wannado.adv.reporter.conformity import (
    compare_verdicts,
    normalize_improvement_criteria,
    verify_dossier_integrity,
)
from wannado.adv.reporter.review import (
    ALL_FOUR_PILLARS,
    load_release_policy,
    render_review_html,
    review_evidence,
    verify_asset_identity_binding,
)


def _as_map(val: Any) -> Mapping[str, Any]:
    return val if isinstance(val, Mapping) else {}

REQUIRED_PACK_FILES: tuple[str, ...] = (
    "review.html",
    "decision.json",
    "protocol.json",
    "conformity_dossier.json",
    "verification_report.sarif",
    "paper_table.tex",
    "references.bib",
)

MANIFEST_NAME = "receipt_manifest.json"

_REQUIRED_PROTOCOL_KEYS: tuple[str, ...] = (
    "schema_version",
    "seed",
    "goal",
    "norm",
    "eps",
    "dataset_full_fingerprint",
    "preprocessing_sha256",
    "thresholds",
    "required_pillars",
    "executed_pillars",
    "model_fingerprint",
)


def _canonical_json(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_sarif(run_dir: Path) -> Path | None:
    for name in ("verification_report.sarif", "verification_report.sarif.json"):
        p = run_dir / name
        if p.is_file():
            return p
    for p in sorted(run_dir.glob("*.sarif*")):
        if p.is_file():
            return p
    return None


def _ensure_safe_relative_name(rel_path: str) -> str:
    p = Path(rel_path)
    if p.is_absolute() or ".." in p.parts or rel_path.strip() == "":
        raise ValueError(f"Manifest contains unsafe path: {rel_path!r}")
    return p.as_posix()


def _extract_verified_pre_measurement_criteria(
    dossier: Mapping[str, Any],
    proto: Mapping[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[str]]:
    """Verify pre-measurement improvement criteria sealed identically in dossier and protocol."""
    d_raw = dossier.get("pre_measurement_criteria")
    p_raw = proto.get("pre_measurement_improvement_criteria")
    if d_raw is None and p_raw is None:
        return None, None, []
    if not isinstance(d_raw, Mapping) or not isinstance(p_raw, Mapping):
        return (
            None,
            None,
            [
                (
                    "pre_measurement_criteria_mismatch: pre_measurement_improvement_criteria must be "
                    "identically sealed in both conformity_dossier.json and protocol.json."
                )
            ],
        )

    errors: list[str] = []
    if d_raw.get("binding_stage") != "pre_measurement" or p_raw.get("binding_stage") != "pre_measurement":
        errors.append("pre_measurement_criteria_invalid: binding_stage must equal 'pre_measurement'.")

    d_crit_raw = d_raw.get("criteria")
    p_crit_raw = p_raw.get("criteria")
    if not isinstance(d_crit_raw, Mapping) or not isinstance(p_crit_raw, Mapping):
        errors.append("pre_measurement_criteria_invalid: missing criteria object.")
        return None, None, errors

    try:
        d_norm = normalize_improvement_criteria(d_crit_raw)
        p_norm = normalize_improvement_criteria(p_crit_raw)
    except (TypeError, ValueError) as exc:
        errors.append(f"pre_measurement_criteria_invalid: {exc}")
        return None, None, errors

    if d_norm != p_norm:
        errors.append("pre_measurement_criteria_mismatch: dossier criteria differ from protocol criteria.")

    expected_sha = hashlib.sha256(_canonical_json(d_norm)).hexdigest()
    d_sha = d_raw.get("criteria_sha256")
    p_sha = p_raw.get("criteria_sha256")
    top_sha = proto.get("improvement_criteria_sha256")
    if d_sha != expected_sha or p_sha != expected_sha:
        errors.append(
            f"pre_measurement_criteria_sha256_mismatch: expected {expected_sha}, "
            f"dossier={d_sha!r}, protocol={p_sha!r}."
        )
    if top_sha is not None and top_sha != expected_sha:
        errors.append(
            f"pre_measurement_criteria_sha256_mismatch: protocol improvement_criteria_sha256 "
            f"({top_sha!r}) != expected ({expected_sha})."
        )

    d_ts = d_raw.get("bound_before_measurement_at_utc")
    p_ts = p_raw.get("bound_before_measurement_at_utc")
    if d_ts != p_ts:
        errors.append("pre_measurement_criteria_mismatch: binding timestamp differs between dossier and protocol.")
    gen_ts = dossier.get("generated_at_utc")
    if isinstance(d_ts, str) and isinstance(gen_ts, str):
        try:
            if datetime.fromisoformat(d_ts) > datetime.fromisoformat(gen_ts):
                errors.append(
                    "pre_measurement_criteria_invalid: bound_before_measurement_at_utc is after "
                    "dossier generated_at_utc."
                )
        except ValueError:
            errors.append("pre_measurement_criteria_invalid: unparseable ISO-8601 timestamp.")

    if errors:
        return None, None, errors
    return d_norm, dict(d_raw), []


def _validate_protocol_schema(proto: Any, dossier_sha: str | None = None) -> list[str]:
    errors: list[str] = []
    if not isinstance(proto, Mapping):
        return ["protocol.json must be a JSON object."]
    for key in _REQUIRED_PROTOCOL_KEYS:
        if key not in proto:
            errors.append(f"protocol.json missing required field '{key}'.")
    ds_fp = proto.get("dataset_full_fingerprint")
    if not isinstance(ds_fp, Mapping) or not ds_fp.get("sha256") or ds_fp.get("all_evaluated_samples") is not True:
        errors.append("protocol.json dataset_full_fingerprint must hash all evaluated samples.")
    if not isinstance(proto.get("thresholds"), Mapping):
        errors.append("protocol.json thresholds must be an object.")
    if not isinstance(proto.get("required_pillars"), list) or not proto.get("required_pillars"):
        errors.append("protocol.json required_pillars must be a non-empty list.")
    if not isinstance(proto.get("executed_pillars"), list) or not proto.get("executed_pillars"):
        errors.append("protocol.json executed_pillars must be a non-empty list.")
    p_dsha = proto.get("dossier_sha256")
    if dossier_sha and p_dsha is not None and p_dsha != dossier_sha:
        errors.append(
            f"run_protocol_mismatch: protocol.json dossier_sha256 ({p_dsha}) != conformity_dossier.json ({dossier_sha})."
        )
    return errors


def _identity_coverage_from_level(model_identity_level: str | None, *, has_protocol: bool) -> str:
    if model_identity_level == "file_bytes_verified":
        return "asset_file_and_protocol_consistent"
    if model_identity_level == "legacy_file_sha_not_load_bound":
        return "legacy_file_sha_and_protocol_consistent"
    if model_identity_level == "degraded_unverified_external_data":
        return "degraded_external_data_unverified"
    if model_identity_level == "state_dict_only_in_memory":
        return "state_dict_only_and_protocol_consistent"
    if model_identity_level == "legacy_state_dict_only":
        return "legacy_state_dict_only_and_protocol_consistent"
    return "protocol_bound_no_intake" if has_protocol else "unverified"


def build_receipt_pack(
    run_dir: str | Path,
    out_dir: str | Path,
    *,
    policy: Mapping[str, Any] | str | Path | None = None,
    protocol: Mapping[str, Any] | str | Path | None = None,
    signing_key: str | bytes | None = None,
    intake_path: str | Path | None = None,
    require_asset_identity: bool = False,
    require_file_identity: bool = False,
) -> dict[str, Any]:
    """Assemble a self-contained portable signed receipt pack with strict run & asset identity binding."""
    src = Path(run_dir).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Run directory not found: {src}")

    dst = Path(out_dir).resolve()
    if dst.exists():
        raise FileExistsError(f"Receipt output directory already exists (choose a new path): {dst}")

    dossier_src = src / "conformity_dossier.json"
    if not dossier_src.is_file():
        raise FileNotFoundError(f"Missing conformity_dossier.json in {src}")
    sarif_src = _find_sarif(src)
    if sarif_src is None:
        raise FileNotFoundError(f"Missing SARIF report (.sarif / .sarif.json) in {src}")
    tex_src = src / "paper_table.tex"
    bib_src = src / "references.bib"
    if not tex_src.is_file():
        raise FileNotFoundError(f"Missing paper_table.tex in {src}")
    if not bib_src.is_file():
        raise FileNotFoundError(f"Missing references.bib in {src}")

    dossier_obj = json.loads(dossier_src.read_text(encoding="utf-8"))
    d_key = signing_key if dossier_obj.get("hmac_sha256") else None
    d_ok, d_errs = verify_dossier_integrity(dossier_obj, signing_key=d_key)
    if not d_ok:
        raise ValueError("Cannot package a corrupt conformity dossier: " + "; ".join(d_errs))

    pol = load_release_policy(policy)
    eff_require_file_id = bool(require_file_identity or pol.get("require_file_identity", False))
    eff_require_identity = bool(require_asset_identity or pol.get("require_asset_identity", False) or eff_require_file_id)

    # Load run's own protocol.json; refuse conflicting external override
    run_proto_path = src / "protocol.json"
    proto_obj: dict[str, Any]
    if run_proto_path.is_file():
        run_proto = json.loads(run_proto_path.read_text(encoding="utf-8"))
        if protocol is not None:
            supplied = (
                json.loads(Path(protocol).resolve().read_text(encoding="utf-8"))
                if isinstance(protocol, (str, Path))
                else dict(protocol)
            )
            for k in ("seed", "goal", "norm", "eps", "preprocessing_sha256", "dataset_full_fingerprint"):
                if k in supplied and supplied[k] != run_proto.get(k):
                    raise ValueError(
                        f"run_protocol_mismatch: Supplied protocol overrides run's recorded '{k}'."
                    )
            if supplied.get("dossier_sha256") and supplied["dossier_sha256"] != dossier_obj.get("dossier_sha256"):
                raise ValueError("run_protocol_mismatch: Supplied protocol dossier_sha256 does not match run dossier.")
        proto_obj = dict(run_proto)
    elif protocol is not None:
        proto_obj = (
            json.loads(Path(protocol).resolve().read_text(encoding="utf-8"))
            if isinstance(protocol, (str, Path))
            else dict(protocol)
        )
    else:
        raise FileNotFoundError(
            f"Missing protocol.json in {src}. Run `wannado-adv verify` (v1.3+) or supply --protocol."
        )

    proto_errs = _validate_protocol_schema(proto_obj, dossier_sha=dossier_obj.get("dossier_sha256"))
    if proto_errs:
        raise ValueError("Invalid protocol.json: " + "; ".join(proto_errs))
    _, pre_crit_binding, pre_crit_errs = _extract_verified_pre_measurement_criteria(dossier_obj, proto_obj)
    if pre_crit_errs:
        raise ValueError("Invalid pre-measurement criteria binding: " + "; ".join(pre_crit_errs))

    proto_bound = dict(proto_obj)
    proto_bound["dossier_sha256"] = dossier_obj.get("dossier_sha256")
    proto_bound["required_pillars"] = sorted(pol["required_pillars"])
    proto_bound["release_policy"] = pol
    proto_bound["release_policy_sha256"] = pol["policy_sha256"]
    # Strictly preserve pre-measurement binding from the native run; pack-time policy is tracked separately!
    proto_bound["pre_measurement_improvement_criteria"] = pre_crit_binding
    proto_bound["improvement_criteria_sha256"] = (
        pre_crit_binding["criteria_sha256"] if pre_crit_binding is not None else None
    )
    proto_bound["pack_time_improvement_criteria"] = pol.get("improvement_criteria")
    if pol.get("thresholds"):
        merged_thr = dict(proto_bound.get("thresholds", {}))
        merged_thr.update(pol["thresholds"])
        proto_bound["thresholds"] = merged_thr
    if "model_fingerprint" not in proto_bound or proto_bound["model_fingerprint"] is None:
        proto_bound["model_fingerprint"] = dossier_obj.get("model_fingerprint")

    # Strict intake <-> protocol <-> dossier identity binding
    intake_src: Path | None = None
    asset_binding: dict[str, Any] | None = None
    if intake_path is not None:
        intake_src = Path(intake_path).resolve()
        if not intake_src.is_file():
            raise FileNotFoundError(f"Intake file not found: {intake_src}")
        intake_obj = json.loads(intake_src.read_text(encoding="utf-8"))
        if not isinstance(intake_obj, Mapping):
            raise TypeError("intake.json must be a JSON object.")
        bind_ok, bind_errs, binding = verify_asset_identity_binding(
            intake_obj, proto_bound, dossier_obj, require_file_identity=eff_require_file_id
        )
        if not bind_ok:
            raise ValueError("Asset identity verification failed: " + "; ".join(bind_errs))
        binding["intake_sha256"] = _sha256_file(intake_src)
        asset_binding = binding
        proto_bound["asset_identity_binding"] = binding
    elif eff_require_identity:
        raise ValueError(
            "require_asset_identity_missing_intake: Release policy requires verified customer asset "
            "identity; pass --intake intake.json."
        )

    # Evaluate release decision against the bound protocol & policy (including asset_identity_binding!)
    decision = review_evidence(
        {"dossier": dossier_obj, "protocol": proto_bound},
        policy=pol,
        signing_key=d_key,
        require_signature=False,
        require_asset_identity=eff_require_identity,
        require_file_identity=eff_require_file_id,
    )

    dst.mkdir(parents=True, exist_ok=False)
    try:
        shutil.copyfile(dossier_src, dst / "conformity_dossier.json")
        shutil.copyfile(sarif_src, dst / "verification_report.sarif")
        shutil.copyfile(tex_src, dst / "paper_table.tex")
        shutil.copyfile(bib_src, dst / "references.bib")
        (dst / "protocol.json").write_text(
            json.dumps(proto_bound, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        portable_decision = {k: v for k, v in decision.items() if k != "saved_files"}
        (dst / "decision.json").write_text(
            json.dumps(portable_decision, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        included_names = list(REQUIRED_PACK_FILES)
        if intake_src is not None:
            shutil.copyfile(intake_src, dst / "intake.json")
            included_names.append("intake.json")

        (dst / "review.html").write_text(
            render_review_html(portable_decision, dossier=dossier_obj, protocol=proto_bound),
            encoding="utf-8",
        )

        files_map: dict[str, dict[str, Any]] = {}
        for rel in sorted(included_names):
            fp = dst / rel
            files_map[rel] = {
                "sha256": _sha256_file(fp),
                "bytes": int(fp.stat().st_size),
            }

        model_id_level = asset_binding.get("model_identity_level") if asset_binding is not None else None
        runtime_bound_at = (
            asset_binding.get("runtime_identity_bound_at")
            if asset_binding is not None
            else _as_map(proto_bound.get("model_fingerprint")).get("identity_bound_at")
        )
        identity_coverage = _identity_coverage_from_level(model_id_level, has_protocol=True)
        unsigned_manifest: dict[str, Any] = {
            "schema_version": "1.2.0",
            "packaged_at_utc": datetime.now(timezone.utc).isoformat(),
            "target_name": dossier_obj.get("target_name", "unknown"),
            "dossier_sha256": dossier_obj.get("dossier_sha256"),
            "policy_sha256": pol["policy_sha256"],
            "identity_coverage": identity_coverage,
            "model_identity_level": model_id_level,
            "runtime_identity_bound_at": runtime_bound_at,
            "asset_identity_bound": asset_binding is not None,
            "admission_decision": portable_decision["admission_decision"],
            "decision_scope": portable_decision["decision_scope"],
            "files": files_map,
        }
        canon = _canonical_json(unsigned_manifest)
        manifest_sha = hashlib.sha256(canon).hexdigest()
        hmac_hex: str | None = None
        if signing_key is not None:
            key_b = signing_key.encode("utf-8") if isinstance(signing_key, str) else bytes(signing_key)
            hmac_hex = hmac.new(key_b, canon, hashlib.sha256).hexdigest()

        manifest = {
            **unsigned_manifest,
            "manifest_sha256": manifest_sha,
            "hmac_sha256": hmac_hex,
        }
        (dst / MANIFEST_NAME).write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except Exception:
        shutil.rmtree(dst, ignore_errors=True)
        raise

    return {
        "pack_dir": str(dst),
        "manifest_sha256": manifest_sha,
        "signed": hmac_hex is not None,
        "identity_coverage": identity_coverage,
        "admission_decision": portable_decision["admission_decision"],
        "decision_scope": portable_decision["decision_scope"],
        "files": sorted([*included_names, MANIFEST_NAME]),
    }


def _collect_pack_files(pack_dir: Path) -> tuple[list[str], list[str]]:
    rel_files: list[str] = []
    errors: list[str] = []
    for p in sorted(pack_dir.rglob("*")):
        if p.is_symlink():
            errors.append(f"Symlink entry forbidden inside receipt pack: {p.name}")
            continue
        if p.is_dir():
            continue
        rel = p.relative_to(pack_dir).as_posix()
        rel_files.append(rel)
    return rel_files, errors


def verify_receipt(
    pack_dir: str | Path,
    *,
    signing_key: str | bytes | None = None,
    require_signature: bool = False,
    require_asset_identity: bool = False,
    require_file_identity: bool = False,
) -> dict[str, Any]:
    """Verify every delivered file, HMAC signature, protocol schema, and asset identity binding offline."""
    root = Path(pack_dir).resolve()
    errors: list[str] = []

    if root.is_symlink() or not root.is_dir():
        return {
            "valid": False,
            "receipt_integrity": "INVALID",
            "trust_level": "UNTRUSTED",
            "signature_valid": False,
            "sender_claimed_decision": "UNKNOWN",
            "recipient_verified_decision": "UNTRUSTED",
            "admission_decision": "UNTRUSTED",
            "model_risk": "UNKNOWN",
            "evidence_completeness": "UNKNOWN",
            "identity_coverage": "none",
            "internal_identity_consistency": "none",
            "internal_asset_identity_consistent": False,
            "recipient_authenticated_identity": "UNTRUSTED",
            "model_identity_level": "none",
            "asset_identity_verified": False,
            "legacy_dossier_only": False,
            "errors": [f"Receipt pack directory not found or is a symlink: {pack_dir}"],
        }

    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        legacy_dossier_path = root / "conformity_dossier.json"
        if legacy_dossier_path.is_file():
            try:
                legacy_d = json.loads(legacy_dossier_path.read_text(encoding="utf-8"))
                d_ok, d_errs = verify_dossier_integrity(legacy_d, signing_key=signing_key)
                sig_checked = signing_key is not None and bool(legacy_d.get("hmac_sha256"))
                claimed = "PASS" if legacy_d.get("overall_passed") else "HOLD"
                return {
                    "valid": False,
                    "receipt_integrity": "LEGACY_DOSSIER_ONLY",
                    "trust_level": (
                        "LEGACY_DOSSIER_SIGNED"
                        if (d_ok and sig_checked)
                        else ("LEGACY_DOSSIER_DIGEST_ONLY" if d_ok else "UNTRUSTED")
                    ),
                    "legacy_dossier_only": True,
                    "legacy_dossier_valid": d_ok,
                    "legacy_dossier_errors": d_errs,
                    "signature_valid": (True if (d_ok and sig_checked) else (False if signing_key is not None else None)),
                    "sender_claimed_decision": claimed,
                    "recipient_verified_decision": "UNTRUSTED" if not d_ok else "LEGACY_DOSSIER_ONLY",
                    "admission_decision": "UNTRUSTED" if not d_ok else claimed,
                    "model_risk": "UNKNOWN",
                    "evidence_completeness": "INCOMPLETE",
                    "identity_coverage": "legacy_single_dossier_only",
                    "internal_identity_consistency": "legacy_single_dossier_only",
                    "internal_asset_identity_consistent": False,
                    "recipient_authenticated_identity": "LEGACY_DOSSIER_ONLY" if d_ok else "UNTRUSTED",
                    "model_identity_level": "legacy_single_dossier_only",
                    "asset_identity_verified": False,
                    "target_name": legacy_d.get("target_name"),
                    "dossier_sha256": legacy_d.get("dossier_sha256"),
                    "legacy_summary": legacy_d.get("evasion_summary"),
                    "errors": [
                        (
                            "Legacy single-dossier directory lacks receipt_manifest.json and protocol.json; "
                            "single-dossier digest was verified separately without run-protocol or asset-intake identity."
                        )
                    ]
                    + d_errs,
                }
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Failed to read legacy conformity_dossier.json: {exc}")
        return {
            "valid": False,
            "receipt_integrity": "INVALID",
            "trust_level": "UNTRUSTED",
            "signature_valid": False,
            "sender_claimed_decision": "UNKNOWN",
            "recipient_verified_decision": "UNTRUSTED",
            "admission_decision": "UNTRUSTED",
            "model_risk": "UNKNOWN",
            "evidence_completeness": "UNKNOWN",
            "identity_coverage": "none",
            "internal_identity_consistency": "none",
            "internal_asset_identity_consistent": False,
            "recipient_authenticated_identity": "UNTRUSTED",
            "model_identity_level": "none",
            "asset_identity_verified": False,
            "legacy_dossier_only": False,
            "errors": errors or [f"Missing {MANIFEST_NAME} in {root}"],
        }

    disk_files, walk_errors = _collect_pack_files(root)
    errors.extend(walk_errors)

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, Mapping):
            raise TypeError("receipt_manifest.json must be a JSON object.")
    except Exception as exc:  # noqa: BLE001
        return {
            "valid": False,
            "receipt_integrity": "INVALID",
            "trust_level": "UNTRUSTED",
            "signature_valid": False,
            "sender_claimed_decision": "UNKNOWN",
            "recipient_verified_decision": "UNTRUSTED",
            "admission_decision": "UNTRUSTED",
            "model_risk": "UNKNOWN",
            "evidence_completeness": "UNKNOWN",
            "identity_coverage": "none",
            "internal_identity_consistency": "none",
            "internal_asset_identity_consistent": False,
            "recipient_authenticated_identity": "UNTRUSTED",
            "model_identity_level": "none",
            "asset_identity_verified": False,
            "legacy_dossier_only": False,
            "errors": [f"Corrupt {MANIFEST_NAME}: {exc}"],
        }

    # 1. Verify manifest canonical SHA-256 and HMAC signature
    rec_sha = str(manifest.get("manifest_sha256", ""))
    rec_hmac = manifest.get("hmac_sha256")
    unsigned = {k: v for k, v in manifest.items() if k not in ("manifest_sha256", "hmac_sha256")}
    canon = _canonical_json(unsigned)
    exp_sha = hashlib.sha256(canon).hexdigest()

    if not rec_sha.isascii() or not hmac.compare_digest(rec_sha, exp_sha):
        errors.append(f"Manifest SHA-256 mismatch: expected {exp_sha}, recorded {rec_sha}")

    sig_valid: bool | None = None
    if signing_key is not None or require_signature:
        if not rec_hmac:
            sig_valid = False
            errors.append("Signature verification requested, but receipt_manifest.json is unsigned.")
        elif signing_key is None:
            sig_valid = False
            errors.append("Signature required, but no verification key was provided.")
        else:
            key_b = signing_key.encode("utf-8") if isinstance(signing_key, str) else bytes(signing_key)
            exp_hmac = hmac.new(key_b, canon, hashlib.sha256).hexdigest()
            if not isinstance(rec_hmac, str) or not rec_hmac.isascii() or not hmac.compare_digest(rec_hmac, exp_hmac):
                sig_valid = False
                errors.append("Receipt HMAC-SHA256 verification failed (wrong key or tampered manifest).")
            else:
                sig_valid = True

    # 2. Verify exact file inventory (missing, extra, or tampered files)
    manifest_files = manifest.get("files")
    if not isinstance(manifest_files, Mapping):
        errors.append("receipt_manifest.json missing valid 'files' mapping.")
        manifest_files = {}

    declared_rels: set[str] = set()
    for raw_rel in manifest_files:
        try:
            declared_rels.add(_ensure_safe_relative_name(str(raw_rel)))
        except ValueError as exc:
            errors.append(str(exc))

    for req_name in REQUIRED_PACK_FILES:
        if req_name not in declared_rels:
            errors.append(f"Manifest missing required deliverable '{req_name}'.")

    actual_non_manifest = {rel for rel in disk_files if rel != MANIFEST_NAME}
    missing_on_disk = sorted(declared_rels - actual_non_manifest)
    extra_on_disk = sorted(actual_non_manifest - declared_rels)
    for m in missing_on_disk:
        errors.append(f"Missing delivered file listed in manifest: '{m}'")
    for e in extra_on_disk:
        errors.append(f"Unexpected extra file present in receipt pack: '{e}'")

    for rel in sorted(declared_rels & actual_non_manifest):
        spec = manifest_files[rel]
        fp = root / rel
        if not isinstance(spec, Mapping) or not isinstance(spec.get("sha256"), str):
            errors.append(f"Malformed manifest entry for '{rel}'")
            continue
        actual_sha = _sha256_file(fp)
        if not hmac.compare_digest(actual_sha, spec["sha256"]):
            errors.append(f"File tampered ('{rel}'): SHA-256 mismatch.")
        if "bytes" in spec and int(fp.stat().st_size) != int(spec["bytes"]):
            errors.append(f"File size mismatch ('{rel}').")

    # 3. Cross-verify internal dossier, SARIF, decision, protocol schema, and intake identity binding
    dossier_obj: dict[str, Any] = {}
    decision_obj: dict[str, Any] = {}
    protocol_obj: dict[str, Any] = {}
    intake_obj: dict[str, Any] | None = None
    asset_identity_verified = False

    if not missing_on_disk:
        try:
            dossier_obj = json.loads((root / "conformity_dossier.json").read_text(encoding="utf-8"))
            d_ok, d_errs = verify_dossier_integrity(dossier_obj)
            if not d_ok:
                errors.extend(f"Inner dossier invalid: {e}" for e in d_errs)
            if dossier_obj.get("dossier_sha256") != manifest.get("dossier_sha256"):
                errors.append("Manifest dossier_sha256 does not match conformity_dossier.json.")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Invalid conformity_dossier.json: {exc}")

        try:
            sarif_obj = json.loads((root / "verification_report.sarif").read_text(encoding="utf-8"))
            runs = sarif_obj.get("runs", [])
            sarif_sha = (
                runs[0].get("properties", {}).get("dossier_sha256")
                if isinstance(runs, list) and runs and isinstance(runs[0], Mapping)
                else None
            )
            if sarif_sha != dossier_obj.get("dossier_sha256"):
                errors.append("SARIF dossier_sha256 does not match conformity_dossier.json.")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Invalid verification_report.sarif: {exc}")

        try:
            decision_obj = json.loads((root / "decision.json").read_text(encoding="utf-8"))
            if decision_obj.get("dossier_sha256") != dossier_obj.get("dossier_sha256"):
                errors.append("decision.json dossier_sha256 does not match conformity_dossier.json.")
            if decision_obj.get("admission_decision") != manifest.get("admission_decision"):
                errors.append("decision.json admission_decision does not match manifest.")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Invalid decision.json: {exc}")

        try:
            protocol_obj = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
            p_errs = _validate_protocol_schema(protocol_obj, dossier_sha=dossier_obj.get("dossier_sha256"))
            errors.extend(p_errs)
            _, _, pre_errs = _extract_verified_pre_measurement_criteria(dossier_obj, protocol_obj)
            errors.extend(pre_errs)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Invalid protocol.json: {exc}")

        # Verify intake.json binding whenever bundled OR required by caller/policy
        dec_pol = _as_map(decision_obj.get("policy"))
        pol_req_file = bool(dec_pol.get("require_file_identity", False))
        pol_req_id = bool(dec_pol.get("require_asset_identity", False))
        eff_req_file = bool(require_file_identity or pol_req_file)
        eff_req_id = bool(require_asset_identity or pol_req_id or eff_req_file)
        intake_file = root / "intake.json"
        binding_info: dict[str, Any] | None = None
        internal_asset_consistent = False
        model_id_level = "no_intake"
        if intake_file.is_file():
            try:
                loaded_in = json.loads(intake_file.read_text(encoding="utf-8"))
                if not isinstance(loaded_in, Mapping):
                    raise TypeError("intake.json must be a JSON object.")
                intake_obj = dict(loaded_in)
                b_ok, b_errs, binding_info = verify_asset_identity_binding(
                    intake_obj, protocol_obj, dossier_obj, require_file_identity=False
                )
                model_id_level = str(binding_info.get("model_identity_level", "unverified"))
                if not b_ok:
                    errors.extend(b_errs)
                else:
                    internal_asset_consistent = True
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Invalid intake.json: {exc}")
                model_id_level = "invalid_intake"
        elif eff_req_id:
            errors.append(
                "require_asset_identity_missing_intake: Pack lacks intake.json required to verify customer asset identity."
            )
    else:
        binding_info = None
        eff_req_file = bool(require_file_identity)
        internal_asset_consistent = False
        model_id_level = "unchecked_missing_files"

    valid = len(errors) == 0
    sender_admission = str(decision_obj.get("admission_decision", manifest.get("admission_decision", "UNKNOWN")))
    axes = decision_obj.get("axes", {}) if isinstance(decision_obj.get("axes"), Mapping) else {}
    sender_claimed = {
        "admission_decision": sender_admission,
        "decision_scope": decision_obj.get("decision_scope", manifest.get("decision_scope")),
        "model_risk": axes.get("model_risk", "UNKNOWN"),
        "evidence_completeness": axes.get("evidence_completeness", "UNKNOWN"),
    }

    runtime_bound_at = (
        binding_info.get("runtime_identity_bound_at")
        if isinstance(binding_info, Mapping)
        else (
            protocol_obj.get("model_identity_bound_at")
            or _as_map(protocol_obj.get("model_fingerprint")).get("identity_bound_at")
            or _as_map(dossier_obj.get("model_fingerprint")).get("identity_bound_at")
        )
    )
    has_load_bound_file_id = bool(
        internal_asset_consistent
        and model_id_level == "file_bytes_verified"
        and runtime_bound_at == "model_load"
    )
    strict_file_ok = bool(valid and sig_valid is True and has_load_bound_file_id)
    strict_file_gate_failed = bool(valid and eff_req_file and not has_load_bound_file_id)
    strict_file_gap: str | None = (
        (
            "Strict file identity requires runtime identity_bound_at='model_load' "
            f"(got model_identity_level='{model_id_level}', bound_at={runtime_bound_at!r})."
        )
        if strict_file_gate_failed
        else None
    )

    if internal_asset_consistent:
        internal_identity_consistency = _identity_coverage_from_level(
            model_id_level, has_protocol=bool(protocol_obj)
        )
    elif intake_obj is not None:
        internal_identity_consistency = "inconsistent"
    elif protocol_obj:
        internal_identity_consistency = "protocol_bound_no_intake"
    else:
        internal_identity_consistency = "unverified"

    if not valid:
        integrity_label = "INVALID"
        trust_level = "UNTRUSTED"
        recipient_decision = "UNTRUSTED"
        rec_model_risk = "UNKNOWN"
        rec_ev_comp = "UNKNOWN"
        recipient_authenticated_identity = "UNTRUSTED"
        asset_identity_verified = False
    elif sig_valid is True:
        integrity_label = "VALID_SIGNED"
        trust_level = "AUTHENTICATED_SIGNED"
        rec_model_risk = str(axes.get("model_risk", "UNKNOWN"))
        rec_ev_comp = str(axes.get("evidence_completeness", "UNKNOWN"))
        if has_load_bound_file_id:
            recipient_authenticated_identity = "AUTHENTICATED_FILE_IDENTITY"
            asset_identity_verified = True
        elif internal_asset_consistent and model_id_level == "legacy_file_sha_not_load_bound":
            recipient_authenticated_identity = "AUTHENTICATED_LEGACY_FILE_SHA_ONLY"
            asset_identity_verified = not eff_req_file
        elif internal_asset_consistent and model_id_level == "state_dict_only_in_memory":
            recipient_authenticated_identity = "AUTHENTICATED_STATE_DICT_ONLY"
            asset_identity_verified = not eff_req_file
        elif internal_asset_consistent and model_id_level == "legacy_state_dict_only":
            recipient_authenticated_identity = "AUTHENTICATED_LEGACY_STATE_ONLY"
            asset_identity_verified = not eff_req_file
        else:
            recipient_authenticated_identity = "AUTHENTICATED_PROTOCOL_ONLY_NO_INTAKE"
            asset_identity_verified = False

        if strict_file_gate_failed:
            recipient_decision = "HOLD"
            rec_ev_comp = "INCOMPLETE"
        else:
            recipient_decision = sender_admission
    else:
        integrity_label = "VALID_DIGEST_ONLY"
        trust_level = "DIGEST_ONLY_NO_SIGNATURE_VERIFIED"
        recipient_decision = "UNAUTHENTICATED_DIGEST_ONLY"
        rec_model_risk = "UNVERIFIED_SIGNATURE"
        rec_ev_comp = "UNVERIFIED_SIGNATURE"
        recipient_authenticated_identity = "UNAUTHENTICATED_DIGEST_ONLY"
        asset_identity_verified = False

    return {
        "valid": valid,
        "historical_digest_valid": valid,
        "receipt_integrity": integrity_label,
        "trust_level": trust_level,
        "signature_valid": sig_valid,
        "sender_claimed": sender_claimed,
        "sender_claimed_decision": sender_admission,
        "recipient_verified_decision": recipient_decision,
        # Keep admission_decision strictly reflecting what the recipient is entitled to trust
        "admission_decision": recipient_decision if not valid else (recipient_decision if sig_valid is True else "UNAUTHENTICATED_DIGEST_ONLY"),
        "decision_scope": (
            ("incomplete_strict_file_identity" if strict_file_gate_failed else sender_claimed["decision_scope"])
            if (valid and sig_valid is True)
            else recipient_decision
        ),
        "model_risk": rec_model_risk,
        "evidence_completeness": rec_ev_comp,
        "identity_coverage": internal_identity_consistency,
        "internal_identity_consistency": internal_identity_consistency,
        "internal_asset_identity_consistent": internal_asset_consistent,
        "recipient_authenticated_identity": recipient_authenticated_identity,
        "model_identity_level": model_id_level,
        "runtime_identity_bound_at": runtime_bound_at,
        "strict_file_identity_required": eff_req_file,
        "strict_file_identity_verified": strict_file_ok,
        "strict_file_identity_gap": strict_file_gap,
        "asset_identity_binding": binding_info,
        "asset_identity_verified": asset_identity_verified,
        "target_name": manifest.get("target_name"),
        "manifest_sha256": rec_sha,
        "dossier_sha256": manifest.get("dossier_sha256"),
        "model_fingerprint": protocol_obj.get("model_fingerprint") or dossier_obj.get("model_fingerprint"),
        "pillars": decision_obj.get("pillars") if valid else None,
        "legacy_dossier_only": False,
        "errors": errors,
        "_decision": decision_obj,
        "_protocol": protocol_obj,
        "_dossier": dossier_obj,
        "_intake": intake_obj,
    }


def _strip_internal(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if not k.startswith("_")}


_METRIC_ALIASES: dict[str, str] = {
    "robust_acc": "worst_case_robust_acc",
    "worst_case_robust_acc": "worst_case_robust_acc",
    "clean_acc": "clean_acc",
    "output_drift": "worst_case_output_l2_drift",
    "output_l2_drift": "worst_case_output_l2_drift",
    "drift": "worst_case_output_l2_drift",
    "worst_case_output_l2_drift": "worst_case_output_l2_drift",
}


def _normalize_improvement_criteria(
    criteria: Mapping[str, Any] | None,
    task_type: str,
) -> dict[str, Any]:
    raw = dict(criteria) if isinstance(criteria, Mapping) else {}
    default_metric = "worst_case_output_l2_drift" if task_type == "continuous" else "worst_case_robust_acc"
    raw_metric = str(raw.get("metric", default_metric)).strip()
    metric = _METRIC_ALIASES.get(raw_metric, raw_metric)
    default_dir = "lower" if metric == "worst_case_output_l2_drift" else "higher"
    direction = str(raw.get("direction", default_dir)).lower()
    if direction not in ("higher", "lower"):
        raise ValueError(f"improvement_criteria direction must be 'higher' or 'lower', got {direction!r}.")
    min_gain = float(raw.get("min_gain", 1e-6))
    if not math.isfinite(min_gain) or min_gain <= 0.0:
        raise ValueError("improvement_criteria min_gain must be finite and strictly positive (> 0).")
    return {
        "metric": metric,
        "direction": direction,
        "min_gain": min_gain,
        "require_model_change": bool(raw.get("require_model_change", True)),
    }


def _extract_quant_selected_output(
    proto: Mapping[str, Any],
    pillar_info: Mapping[str, Any] | None,
) -> tuple[int | None, str | None]:
    """Read the normalized evaluated output index and name for the quantization pillar."""
    p_map = _as_map(pillar_info)
    p_ev = _as_map(p_map.get("quantization_evidence"))
    g_ev = _as_map(proto.get("quantization_evidence"))
    raw_idx: int | None = None
    for cand in (
        p_map.get("evaluated_output_index"),
        p_ev.get("evaluated_output_index"),
        g_ev.get("evaluated_output_index"),
    ):
        if isinstance(cand, int) and not isinstance(cand, bool):
            raw_idx = int(cand)
            break
    raw_name: str | None = None
    for cand_n in (
        p_map.get("evaluated_output_name"),
        p_ev.get("evaluated_output_name"),
        g_ev.get("evaluated_output_name"),
    ):
        if isinstance(cand_n, str) and cand_n:
            raw_name = cand_n
            break
    return raw_idx, raw_name


def _extract_evasion_selected_output(
    proto: Mapping[str, Any],
    pillar_info: Mapping[str, Any] | None,
) -> tuple[int | None, str | None]:
    """Read normalized evaluated output index and name for multi-output primary victim adapters."""
    p_map = _as_map(pillar_info)
    raw_idx: int | None = None
    for cand in (p_map.get("evaluated_output_index"), proto.get("model_evaluated_output_index")):
        if isinstance(cand, int) and not isinstance(cand, bool):
            raw_idx = int(cand)
            break
    raw_name: str | None = None
    for cand_n in (p_map.get("evaluated_output_name"), proto.get("model_evaluated_output_name")):
        if isinstance(cand_n, str) and cand_n:
            raw_name = cand_n
            break
    return raw_idx, raw_name


def _compare_pillar_protocols(
    bp: Mapping[str, Any],
    cp: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], list[str], list[str]]:
    """Check pillar-level sample & configuration comparability across all 4 pillars."""
    b_pp = _as_map(bp.get("pillar_protocols"))
    c_pp = _as_map(cp.get("pillar_protocols"))
    pillar_cmp: dict[str, dict[str, Any]] = {}
    affected: list[str] = []
    reasons: list[str] = []

    for pname in ALL_FOUR_PILLARS:
        b_raw = b_pp.get(pname)
        c_raw = c_pp.get(pname)
        b_info = b_raw if isinstance(b_raw, Mapping) else None
        c_info = c_raw if isinstance(c_raw, Mapping) else None
        p_reasons: list[str] = []
        if b_info is None and c_info is None:
            pillar_cmp[pname] = {"comparable": True, "executed": False, "reasons": []}
            continue
        if b_info is None or c_info is None:
            p_reasons.append(f"pillar_protocol_missing:{pname}")
        else:
            b_exec = bool(b_info.get("executed", False))
            c_exec = bool(c_info.get("executed", False))
            if b_exec != c_exec:
                p_reasons.append(f"pillar_execution_mismatch:{pname} (base={b_exec} vs cand={c_exec})")
            elif b_exec:
                if pname == "privacy_mia_and_extraction":
                    b_mem = _as_map(b_info.get("member_dataset_fingerprint")).get("sha256")
                    c_mem = _as_map(c_info.get("member_dataset_fingerprint")).get("sha256")
                    b_non = _as_map(b_info.get("non_member_dataset_fingerprint")).get("sha256")
                    c_non = _as_map(c_info.get("non_member_dataset_fingerprint")).get("sha256")
                    if b_mem != c_mem:
                        p_reasons.append(f"pillar_sample_mismatch:{pname}:member_dataset")
                    if b_non != c_non:
                        p_reasons.append(f"pillar_sample_mismatch:{pname}:non_member_dataset")
                else:
                    b_ds = _as_map(b_info.get("dataset_fingerprint")).get("sha256")
                    c_ds = _as_map(c_info.get("dataset_fingerprint")).get("sha256")
                    if b_ds != c_ds or b_info.get("num_samples") != c_info.get("num_samples"):
                        p_reasons.append(
                            f"pillar_sample_mismatch:{pname} "
                            f"(base N={b_info.get('num_samples')} vs cand N={c_info.get('num_samples')})"
                        )
                if pname == "evasion_and_anti_masking":
                    b_m_idx, b_m_name = _extract_evasion_selected_output(bp, b_info)
                    c_m_idx, c_m_name = _extract_evasion_selected_output(cp, c_info)
                    if (
                        (b_m_idx is not None or b_m_name is not None)
                        and (c_m_idx is not None or c_m_name is not None)
                        and (b_m_idx != c_m_idx or b_m_name != c_m_name)
                    ):
                        p_reasons.append(
                            f"pillar_evaluated_output_mismatch:{pname} "
                            f"(base output_index={b_m_idx!r} name={b_m_name!r} vs "
                            f"cand output_index={c_m_idx!r} name={c_m_name!r})"
                        )
                if pname == "deployment_quantization_shift":
                    if b_info.get("quantization_kind") != c_info.get("quantization_kind"):
                        p_reasons.append(
                            f"pillar_quantization_kind_mismatch:{pname} "
                            f"(base={b_info.get('quantization_kind')!r} vs cand={c_info.get('quantization_kind')!r})"
                        )
                    b_q_idx, b_q_name = _extract_quant_selected_output(bp, b_info)
                    c_q_idx, c_q_name = _extract_quant_selected_output(cp, c_info)
                    if (
                        b_q_idx is not None or c_q_idx is not None or b_q_name is not None or c_q_name is not None
                    ) and (b_q_idx != c_q_idx or b_q_name != c_q_name):
                        p_reasons.append(
                            f"pillar_evaluated_output_mismatch:{pname} "
                            f"(base output_index={b_q_idx!r} name={b_q_name!r} vs "
                            f"cand output_index={c_q_idx!r} name={c_q_name!r})"
                        )
        ok = len(p_reasons) == 0
        pillar_cmp[pname] = {
            "comparable": ok,
            "executed": bool(b_info and b_info.get("executed") and c_info and c_info.get("executed")),
            "reasons": p_reasons,
        }
        if not ok:
            affected.append(pname)
            reasons.extend(p_reasons)

    return pillar_cmp, affected, reasons


_METRIC_TO_PILLAR: dict[str, str] = {
    "worst_case_robust_acc": "evasion_and_anti_masking",
    "clean_acc": "evasion_and_anti_masking",
    "worst_case_output_l2_drift": "evasion_and_anti_masking",
}


def _extract_pack_time_policy_criteria(
    proto: Mapping[str, Any],
    decision: Mapping[str, Any],
) -> dict[str, Any] | None:
    explicit = proto.get("pack_time_improvement_criteria")
    if isinstance(explicit, Mapping) and explicit:
        return dict(explicit)
    for container in (_as_map(proto.get("release_policy")), _as_map(decision.get("policy"))):
        cand = container.get("improvement_criteria")
        if isinstance(cand, Mapping) and cand:
            return dict(cand)
    return None


def compare_receipts(
    base_pack: str | Path,
    candidate_pack: str | Path,
    *,
    signing_key: str | bytes | None = None,
    require_signature: bool = False,
    require_asset_identity: bool = False,
    require_file_identity: bool = False,
    max_robust_regression: float = 0.02,
    max_clean_regression: float = 0.02,
    max_drift_increase: float = 0.10,
    improvement_criteria: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare two verified receipt packs, strictly separating comparable / regression / improvement."""
    base_v = verify_receipt(
        base_pack,
        signing_key=signing_key,
        require_signature=require_signature,
        require_asset_identity=require_asset_identity,
        require_file_identity=require_file_identity,
    )
    cand_v = verify_receipt(
        candidate_pack,
        signing_key=signing_key,
        require_signature=require_signature,
        require_asset_identity=require_asset_identity,
        require_file_identity=require_file_identity,
    )

    if base_v.get("legacy_dossier_only") or cand_v.get("legacy_dossier_only"):
        return {
            "status": "INCOMPARABLE",
            "comparable": False,
            "regression_passed": False,
            "regression_gate_passed": False,
            "formal_improvement_claim": False,
            "improvement": {
                "claimed": False,
                "reason": "insufficient_protocol_evidence_legacy_archive",
                "scope": [],
            },
            "incomparable_reasons": [
                "insufficient_protocol_evidence: Legacy single-dossier archive lacks protocol.json and receipt_manifest.json."
            ],
            "affected_incomparable_pillars": list(ALL_FOUR_PILLARS),
            "deltas": None,
            "legacy_metrics": {
                "base": base_v.get("legacy_summary"),
                "candidate": cand_v.get("legacy_summary"),
            },
            "base_receipt": _strip_internal(base_v),
            "candidate_receipt": _strip_internal(cand_v),
        }

    if not base_v["valid"] or not cand_v["valid"]:
        errs: list[str] = []
        if not base_v["valid"]:
            errs.extend(f"base:{e}" for e in base_v["errors"])
        if not cand_v["valid"]:
            errs.extend(f"candidate:{e}" for e in cand_v["errors"])
        return {
            "status": "INVALID_RECEIPT",
            "comparable": False,
            "regression_passed": False,
            "regression_gate_passed": False,
            "formal_improvement_claim": False,
            "improvement": {"claimed": False, "reason": "invalid_receipt_integrity", "scope": []},
            "incomparable_reasons": errs,
            "affected_incomparable_pillars": list(ALL_FOUR_PILLARS),
            "deltas": None,
            "base_receipt": _strip_internal(base_v),
            "candidate_receipt": _strip_internal(cand_v),
        }

    bp = base_v["_protocol"]
    cp = cand_v["_protocol"]
    reasons: list[str] = []

    # 1. Protocol & dataset completeness
    for side_lbl, p in (("base", bp), ("candidate", cp)):
        ds_fp = p.get("dataset_full_fingerprint")
        if (
            not isinstance(ds_fp, Mapping)
            or not ds_fp.get("sha256")
            or ds_fp.get("all_evaluated_samples") is not True
        ):
            reasons.append(
                f"insufficient_protocol_evidence:{side_lbl}_missing_full_evaluated_dataset_fingerprint"
            )
        if not p.get("preprocessing_sha256") and "preprocessing" not in p:
            reasons.append(f"insufficient_protocol_evidence:{side_lbl}_missing_preprocessing")
        if p.get("seed") is None:
            reasons.append(f"insufficient_protocol_evidence:{side_lbl}_missing_seed")
        if not isinstance(p.get("thresholds"), Mapping):
            reasons.append(f"insufficient_protocol_evidence:{side_lbl}_missing_thresholds")
        if not p.get("required_pillars"):
            reasons.append(f"insufficient_protocol_evidence:{side_lbl}_missing_required_pillars")

    pillar_cmp: dict[str, dict[str, Any]] = {}
    affected_pillars: list[str] = []

    if not reasons:
        # 2. Strict global protocol equality (excluding model_fingerprint)
        b_ds = bp["dataset_full_fingerprint"]
        c_ds = cp["dataset_full_fingerprint"]
        if b_ds.get("sha256") != c_ds.get("sha256") or b_ds.get("num_samples_hashed") != c_ds.get(
            "num_samples_hashed"
        ):
            reasons.append(
                "protocol_mismatch:dataset_full_fingerprint "
                f"(base N={b_ds.get('num_samples_hashed')} sha={str(b_ds.get('sha256'))[:16]} vs "
                f"cand N={c_ds.get('num_samples_hashed')} sha={str(c_ds.get('sha256'))[:16]})"
            )
        b_prep_sha = bp.get("preprocessing_sha256") or hashlib.sha256(
            _canonical_json(bp.get("preprocessing", {}))
        ).hexdigest()
        c_prep_sha = cp.get("preprocessing_sha256") or hashlib.sha256(
            _canonical_json(cp.get("preprocessing", {}))
        ).hexdigest()
        if b_prep_sha != c_prep_sha:
            reasons.append("protocol_mismatch:preprocessing")

        for field_name in ("seed", "goal", "norm", "eps", "clip_bounds", "task_type"):
            if bp.get(field_name) != cp.get(field_name):
                reasons.append(
                    f"protocol_mismatch:{field_name} (base={bp.get(field_name)!r} vs cand={cp.get(field_name)!r})"
                )

        if sorted(bp.get("required_pillars", [])) != sorted(cp.get("required_pillars", [])):
            reasons.append(
                f"protocol_mismatch:required_pillars "
                f"(base={sorted(bp.get('required_pillars', []))} vs cand={sorted(cp.get('required_pillars', []))})"
            )

        if sorted(bp.get("executed_pillars", [])) != sorted(cp.get("executed_pillars", [])):
            reasons.append(
                f"protocol_mismatch:executed_pillars "
                f"(base={sorted(bp.get('executed_pillars', []))} vs cand={sorted(cp.get('executed_pillars', []))})"
            )

        if bp.get("quantization_kind") != cp.get("quantization_kind"):
            reasons.append(
                f"protocol_mismatch:quantization_kind "
                f"(base={bp.get('quantization_kind')!r} vs cand={cp.get('quantization_kind')!r})"
            )
            affected_pillars.append("deployment_quantization_shift")

        # Release policy equality check
        b_pol_sha = bp.get("release_policy_sha256") or (base_v["_decision"].get("policy") or {}).get("policy_sha256")
        c_pol_sha = cp.get("release_policy_sha256") or (cand_v["_decision"].get("policy") or {}).get("policy_sha256")
        if b_pol_sha and c_pol_sha and b_pol_sha != c_pol_sha:
            reasons.append(
                f"protocol_mismatch:release_policy (base={str(b_pol_sha)[:16]} vs cand={str(c_pol_sha)[:16]})"
            )

        if _canonical_json(bp.get("thresholds", {})) != _canonical_json(cp.get("thresholds", {})):
            reasons.append("protocol_mismatch:thresholds")

        # 3. Per-pillar dedicated sample & config comparability
        pillar_cmp, pp_affected, pp_reasons = _compare_pillar_protocols(bp, cp)
        reasons.extend(pp_reasons)
        for ap in pp_affected:
            if ap not in affected_pillars:
                affected_pillars.append(ap)

    if reasons:
        return {
            "status": "INCOMPARABLE",
            "comparable": False,
            "regression_passed": False,
            "regression_gate_passed": False,
            "formal_improvement_claim": False,
            "improvement": {
                "claimed": False,
                "reason": "incomparable_protocols",
                "scope": [],
            },
            "incomparable_reasons": reasons,
            "pillar_comparability": pillar_cmp,
            "affected_incomparable_pillars": affected_pillars or sorted(set(bp.get("executed_pillars", []))),
            "deltas": None,
            "base_admission_decision": base_v["sender_claimed_decision"],
            "candidate_admission_decision": cand_v["sender_claimed_decision"],
            "base_recipient_decision": base_v["recipient_verified_decision"],
            "candidate_recipient_decision": cand_v["recipient_verified_decision"],
            "base_receipt": _strip_internal(base_v),
            "candidate_receipt": _strip_internal(cand_v),
        }

    # Same protocol! Compute strictly separated: comparable, regression_passed, formal_improvement_claim.
    base_d = base_v["_dossier"]
    cand_d = cand_v["_dossier"]
    verdict_cmp = compare_verdicts(
        {"summary": cand_d.get("evasion_summary", {})},
        {"summary": base_d.get("evasion_summary", {})},
        max_robust_regression=max_robust_regression,
        max_clean_regression=max_clean_regression,
        max_drift_increase=max_drift_increase,
    )
    b_mfp = bp.get("model_fingerprint") or base_d.get("model_fingerprint")
    c_mfp = cp.get("model_fingerprint") or cand_d.get("model_fingerprint")
    model_changed = (b_mfp or {}).get("sha256") != (c_mfp or {}).get("sha256")

    pillar_changes: dict[str, dict[str, Any]] = {}
    b_pil = base_v.get("pillars") or {}
    c_pil = cand_v.get("pillars") or {}
    matched_executed_pillars: list[str] = []
    regression_evaluated_pillars = ["evasion_and_anti_masking"]
    for pname in ALL_FOUR_PILLARS:
        b_st = str((b_pil.get(pname) or {}).get("status", "NOT_RUN"))
        c_st = str((c_pil.get(pname) or {}).get("status", "NOT_RUN"))
        reg_eval = pname in regression_evaluated_pillars
        pillar_changes[pname] = {
            "base": b_st,
            "candidate": c_st,
            "relative_regression_evaluated": reg_eval,
            "comparison_scope_note": (
                "evaluated_for_relative_regression_and_delta"
                if reg_eval
                else "protocol_comparable_relative_regression_not_evaluated"
            ),
        }
        if b_st != "NOT_RUN" and c_st != "NOT_RUN":
            matched_executed_pillars.append(pname)

    comparable_without_relative_regression = [
        p for p in matched_executed_pillars if p not in regression_evaluated_pillars
    ]

    # Strictly verify criteria provenance: pre-measurement run-bound vs pack-time policy vs compare-time!
    task_type = str(bp.get("task_type", "classification"))
    b_pre_crit, b_pre_rec, _ = _extract_verified_pre_measurement_criteria(base_d, bp)
    c_pre_crit, c_pre_rec, _ = _extract_verified_pre_measurement_criteria(cand_d, cp)
    pre_run_crit: dict[str, Any] | None = None
    pre_run_sha: str | None = None
    if b_pre_crit is not None and c_pre_crit is not None and b_pre_crit == c_pre_crit:
        pre_run_crit = b_pre_crit
        pre_run_sha = str(b_pre_rec.get("criteria_sha256")) if b_pre_rec is not None else None

    b_pack_raw = _extract_pack_time_policy_criteria(bp, base_v["_decision"])
    c_pack_raw = _extract_pack_time_policy_criteria(cp, cand_v["_decision"])
    pack_pol_crit: dict[str, Any] | None = None
    if b_pack_raw is not None and c_pack_raw is not None:
        b_pn = _normalize_improvement_criteria(b_pack_raw, task_type)
        c_pn = _normalize_improvement_criteria(c_pack_raw, task_type)
        if b_pn == c_pn:
            pack_pol_crit = b_pn

    if pre_run_crit is not None:
        if improvement_criteria is None:
            crit = pre_run_crit
            criteria_source = "pre_measurement_run_bound"
            criteria_origin_stage = "pre_measurement"
            criteria_frozen_before = True
        else:
            caller_crit = _normalize_improvement_criteria(improvement_criteria, task_type)
            if caller_crit == pre_run_crit:
                crit = pre_run_crit
                criteria_source = "pre_measurement_run_bound"
                criteria_origin_stage = "pre_measurement"
                criteria_frozen_before = True
            else:
                crit = caller_crit
                criteria_source = "recipient_override_at_compare"
                criteria_origin_stage = "compare_time"
                criteria_frozen_before = False
    elif pack_pol_crit is not None:
        if improvement_criteria is None:
            crit = pack_pol_crit
            criteria_source = "pack_time_policy"
            criteria_origin_stage = "pack_time"
            criteria_frozen_before = False
        else:
            caller_crit = _normalize_improvement_criteria(improvement_criteria, task_type)
            if caller_crit == pack_pol_crit:
                crit = pack_pol_crit
                criteria_source = "pack_time_policy"
                criteria_origin_stage = "pack_time"
                criteria_frozen_before = False
            else:
                crit = caller_crit
                criteria_source = "recipient_override_at_compare"
                criteria_origin_stage = "compare_time"
                criteria_frozen_before = False
    elif improvement_criteria is not None:
        crit = _normalize_improvement_criteria(improvement_criteria, task_type)
        criteria_source = "recipient_specified_at_compare"
        criteria_origin_stage = "compare_time"
        criteria_frozen_before = False
    else:
        crit = _normalize_improvement_criteria(None, task_type)
        criteria_source = "default_at_compare"
        criteria_origin_stage = "compare_time"
        criteria_frozen_before = False

    target_metric = crit["metric"]
    evidenced_pillar = _METRIC_TO_PILLAR.get(target_metric, "evasion_and_anti_masking")
    delta_key = "output_l2_drift_delta" if target_metric == "worst_case_output_l2_drift" else f"{target_metric}_delta"
    measured_delta = verdict_cmp["deltas"].get(delta_key)
    regression_passed = bool(verdict_cmp["passed"])

    both_authenticated_signed = (
        base_v["trust_level"] == "AUTHENTICATED_SIGNED"
        and cand_v["trust_level"] == "AUTHENTICATED_SIGNED"
        and base_v["valid"]
        and cand_v["valid"]
    )
    cand_recipient_passed = cand_v["recipient_verified_decision"] == "PASS"

    descriptive_gain_ok = False
    if measured_delta is not None:
        d_val_desc = float(measured_delta)
        descriptive_gain_ok = (
            (d_val_desc >= crit["min_gain"]) if crit["direction"] == "higher" else (d_val_desc <= -crit["min_gain"])
        )

    # Descriptive non-evasion pillar deltas (informational only; no unrequested improvement claim)
    pillar_metric_deltas: dict[str, dict[str, float | None]] = {}
    b_qs = _as_map(base_d.get("quantization_summary"))
    c_qs = _as_map(cand_d.get("quantization_summary"))
    if b_qs.get("robustness_drop_pp") is not None and c_qs.get("robustness_drop_pp") is not None:
        pillar_metric_deltas["deployment_quantization_shift"] = {
            "robustness_drop_pp_delta": round(
                float(c_qs["robustness_drop_pp"]) - float(b_qs["robustness_drop_pp"]), 6
            )
        }

    imp_claimed = False
    imp_reason = ""
    if not both_authenticated_signed:
        imp_reason = (
            f"unauthenticated_receipt_trust (base={base_v['trust_level']}, candidate={cand_v['trust_level']}; "
            "formal improvement claims require authenticated signed receipts)"
        )
    elif not regression_passed:
        imp_reason = "regression_gate_failed"
    elif not cand_recipient_passed:
        imp_reason = f"candidate_admission_not_pass ({cand_v['recipient_verified_decision']})"
    elif crit["require_model_change"] and not model_changed:
        imp_reason = "model_unchanged_no_improvement_claim"
    elif measured_delta is None:
        imp_reason = f"target_metric_delta_missing ({delta_key})"
    elif descriptive_gain_ok:
        imp_claimed = True
        imp_reason = (
            f"criterion_met: {evidenced_pillar}:{delta_key}={float(measured_delta):+.6f} "
            f"({crit['direction']}, min_gain={crit['min_gain']})"
        )
    else:
        imp_reason = (
            f"criterion_not_met: {evidenced_pillar}:{delta_key}={float(measured_delta):+.6f} "
            f"(required {crit['direction']} by >= {crit['min_gain']})"
        )

    unclaimed_comparable_pillars = [p for p in matched_executed_pillars if p != evidenced_pillar]
    q_idx_matched, q_name_matched = _extract_quant_selected_output(
        bp, _as_map(_as_map(bp.get("pillar_protocols")).get("deployment_quantization_shift"))
    )
    quant_eval_out_matched = (
        {"evaluated_output_index": q_idx_matched, "evaluated_output_name": q_name_matched}
        if (q_idx_matched is not None or q_name_matched is not None)
        else None
    )

    return {
        "status": "COMPARABLE",
        "comparable": True,
        "comparable_pillars": matched_executed_pillars,
        "regression_evaluated_pillars": regression_evaluated_pillars,
        "comparable_without_relative_regression_pillars": comparable_without_relative_regression,
        "regression_passed": regression_passed,
        "regression_gate_passed": regression_passed,
        "formal_improvement_claim": imp_claimed,
        "trust_status": {
            "base": base_v["trust_level"],
            "candidate": cand_v["trust_level"],
            "both_authenticated_signed": both_authenticated_signed,
        },
        "improvement": {
            "claimed": imp_claimed,
            "reason": imp_reason,
            "criteria": crit,
            "criteria_source": criteria_source,
            "criteria_origin_stage": criteria_origin_stage,
            "criteria_frozen_before_measurement": criteria_frozen_before,
            "pre_measurement_criteria": pre_run_crit,
            "pre_measurement_criteria_sha256": pre_run_sha,
            "pre_measurement_binding": (
                {"base": b_pre_rec, "candidate": c_pre_rec}
                if (b_pre_rec is not None or c_pre_rec is not None)
                else None
            ),
            "pack_time_policy_criteria": pack_pol_crit,
            "pre_frozen_criteria": pre_run_crit,
            "metric": target_metric,
            "delta_key": delta_key,
            "measured_delta": measured_delta,
            "metric_criterion_met_descriptive": descriptive_gain_ok,
            "evidenced_pillar": evidenced_pillar,
            "scope": [evidenced_pillar] if imp_claimed else [],
            "unclaimed_comparable_pillars": unclaimed_comparable_pillars,
        },
        "model_changed": model_changed,
        "base_model_fingerprint": b_mfp,
        "candidate_model_fingerprint": c_mfp,
        "base_admission_decision": base_v["sender_claimed_decision"],
        "candidate_admission_decision": cand_v["sender_claimed_decision"],
        "base_recipient_decision": base_v["recipient_verified_decision"],
        "candidate_recipient_decision": cand_v["recipient_verified_decision"],
        "base_model_risk": base_v["model_risk"],
        "candidate_model_risk": cand_v["model_risk"],
        "deltas": verdict_cmp["deltas"],
        "pillar_metric_deltas": pillar_metric_deltas,
        "regressions": verdict_cmp["regressions"],
        "tolerances": verdict_cmp["tolerances"],
        "pillar_changes": pillar_changes,
        "pillar_comparability": pillar_cmp,
        "affected_incomparable_pillars": [],
        "protocol_matched": {
            "samples_evaluated": bp["dataset_full_fingerprint"]["num_samples_hashed"],
            "dataset_sha256": bp["dataset_full_fingerprint"]["sha256"],
            "preprocessing_sha256": bp.get("preprocessing_sha256"),
            "seed": bp.get("seed"),
            "norm": bp.get("norm"),
            "eps": bp.get("eps"),
            "required_pillars": sorted(bp.get("required_pillars", [])),
            "executed_pillars": sorted(bp.get("executed_pillars", [])),
            "quantization_kind": bp.get("quantization_kind"),
            "quantization_evaluated_output": quant_eval_out_matched,
            "release_policy_sha256": bp.get("release_policy_sha256"),
        },
        "incomparable_reasons": [],
    }


def format_receipt_verify_terminal(res: Mapping[str, Any]) -> str:
    """Render offline receipt verification separating sender claims, internal consistency, and recipient trust."""
    integrity = str(res.get("receipt_integrity", "INVALID"))
    rec_dec = str(res.get("recipient_verified_decision", "UNTRUSTED"))
    sender_dec = str(res.get("sender_claimed_decision", "UNKNOWN"))
    trust = str(res.get("trust_level", "UNTRUSTED"))
    sig_lbl = (
        "SIGNATURE VALID"
        if res.get("signature_valid") is True
        else ("SIGNATURE INVALID" if res.get("signature_valid") is False else "DIGEST ONLY — SIGNATURE NOT VERIFIED")
    )
    internal_id = str(res.get("internal_identity_consistency", res.get("identity_coverage", "unverified")))
    auth_id = str(res.get("recipient_authenticated_identity", "UNTRUSTED"))
    model_lvl = str(res.get("model_identity_level", "unknown"))
    if model_lvl in ("state_dict_only_in_memory", "legacy_state_dict_only"):
        model_lvl_note = f"{model_lvl} (仅状态一致 / state-dict only, no source file hash)"
    elif model_lvl == "legacy_file_sha_not_load_bound":
        model_lvl_note = f"{model_lvl} (历史文件摘要一致，无加载时绑定记录 / legacy file hash only, no model_load record)"
    else:
        model_lvl_note = model_lvl
    bound_at = res.get("runtime_identity_bound_at")
    bound_suffix = f", bound_at={bound_at}" if bound_at else ""
    lines = [
        (
            f"[wannado-adv receipt verify] INTEGRITY: {integrity} ({sig_lbl}) | "
            f"RECIPIENT VERDICT: {rec_dec}"
        ),
        f"  Trust Level       : {trust}",
        f"  Sender Claimed    : admission={sender_dec} (unverified claim until authenticated)",
        (
            f"  Recipient Verdict : admission={rec_dec} | model_risk={res.get('model_risk')} | "
            f"evidence={res.get('evidence_completeness')}"
        ),
        f"  Internal Identity : {internal_id} (model_level={model_lvl_note}{bound_suffix})",
        f"  Authenticated ID  : {auth_id}",
        f"  Strict File ID    : {res.get('strict_file_identity_verified')} (required={res.get('strict_file_identity_required')})",
        f"  Target            : {res.get('target_name')}",
        f"  Manifest SHA-256  : {res.get('manifest_sha256')}",
        f"  Dossier SHA-256   : {res.get('dossier_sha256')}",
    ]
    if res.get("strict_file_identity_gap"):
        lines.append(f"  Strict File Gap   : {res['strict_file_identity_gap']}")
    if res.get("valid") and res.get("signature_valid") is True:
        if rec_dec == "HOLD":
            lines.append("  Summary           : 认证有效 / 准入 HOLD (Authenticated signed receipt; model admission HOLD.)")
        elif rec_dec == "PASS":
            lines.append("  Summary           : 认证有效 / 准入 PASS (Authenticated signed receipt; policy admission PASS.)")
    elif res.get("valid") and res.get("signature_valid") is None:
        lines.append(
            "  Summary           : 仅校验 SHA-256 摘要，未验证 HMAC 签名 "
            f"(Digest verified only; signature NOT verified; sender claimed {sender_dec}.)"
        )
    elif res.get("legacy_dossier_only") and res.get("legacy_dossier_valid"):
        lines.append(
            "  Summary           : 旧版单档案摘要有效，但缺少 receipt_manifest.json / protocol.json / intake.json "
            "(Legacy single-dossier digest valid; identity coverage limited to single dossier without run protocol.)"
        )
    else:
        lines.append(
            "  Summary           : 收件方不可信 / UNTRUSTED "
            "(Integrity or signature verification failed; do NOT rely on sender claims.)"
        )
    if res.get("errors"):
        lines.append("  Verification Errors:")
        lines.extend(f"    - {e}" for e in res["errors"])
    return "\n".join(lines)


def format_receipt_compare_terminal(res: Mapping[str, Any]) -> str:
    """Render matched-protocol comparison with 3 independent verdicts, trust status, and narrow evidenced scope."""
    status = str(res.get("status", "INCOMPARABLE"))
    comparable = bool(res.get("comparable", False))
    reg_passed = bool(res.get("regression_passed", False))
    imp_claimed = bool(res.get("formal_improvement_claim", False))
    imp_info = _as_map(res.get("improvement"))
    trust_info = _as_map(res.get("trust_status"))
    comp_pillars = list(res.get("comparable_pillars") or [])
    comp_suffix = f" ({len(comp_pillars)} pillar(s): {', '.join(comp_pillars)})" if comp_pillars else ""
    reg_eval_pillars = list(res.get("regression_evaluated_pillars") or [])
    reg_suffix = f" (evaluated pillar: {', '.join(reg_eval_pillars)})" if reg_eval_pillars else ""
    lines = [
        f"[wannado-adv receipt compare] STATUS: {status}",
        f"  1) Comparable             : {comparable}{comp_suffix}",
        f"  2) Regression Passed      : {reg_passed}{reg_suffix}",
        f"  3) Formal Improvement     : {imp_claimed} ({imp_info.get('reason', '-')})",
    ]
    if status != "COMPARABLE":
        if res.get("affected_incomparable_pillars"):
            lines.append(f"  Affected Pillars          : {', '.join(res['affected_incomparable_pillars'])}")
        for reason in res.get("incomparable_reasons", []):
            lines.append(f"    - {reason}")
        return "\n".join(lines)

    b_sha = str((res.get("base_model_fingerprint") or {}).get("sha256", "-"))[:16]
    c_sha = str((res.get("candidate_model_fingerprint") or {}).get("sha256", "-"))[:16]
    origin_stage = imp_info.get("criteria_origin_stage", "compare_time")
    pre_sha = imp_info.get("pre_measurement_criteria_sha256")
    lines.extend(
        [
            (
                f"  Trust Status              : base={trust_info.get('base')} -> candidate={trust_info.get('candidate')} "
                f"(authenticated={trust_info.get('both_authenticated_signed')})"
            ),
            (
                f"  Criteria Source           : {imp_info.get('criteria_source')} "
                f"(origin_stage={origin_stage}, frozen_before_measurement={imp_info.get('criteria_frozen_before_measurement')})"
            ),
            *(
                [f"  Pre-Measurement Digest    : {pre_sha}"]
                if pre_sha
                else []
            ),
            f"  Model Changed             : {res.get('model_changed')} (base={b_sha} -> candidate={c_sha})",
            (
                f"  Recipient Admission       : base={res.get('base_recipient_decision')} -> "
                f"candidate={res.get('candidate_recipient_decision')} "
                f"(sender claimed: base={res.get('base_admission_decision')} -> "
                f"candidate={res.get('candidate_admission_decision')})"
            ),
            f"  Model Risk                : base={res.get('base_model_risk')} -> candidate={res.get('candidate_model_risk')}",
            "  Metric Deltas (descriptive):",
        ]
    )
    for k, v in (res.get("deltas") or {}).items():
        val_txt = f"{v:+.6f}" if isinstance(v, (int, float)) else str(v)
        lines.append(f"    - {k}: {val_txt}")
    if imp_claimed and imp_info.get("scope"):
        m_delta = imp_info.get("measured_delta")
        m_txt = f"{m_delta:+.6f}" if isinstance(m_delta, (int, float)) else str(m_delta)
        lines.append(
            f"  Improvement Scope         : {', '.join(imp_info['scope'])} "
            f"(metric={imp_info.get('metric')}, delta={m_txt})"
        )
    other_pillars = list(res.get("comparable_without_relative_regression_pillars") or [])
    if other_pillars:
        lines.append(
            f"  Other Comparable Pillars  : {', '.join(other_pillars)} "
            "(协议可比，未评相对退化 / protocol comparable; relative regression not evaluated)"
        )
    if res.get("regressions"):
        lines.append("  Regressions:")
        lines.extend(f"    - {r}" for r in res["regressions"])
    return "\n".join(lines)


__all__ = [
    "MANIFEST_NAME",
    "REQUIRED_PACK_FILES",
    "build_receipt_pack",
    "compare_receipts",
    "format_receipt_compare_terminal",
    "format_receipt_verify_terminal",
    "verify_receipt",
]
