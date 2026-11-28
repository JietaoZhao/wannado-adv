"""CLI subcommands for asset intake, policy review, and portable signed receipts."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


def add_product_commands(sub: argparse._SubParsersAction[Any]) -> None:
    """Register `intake`, `review`, and `receipt` subcommands on the main CLI parser."""
    # intake
    p_in = sub.add_parser(
        "intake",
        help="Onboard a local TorchScript/ONNX model and fixed samples, verify clean forward parity, and write intake.json.",
    )
    p_in.add_argument("target", help="Model file (.pt/.onnx) or drop directory containing a single model.")
    p_in.add_argument("--samples", required=True, help="Fixed evaluation samples (.npz/.npy/.pt).")
    p_in.add_argument("--out", required=True, dest="out_dir", help="Output directory for intake.json.")
    p_in.add_argument("--reference-outputs", default=None, dest="reference_outputs", help="Optional reference outputs (.npy/.npz/.pt) for parity check.")
    p_in.add_argument("--preprocessing", default=None, help="Optional preprocessing JSON (mean/std or DRL obs_rms_state).")
    p_in.add_argument("--atol", type=float, default=1e-5)
    p_in.add_argument("--rtol", type=float, default=1e-4)
    p_in.add_argument("--device", default="cpu")
    p_in.add_argument("--json", action="store_true", dest="as_json")

    # review
    p_rev = sub.add_parser(
        "review",
        help="Review existing verification evidence against a release policy and emit decision.json (+ review.html).",
    )
    p_rev.add_argument("run_path", help="Verification output directory or conformity_dossier.json path.")
    p_rev.add_argument("--policy", default=None, help="Optional release policy JSON (default: all 4 pillars required).")
    p_rev.add_argument("--intake", default=None, help="Optional intake.json to verify customer asset identity binding.")
    p_rev.add_argument("--out", default=None, dest="out_dir", help="Output directory for decision.json and review.html (defaults to run_path dir).")
    p_rev.add_argument("--pack-out", default=None, dest="pack_out", help="Optional destination to also write a portable signed receipt pack.")
    p_rev.add_argument("--key-env", default=None, dest="key_env", help="Environment variable holding optional HMAC verification/signing secret.")
    p_rev.add_argument("--require-signature", action="store_true", dest="require_signature")
    p_rev.add_argument("--require-asset-identity", action="store_true", dest="require_asset_identity")
    p_rev.add_argument("--require-file-identity", action="store_true", dest="require_file_identity")
    p_rev.add_argument("--json", action="store_true", dest="as_json")

    # receipt (pack / verify / compare)
    p_rcpt = sub.add_parser(
        "receipt",
        help="Package, verify, and compare portable offline signed security receipt packs.",
    )
    rcpt_sub = p_rcpt.add_subparsers(dest="receipt_command", required=True)

    p_pack = rcpt_sub.add_parser("pack", help="Assemble a self-contained portable signed receipt pack.")
    p_pack.add_argument("run_dir", help="Completed verify output directory containing dossier, SARIF, protocol, TeX, BibTeX.")
    p_pack.add_argument("--out", required=True, dest="out_dir", help="New directory for the portable receipt pack.")
    p_pack.add_argument("--policy", default=None, help="Optional release policy JSON.")
    p_pack.add_argument("--protocol", default=None, help="Optional explicit protocol.json path.")
    p_pack.add_argument("--intake", default=None, help="Optional intake.json to bundle into the pack.")
    p_pack.add_argument("--require-asset-identity", action="store_true", dest="require_asset_identity")
    p_pack.add_argument("--require-file-identity", action="store_true", dest="require_file_identity")
    p_pack.add_argument("--key-env", default=None, dest="key_env", help="Environment variable holding optional HMAC signing key.")
    p_pack.add_argument("--json", action="store_true", dest="as_json")

    p_ver = rcpt_sub.add_parser("verify", help="Verify a portable receipt pack offline after move/rename.")
    p_ver.add_argument("pack_dir", help="Portable receipt pack directory.")
    p_ver.add_argument("--key-env", default=None, dest="key_env", help="Environment variable holding shared HMAC key.")
    p_ver.add_argument("--require-signature", action="store_true", dest="require_signature")
    p_ver.add_argument("--require-asset-identity", action="store_true", dest="require_asset_identity")
    p_ver.add_argument("--require-file-identity", action="store_true", dest="require_file_identity")
    p_ver.add_argument("--json", action="store_true", dest="as_json")

    p_cmp = rcpt_sub.add_parser("compare", help="Compare two verified receipt packs strictly under identical protocols.")
    p_cmp.add_argument("base_pack", help="Baseline receipt pack directory.")
    p_cmp.add_argument("candidate_pack", help="Candidate receipt pack directory.")
    p_cmp.add_argument("--key-env", default=None, dest="key_env", help="Environment variable holding shared HMAC key.")
    p_cmp.add_argument("--require-signature", action="store_true", dest="require_signature")
    p_cmp.add_argument("--require-asset-identity", action="store_true", dest="require_asset_identity")
    p_cmp.add_argument("--require-file-identity", action="store_true", dest="require_file_identity")
    p_cmp.add_argument("--max-robust-regression", type=float, default=0.02, dest="max_robust_regression")
    p_cmp.add_argument("--max-clean-regression", type=float, default=0.02, dest="max_clean_regression")
    p_cmp.add_argument("--improvement-metric", default=None, dest="improvement_metric")
    p_cmp.add_argument("--min-gain", type=float, default=None, dest="min_gain")
    p_cmp.add_argument("--json", action="store_true", dest="as_json")


def _resolve_key(key_env: str | None) -> tuple[str | None, str | None]:
    if not key_env:
        return None, None
    val = os.environ.get(key_env)
    if not val:
        return None, f"Environment variable '{key_env}' is not set or empty."
    return val, None


def run_product_command(args: argparse.Namespace) -> int | None:
    """Handle `intake`, `review`, and `receipt` subcommands; return None if not handled."""
    if args.command == "intake":
        from wannado.adv.workspace.intake import format_intake_terminal, inspect_assets

        receipt = inspect_assets(
            args.target,
            args.samples,
            reference_outputs=args.reference_outputs,
            preprocessing=args.preprocessing,
            out_dir=args.out_dir,
            atol=args.atol,
            rtol=args.rtol,
            device=args.device,
        )
        print(json.dumps(receipt, indent=2, ensure_ascii=False) if args.as_json else format_intake_terminal(receipt))
        return 0 if receipt["intake_status"] == "READY" else 2

    if args.command == "review":
        from wannado.adv.reporter.receipt import build_receipt_pack
        from wannado.adv.reporter.review import format_review_terminal, review_evidence

        key, key_err = _resolve_key(args.key_env)
        if key_err is not None:
            print(json.dumps({"error": key_err}) if args.as_json else key_err, file=sys.stderr)
            return 2
        run_p = Path(args.run_path).resolve()
        target_dir = run_p if run_p.is_dir() else run_p.parent
        is_sealed_pack = (target_dir / "receipt_manifest.json").is_file()
        if args.out_dir:
            out_p: Path | None = Path(args.out_dir).resolve()
            if out_p == target_dir and is_sealed_pack:
                err_msg = (
                    "Refusing to overwrite decision.json/review.html inside a sealed receipt pack; "
                    "pass a separate --out directory."
                )
                print(json.dumps({"error": err_msg}) if args.as_json else f"review failed: {err_msg}", file=sys.stderr)
                return 2
        elif is_sealed_pack:
            # Never mutate a sealed receipt pack in place when viewing with `wannado-adv review`.
            out_p = None
        else:
            out_p = target_dir
        try:
            decision = review_evidence(
                run_p,
                policy=args.policy,
                intake=args.intake,
                out_dir=out_p,
                signing_key=key,
                require_signature=args.require_signature,
                require_asset_identity=args.require_asset_identity,
                require_file_identity=args.require_file_identity,
            )
            if args.pack_out:
                pack_info = build_receipt_pack(
                    run_p if run_p.is_dir() else run_p.parent,
                    args.pack_out,
                    policy=args.policy,
                    signing_key=key,
                    intake_path=args.intake,
                    require_asset_identity=args.require_asset_identity,
                    require_file_identity=args.require_file_identity,
                )
                decision["receipt_pack"] = pack_info
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"error": str(exc)}) if args.as_json else f"review failed: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(decision, indent=2, ensure_ascii=False) if args.as_json else format_review_terminal(decision))
        return 0 if decision["admission_decision"] == "PASS" else 1

    if args.command == "receipt":
        from wannado.adv.reporter.receipt import (
            build_receipt_pack,
            compare_receipts,
            format_receipt_compare_terminal,
            format_receipt_verify_terminal,
            verify_receipt,
        )

        key, key_err = _resolve_key(args.key_env)
        if key_err is not None:
            print(json.dumps({"error": key_err}) if args.as_json else key_err, file=sys.stderr)
            return 2

        if args.receipt_command == "pack":
            try:
                res = build_receipt_pack(
                    args.run_dir,
                    args.out_dir,
                    policy=args.policy,
                    protocol=args.protocol,
                    signing_key=key,
                    intake_path=args.intake,
                    require_asset_identity=args.require_asset_identity,
                    require_file_identity=args.require_file_identity,
                )
            except Exception as exc:  # noqa: BLE001
                print(json.dumps({"error": str(exc)}) if args.as_json else f"receipt pack failed: {exc}", file=sys.stderr)
                return 2
            if args.as_json:
                print(json.dumps(res, indent=2, ensure_ascii=False))
            else:
                print(
                    f"[wannado-adv receipt pack] PACKAGED -> {res['pack_dir']} "
                    f"(admission={res['admission_decision']}, signed={res['signed']}, "
                    f"identity={res['identity_coverage']}, "
                    f"manifest_sha256={res['manifest_sha256'][:16]}...)"
                )
            return 0

        if args.receipt_command == "verify":
            raw = verify_receipt(
                args.pack_dir,
                signing_key=key,
                require_signature=args.require_signature,
                require_asset_identity=args.require_asset_identity,
                require_file_identity=args.require_file_identity,
            )
            public = {k: v for k, v in raw.items() if not k.startswith("_")}
            print(json.dumps(public, indent=2, ensure_ascii=False) if args.as_json else format_receipt_verify_terminal(public))
            gate_ok = bool(public["valid"]) and (
                not args.require_file_identity or bool(public.get("strict_file_identity_verified"))
            )
            return 0 if gate_ok else 1

        if args.receipt_command == "compare":
            imp_crit: dict[str, Any] | None = None
            if args.improvement_metric is not None or args.min_gain is not None:
                imp_crit = {}
                if args.improvement_metric is not None:
                    imp_crit["metric"] = args.improvement_metric
                if args.min_gain is not None:
                    imp_crit["min_gain"] = args.min_gain
            res = compare_receipts(
                args.base_pack,
                args.candidate_pack,
                signing_key=key,
                require_signature=args.require_signature,
                require_asset_identity=args.require_asset_identity,
                require_file_identity=args.require_file_identity,
                max_robust_regression=args.max_robust_regression,
                max_clean_regression=args.max_clean_regression,
                improvement_criteria=imp_crit,
            )
            print(json.dumps(res, indent=2, ensure_ascii=False) if args.as_json else format_receipt_compare_terminal(res))
            if res["status"] == "INCOMPARABLE":
                return 2
            if res["status"] != "COMPARABLE":
                return 1
            return 0 if res.get("regression_passed") else 1

    return None


__all__ = ["add_product_commands", "run_product_command"]
