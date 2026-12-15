"""Single command surface for CHOREO deployment; hardware imports are lazy."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
from deploy.config import DEFAULT_CONFIG, load_config
from deploy.contracts import PROTOCOL
from deploy.io import write_json


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m deploy",
        description="CHOREO G1 deployment: offline preparation and explicit SDK2 execution",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser(
        "check", help="audit profile paths, hashes, environments and hardware blockers"
    )
    check.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    check.add_argument("--output", type=Path)
    status = sub.add_parser(
        "tracker-status", help="show all project Trackers and current SDK2 adapter coverage"
    )
    status.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    status.add_argument("--output", type=Path)
    inspect = sub.add_parser(
        "inspect-recording", help="validate recorded sensors without inference"
    )
    inspect.add_argument("recording", type=Path)
    inspect.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    inspect.add_argument("--output", type=Path)
    receive = sub.add_parser(
        "capture-state", help="subscribe to SDK2 LowState only; never take control"
    )
    receive.add_argument("--interface", required=True)
    receive.add_argument("--domain-id", type=int, required=True)
    receive.add_argument("--seconds", type=float, default=10)
    receive.add_argument("--output-dir", required=True)
    prep = sub.add_parser(
        "prepare", help="freeze planned CHOREO canonical references into a bundle"
    )
    prep.add_argument("--recipe", required=True, type=Path)
    prep.add_argument("--output-dir", required=True, type=Path)
    live = sub.add_parser(
        "run", help="LIVE SDK2 motor control; requires calibrated config and remote arming"
    )
    live.add_argument("--config", required=True, type=Path)
    live.add_argument("--bundle", required=True, type=Path)
    live.add_argument("--output-dir", required=True, type=Path)
    live.add_argument("--protocol", required=True, choices=[PROTOCOL])
    bench = sub.add_parser(
        "validate-policy", help="CPU inference timing on synthetic inputs; no DDS"
    )
    bench.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    bench.add_argument("--protocol", required=True, choices=[PROTOCOL])
    bench.add_argument("--output-dir", type=Path, required=True)
    bench.add_argument("--frames", type=int, default=100)
    pack = sub.add_parser(
        "export", help="copy code/models into a portable directory without source symlinks"
    )
    pack.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    pack.add_argument("--output-dir", required=True, type=Path)
    pack.add_argument("--bundle", type=Path)
    sdk = sub.add_parser(
        "validate-sdk", help="loopback SDK check on a unique diagnostic topic; no robot"
    )
    sdk.add_argument("--output-dir", required=True, type=Path)
    sdk.add_argument("--protocol", required=True, choices=[PROTOCOL])
    sequences = sub.add_parser("sequences", help="list the frozen historical 130 sequence IDs")
    sequences.add_argument("--ids", nargs="*", default=[])
    sub.add_parser("verify-package", help="check package file hashes without DDS or motors")
    numbered = sub.add_parser("run-sequences", help="LIVE numbered SDK2 execution")
    numbered.add_argument("--ids", nargs="*", default=[])
    numbered.add_argument("--all", action="store_true")
    numbered.add_argument("--confirm-each", action="store_true")
    numbered.add_argument("--skip-completed", action="store_true")
    numbered.add_argument("--config", required=True, type=Path)
    numbered.add_argument("--output-root", required=True, type=Path)
    numbered.add_argument("--approved-bundles", type=Path)
    numbered.add_argument("--protocol", required=True, choices=[PROTOCOL])
    return parser


def execute(args):
    if args.command == "verify-package":
        from deploy.historical_sequences import verify_package
        return verify_package()
    if args.command == "sequences":
        from deploy.historical_sequences import list_sequences
        return list_sequences(args.ids)
    if args.command == "run-sequences":
        from deploy.historical_sequences import run_sequences
        return run_sequences(args.ids, args.config, args.output_root,
                             all_sequences=args.all, confirm_each=args.confirm_each,
                             skip_completed=args.skip_completed, protocol=args.protocol,
                             approved_bundles=args.approved_bundles)
    if args.command == "tracker-status":
        from deploy.catalog import tracker_status

        return tracker_status(args.config)
    if args.command == "check":
        from deploy.audit import preflight

        return preflight(args.config)
    if args.command == "prepare":
        from deploy.bundle import prepare

        return str(prepare(args.recipe, args.output_dir))
    if args.command == "export":
        from deploy.package import export_package

        return export_package(args.config, args.output_dir, args.bundle)
    if args.command == "run":
        from deploy.runner import run

        return run(args.config, args.bundle, args.output_dir, args.protocol)
    from deploy import diagnostics

    if args.command == "inspect-recording":
        return diagnostics.inspect_recording(args.recording, load_config(args.config))
    if args.command == "capture-state":
        return diagnostics.capture_state(
            interface=args.interface,
            domain_id=args.domain_id,
            seconds=args.seconds,
            output_dir=args.output_dir,
        )
    if args.command == "validate-policy":
        return diagnostics.validate_policy(args.config, args.output_dir, args.frames)
    if args.command == "validate-sdk":
        return diagnostics.validate_sdk(args.output_dir)
    raise ValueError(f"unknown deployment command: {args.command}")


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        result = execute(args)
        if getattr(args, "output", None):
            write_json(args.output, result)
        print(
            result
            if isinstance(result, str)
            else json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        )
        if isinstance(result, dict) and result.get("resource_status") == "failed":
            return 2
        if args.command == "run-sequences" and any(row["status"] == "failed" for row in result):
            return 2
        return 0
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
        print(f"deployment failed: {exc}", file=sys.stderr)
        return 2
