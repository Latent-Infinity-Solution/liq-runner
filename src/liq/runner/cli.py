"""CLI for pipeline spec validation and dry-run output."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from liq.runner.engineering_checks import (
    EngineeringCheckError,
    run_fx_fix_liq_data_fixed_checks,
)
from liq.runner.pipeline_spec import PipelineSpec, compute_config_hash, dry_run_steps


def _load_spec(path: Path) -> PipelineSpec:
    payload = json.loads(path.read_text())
    spec = PipelineSpec.from_dict(payload)
    spec.validate()
    return spec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="liq-runner pipeline tools")
    parser.add_argument("--spec", help="Path to pipeline spec JSON")
    parser.add_argument("--dry-run", action="store_true", help="Print dry-run stage plan")
    parser.add_argument("--print-hash", action="store_true", help="Print config hash")
    parser.add_argument(
        "--fx-fix-liq-data-fixed-checks",
        action="store_true",
        help="Run the fixed FX-Fix LIQ-data checks through the owned runtime",
    )
    parser.add_argument("--runtime-root", type=Path, help="Root of the owned FX-Fix runtime")
    args = parser.parse_args(argv)

    if args.fx_fix_liq_data_fixed_checks:
        if args.spec is not None or args.dry_run or args.print_hash:
            parser.error("FX-Fix checks cannot be combined with pipeline-spec options")
        if args.runtime_root is None:
            parser.error("--runtime-root is required for FX-Fix checks")
        try:
            result = run_fx_fix_liq_data_fixed_checks(args.runtime_root)
        except EngineeringCheckError as exc:
            print(str(exc), file=sys.stderr)
            return 2

        print(
            json.dumps(
                {
                    "attempt_id": result.attempt_id,
                    "checks_outcome": result.checks_outcome,
                    "manifest_sha256": result.manifest_sha256,
                    "process_state": result.process_state,
                    "publication_state": result.publication_state,
                    "receipt_path": str(result.receipt_path),
                    "receipt_sha256": result.receipt_sha256,
                },
                indent=2,
                sort_keys=True,
            )
        )
        if (
            result.process_state == "completed"
            and result.checks_outcome == "passed"
            and result.publication_state == "complete"
        ):
            return 0
        if (
            result.process_state == "completed"
            and result.checks_outcome == "failed"
            and result.publication_state == "complete"
        ):
            return 1
        return 2

    if args.runtime_root is not None:
        parser.error("--runtime-root requires --fx-fix-liq-data-fixed-checks")
    if args.spec is None:
        parser.error("--spec is required unless FX-Fix checks are selected")

    spec_path = Path(args.spec)
    if not spec_path.exists():
        raise FileNotFoundError(f"Spec not found: {spec_path}")
    spec = _load_spec(spec_path)
    output: dict[str, Any] = {"name": spec.name}
    if args.dry_run:
        output["dry_run"] = dry_run_steps(spec)
    if args.print_hash:
        output["config_hash"] = compute_config_hash(spec)
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
