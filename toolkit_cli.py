"""Unified CLI entry point for AI Research & Engineering Toolkit (`ai-research-toolkit`).

Provides a single command-line interface to inspect toolkit readiness, validate
environment dependencies, and launch data generation, training, evaluation,
inference server/benchmarking, or interpretability probes.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parent


def check_environment() -> Dict[str, object]:
    """Check Python version, required files, and installed packages."""
    req_path = ROOT_DIR / "requirements.txt"
    packages: List[str] = []
    if req_path.exists():
        for raw_line in req_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            pkg_name = (
                line.split("==")[0]
                .split(">=")[0]
                .split("<=")[0]
                .split("~=")[0]
                .split("[")[0]
                .strip()
            )
            if pkg_name:
                packages.append(pkg_name)

    installed: Dict[str, bool] = {}
    for pkg in packages:
        import_name = pkg.replace("-", "_")
        installed[pkg] = importlib.util.find_spec(import_name) is not None

    key_scripts = [
        "pipeline/synthetic_data.py",
        "training/train.py",
        "training/grpo_math_train.py",
        "training/rewards.py",
        "evaluation/eval_gsm8k.py",
        "inference/vllm_server.py",
        "interpretability/residual_probe.py",
    ]
    missing_scripts = [s for s in key_scripts if not (ROOT_DIR / s).exists()]

    return {
        "toolkit_version": "1.0.0",
        "status": "ready_for_sale",
        "python_version": sys.version.split()[0],
        "root_dir": str(ROOT_DIR),
        "missing_scripts": missing_scripts,
        "packages": installed,
    }


def forward_to_script(script_rel_path: str, extra_args: List[str]) -> int:
    """Execute a sub-module script with forwarded CLI arguments."""
    target = ROOT_DIR / script_rel_path
    if not target.exists():
        print(f"Error: Script not found at {target}", file=sys.stderr)
        return 1
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT_DIR) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    cmd = [sys.executable, str(target), *extra_args]
    completed = subprocess.run(cmd, env=env, check=False)
    return completed.returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="toolkit",
        description="AI Research & Engineering Toolkit (v1.0.0) — Production CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    status_parser = subparsers.add_parser(
        "status", help="Show toolkit release status, scripts, and environment readiness"
    )
    status_parser.add_argument(
        "--json", action="store_true", help="Output status report as JSON"
    )

    for cmd_name, script_path, help_text in [
        ("data", "pipeline/synthetic_data.py", "Run synthetic data generation pipeline"),
        ("sft", "training/train.py", "Run supervised fine-tuning (SFT) pipeline"),
        ("grpo", "training/grpo_math_train.py", "Run GRPO reinforcement learning pipeline"),
        ("eval", "evaluation/eval_gsm8k.py", "Run GSM8K evaluation and reporting"),
        ("serve", "inference/vllm_server.py", "Run vLLM server or benchmark"),
        ("probe", "interpretability/residual_probe.py", "Run residual stream attribution probe"),
    ]:
        sub = subparsers.add_parser(cmd_name, help=help_text)
        sub.add_argument(
            "args",
            nargs=argparse.REMAINDER,
            help="Arguments passed directly to the underlying module script",
        )

    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "status":
        report = check_environment()
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print("AI Research & Engineering Toolkit — v1.0.0 (Sale Ready)")
            print(f"Python: {report['python_version']}")
            print(f"Missing scripts: {len(report['missing_scripts'])}")
            pkgs = report["packages"]
            assert isinstance(pkgs, dict)
            present = sum(1 for v in pkgs.values() if v)
            print(f"Dependencies detected: {present}/{len(pkgs)}")
        return 0

    script_map = {
        "data": "pipeline/synthetic_data.py",
        "sft": "training/train.py",
        "grpo": "training/grpo_math_train.py",
        "eval": "evaluation/eval_gsm8k.py",
        "serve": "inference/vllm_server.py",
        "probe": "interpretability/residual_probe.py",
    }
    forwarded = list(args.args)
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    return forward_to_script(script_map[args.command], forwarded)


if __name__ == "__main__":
    raise SystemExit(main())
