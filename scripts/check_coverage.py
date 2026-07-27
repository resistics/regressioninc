#!/usr/bin/env python3
"""Run branch coverage over source tests and authoritative Sphinx doctests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

try:
    from scripts.check_documentation import prepare_output, sphinx_command
except ModuleNotFoundError:  # Direct execution adds scripts/, not its parent.
    from check_documentation import prepare_output, sphinx_command

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCTEST_OUTPUT = PROJECT_ROOT / ".artifacts" / "hardening" / "coverage" / "doctest"


def coverage_commands(output_dir: Path) -> list[list[str]]:
    """Return commands for the reproducible combined coverage report."""
    sphinx = sphinx_command("doctest", output_dir)
    covered_sphinx = [
        sys.executable,
        "-m",
        "coverage",
        "run",
        "--branch",
        "--append",
        *sphinx[1:],
    ]
    return [
        [sys.executable, "-m", "coverage", "erase"],
        [
            sys.executable,
            "-m",
            "coverage",
            "run",
            "--branch",
            "-m",
            "pytest",
        ],
        covered_sphinx,
        [sys.executable, "-m", "coverage", "report"],
        [sys.executable, "-m", "coverage", "html"],
        [sys.executable, "-m", "coverage", "xml"],
    ]


def main() -> int:
    """Execute tests and Sphinx doctests under the coverage gate."""
    prepare_output(DOCTEST_OUTPUT)
    try:
        for command in coverage_commands(DOCTEST_OUTPUT):
            print(f"$ {' '.join(command)}", flush=True)
            subprocess.run(  # noqa: S603 - commands contain fixed project values.
                command,
                cwd=PROJECT_ROOT,
                check=True,
            )
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"Coverage check failed: {error}", file=sys.stderr)
        return 1
    print("Coverage check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
