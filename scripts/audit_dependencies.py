#!/usr/bin/env python3
"""Audit the locked environment for every supported Python minor."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from datetime import date
from pathlib import Path


@dataclass(frozen=True)
class AcceptedRisk:
    """Temporary exception for an advisory without an available fix."""

    advisory: str
    reason: str
    owner: str
    review_by: date


ACCEPTED_RISKS: tuple[AcceptedRisk, ...] = ()
MAX_REVIEW_INTERVAL_DAYS = 90
PYTHON_CLASSIFIER = re.compile(r"^Programming Language :: Python :: (3\.\d+)$")


def supported_pythons(pyproject_path: Path) -> tuple[str, ...]:
    """Return supported Python minors declared by package classifiers."""
    with pyproject_path.open("rb") as stream:
        pyproject = tomllib.load(stream)
    versions = {
        match.group(1)
        for classifier in pyproject["project"].get("classifiers", [])
        if (match := PYTHON_CLASSIFIER.fullmatch(classifier)) is not None
    }
    if not versions:
        raise ValueError("No supported Python minors found in project classifiers")
    return tuple(sorted(versions, key=lambda value: tuple(map(int, value.split(".")))))


def accepted_risk_arguments(today: date) -> list[str]:
    """Validate temporary accepted risks and return their uv arguments."""
    arguments: list[str] = []
    seen: set[str] = set()
    for risk in ACCEPTED_RISKS:
        if risk.advisory in seen:
            raise ValueError(f"Duplicate accepted-risk advisory: {risk.advisory}")
        if not all((risk.advisory.strip(), risk.reason.strip(), risk.owner.strip())):
            raise ValueError("Accepted risks require an ID, reason, and owner")
        if risk.review_by < today:
            raise ValueError(f"Accepted risk {risk.advisory} has expired")
        if (risk.review_by - today).days > MAX_REVIEW_INTERVAL_DAYS:
            raise ValueError(
                f"Accepted risk {risk.advisory} must be reviewed within "
                f"{MAX_REVIEW_INTERVAL_DAYS} days"
            )
        seen.add(risk.advisory)
        arguments.extend(("--ignore-until-fixed", risk.advisory))
    return arguments


def main() -> int:
    """Audit each supported locked dependency set through uv and OSV."""
    root = Path(__file__).resolve().parents[1]
    if shutil.which("uv") is None:
        print("uv is required to run the dependency audit", file=sys.stderr)
        return 2
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    try:
        pythons = supported_pythons(root / "pyproject.toml")
        risk_arguments = accepted_risk_arguments(date.today())
        for python in pythons:
            command = [
                "uv",
                "audit",
                "--locked",
                "--python-version",
                python,
                "--preview-features",
                "audit-command",
                *risk_arguments,
            ]
            print(f"$ {' '.join(command)}", flush=True)
            subprocess.run(  # noqa: S603 - command contains fixed project values.
                command,
                cwd=root,
                env=environment,
                check=True,
            )
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Dependency audit failed: {error}", file=sys.stderr)
        return 1
    print(f"Dependency audit passed for Python {', '.join(pythons)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
