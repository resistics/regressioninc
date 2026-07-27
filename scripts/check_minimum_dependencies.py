#!/usr/bin/env python3
"""Test declared dependency floors using an isolated installed wheel."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

PACKAGE_NAME = re.compile(r"^\s*([A-Za-z0-9_.-]+)(?:\[[^]]+\])?(.*)$")
COMPILED_REQUIREMENT = re.compile(r"^([A-Za-z0-9_.-]+)==([^\s;]+)")
LOWER_BOUND = re.compile(r"(?:^|,)\s*>=\s*([^,;\s]+)")
CHECKED_GROUPS = ("tests",)


def normalized_name(name: str) -> str:
    """Return the canonical comparison spelling for a distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def run(command: list[str], *, cwd: Path, environment: dict[str, str]) -> None:
    """Run one visible compatibility command and require success."""
    print(f"$ {' '.join(command)}", flush=True)
    subprocess.run(  # noqa: S603 - argv contains fixed or temporary paths.
        command,
        cwd=cwd,
        env=environment,
        check=True,
    )


def declared_floors(pyproject_path: Path) -> dict[str, str]:
    """Return runtime and test dependency lower bounds."""
    with pyproject_path.open("rb") as stream:
        pyproject = tomllib.load(stream)
    requirements = list(pyproject["project"]["dependencies"])
    groups = pyproject.get("dependency-groups", {})
    for group in CHECKED_GROUPS:
        requirements.extend(groups.get(group, []))

    floors = {}
    for requirement in requirements:
        match = PACKAGE_NAME.match(requirement)
        if match is None:
            raise ValueError(f"Unable to parse direct requirement: {requirement}")
        name, specifier = match.groups()
        lower_bound = LOWER_BOUND.search(specifier)
        if lower_bound is None:
            raise ValueError(
                f"Direct requirement has no testable >= floor: {requirement}"
            )
        floors[normalized_name(name)] = lower_bound.group(1)
    return floors


def compiled_versions(requirements_path: Path) -> dict[str, str]:
    """Read exact versions from a uv-compiled requirements file."""
    versions = {}
    for line in requirements_path.read_text(encoding="utf-8").splitlines():
        match = COMPILED_REQUIREMENT.match(line)
        if match is not None:
            versions[normalized_name(match.group(1))] = match.group(2)
    return versions


def verify_floors(pyproject_path: Path, requirements_path: Path) -> dict[str, str]:
    """Require every checked direct dependency to resolve at its floor."""
    floors = declared_floors(pyproject_path)
    resolved = compiled_versions(requirements_path)
    mismatches = [
        f"{name}: declared {floor}, resolved {resolved.get(name, 'missing')}"
        for name, floor in sorted(floors.items())
        if resolved.get(name) != floor
    ]
    if mismatches:
        raise RuntimeError(
            "Declared dependency floors did not resolve exactly:\n  "
            + "\n  ".join(mismatches)
        )
    return {name: resolved[name] for name in sorted(floors)}


def one_wheel(directory: Path) -> Path:
    """Return the sole wheel in a build directory."""
    wheels = list(directory.glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected one wheel in {directory}, got {wheels}")
    return wheels[0]


def parse_args() -> argparse.Namespace:
    """Parse the interpreter used for the minimum dependency check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--python",
        default="3.11",
        help="Python interpreter or version passed to uv (default: 3.11)",
    )
    return parser.parse_args()


def main() -> int:
    """Build, install, and exercise the declared dependency-floor environment."""
    arguments = parse_args()
    root = Path(__file__).resolve().parents[1]
    if shutil.which("uv") is None:
        print("uv is required to run the dependency-floor check", file=sys.stderr)
        return 2

    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    try:
        with tempfile.TemporaryDirectory(prefix="regressioninc-minimum-") as temporary:
            work = Path(temporary)
            dist = work / "dist"
            requirements = work / "requirements.txt"
            virtual_environment = work / "venv"
            run(
                [
                    "uv",
                    "build",
                    "--wheel",
                    "--no-sources",
                    "--python",
                    arguments.python,
                    "--out-dir",
                    str(dist),
                    str(root),
                ],
                cwd=work,
                environment=environment,
            )
            run(
                [
                    "uv",
                    "pip",
                    "compile",
                    str(root / "pyproject.toml"),
                    "--group",
                    "tests",
                    "--resolution",
                    "lowest-direct",
                    "--python",
                    arguments.python,
                    "--no-sources",
                    "--output-file",
                    str(requirements),
                    "--no-header",
                    "--no-annotate",
                ],
                cwd=root,
                environment=environment,
            )
            versions = verify_floors(root / "pyproject.toml", requirements)
            print("Verified declared floors:")
            for name, resolved_version in versions.items():
                print(f"  {name}=={resolved_version}")

            run(
                ["uv", "venv", "--python", arguments.python, str(virtual_environment)],
                cwd=work,
                environment=environment,
            )
            environment_python = virtual_environment / "bin" / "python"
            if os.name == "nt":
                environment_python = virtual_environment / "Scripts" / "python.exe"
            run(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    str(environment_python),
                    "--requirements",
                    str(requirements),
                    "--strict",
                ],
                cwd=work,
                environment=environment,
            )
            wheel = one_wheel(dist)
            run(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    str(environment_python),
                    "--no-deps",
                    str(wheel),
                    "--strict",
                ],
                cwd=work,
                environment=environment,
            )
            run(
                ["uv", "pip", "check", "--python", str(environment_python)],
                cwd=work,
                environment=environment,
            )
            smoke_test = (
                "from pathlib import Path; import numpy as np, regressioninc; "
                f"root=Path({str(root)!r}); "
                "package=Path(regressioninc.__file__).resolve(); "
                "assert root not in package.parents, package; "
                "x=np.array([[1.0], [2.0]]); y=np.array([2.0, 4.0]); "
                "model=regressioninc.LeastSquares().fit(x, y); "
                "assert np.allclose(model.coef_, [2.0]); print(package)"
            )
            run(
                [str(environment_python), "-c", smoke_test],
                cwd=work,
                environment=environment,
            )
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Dependency-floor check failed: {error}", file=sys.stderr)
        return 1

    print("Dependency-floor check passed using an installed wheel")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
