#!/usr/bin/env python3
"""Run the maintained local Sphinx documentation gates."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_ROOT / "docs" / "source"
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT / ".artifacts" / "hardening" / "documentation" / "gate"
)
OUTPUT_MARKER = ".regressioninc-documentation-gate"


def sphinx_command(builder: str, output_dir: Path) -> list[str]:
    """Return the strict Sphinx command for one validation builder."""
    command = [
        sys.executable,
        "-m",
        "sphinx",
        "-W",
        "--keep-going",
        "-b",
        builder,
        "-E",
    ]
    if builder == "html":
        command.insert(3, "-n")
    else:
        command.extend(("-D", "nb_execution_mode=off"))
    command.extend((str(SOURCE_DIR), str(output_dir)))
    return command


def prepare_output(output_dir: Path) -> None:
    """Replace a generated output directory below an already claimed root."""
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)


def claim_output_root(output_root: Path) -> None:
    """Claim a root before allowing its generated subdirectories to reset."""
    output_root.mkdir(parents=True, exist_ok=True)
    marker = output_root / OUTPUT_MARKER
    if marker.exists():
        return
    owned_names = ("html", "doctest", "linkcheck")
    conflicts = [name for name in owned_names if (output_root / name).exists()]
    if conflicts:
        raise RuntimeError(
            f"Refusing to replace unowned documentation output: {conflicts}"
        )
    marker.write_text("Owned by scripts/check_documentation.py\n", encoding="utf-8")


def run_sphinx(builder: str, output_dir: Path, environment: dict[str, str]) -> None:
    """Run one strict Sphinx builder in a clean generated directory."""
    prepare_output(output_dir)
    command = sphinx_command(builder, output_dir)
    print(f"$ {' '.join(command)}", flush=True)
    subprocess.run(  # noqa: S603 - command is built from fixed project values.
        command,
        cwd=PROJECT_ROOT,
        env=environment,
        check=True,
    )


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse the selected documentation check and output location."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "check",
        choices=("build", "links"),
        default="build",
        nargs="?",
        help="run HTML/doctest checks or the networked external-link check",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="directory that owns disposable Sphinx validation output",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run strict documentation builds or the explicit external-link check."""
    arguments = parse_args(argv)
    output_root = arguments.output_root.resolve()
    environment = os.environ.copy()
    environment.setdefault("MPLBACKEND", "Agg")
    environment.setdefault("MPLCONFIGDIR", str(output_root / "matplotlib"))
    try:
        claim_output_root(output_root)
        if arguments.check == "links":
            run_sphinx("linkcheck", output_root / "linkcheck", environment)
        else:
            run_sphinx("html", output_root / "html", environment)
            run_sphinx("doctest", output_root / "doctest", environment)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Documentation check failed: {error}", file=sys.stderr)
        return 1
    print(f"Documentation {arguments.check} check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
