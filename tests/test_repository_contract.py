"""Tests for maintained documentation and packaging boundaries."""

import ast
import re
from pathlib import Path

import pytest

from scripts.check_documentation import OUTPUT_MARKER, claim_output_root, sphinx_command

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEGACY_DIRECTIVE = re.compile(r"^\s*\.\.\s+[A-Za-z0-9_-]+::", re.MULTILINE)


def test_documentation_uses_only_myst_sources() -> None:
    """Reject authored RST and legacy directive syntax."""
    maintained = [
        *(PROJECT_ROOT / "docs").rglob("*"),
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "CHANGELOG.md",
    ]
    assert not [path for path in maintained if path.suffix == ".rst"]
    findings = []
    for path in maintained:
        if path.suffix != ".md":
            continue
        content = path.read_text(encoding="utf-8")
        if LEGACY_DIRECTIVE.search(content) or "```{eval-rst}" in content:
            findings.append(path)
    assert not findings


def test_production_docstrings_do_not_use_legacy_directives() -> None:
    """Keep maintained API documentation free of RST directives."""
    findings = []
    for path in (PROJECT_ROOT / "regressioninc").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                continue
            if LEGACY_DIRECTIVE.search(ast.get_docstring(node, clean=False) or ""):
                findings.append((path, getattr(node, "name", path.stem)))
    assert not findings


def test_removed_runtime_testing_package_is_absent() -> None:
    """Keep synthetic data and plotting outside the installed package."""
    assert not (PROJECT_ROOT / "regressioninc" / "testing").exists()
    assert not (PROJECT_ROOT / "examples").exists()


def test_type_baseline_remains_empty() -> None:
    """Reject accepting new type errors into the project baseline."""
    assert (PROJECT_ROOT / "pyrefly-baseline.json").read_text(
        encoding="utf-8"
    ).strip() == "{}"


def test_documentation_commands_are_strict(tmp_path: Path) -> None:
    """Require nitpicky HTML and non-executing validation builders."""
    html = sphinx_command("html", tmp_path)
    doctest = sphinx_command("doctest", tmp_path)
    assert "-n" in html
    assert "-W" in html
    assert "--keep-going" in html
    assert "nb_execution_mode=off" in doctest


def test_documentation_output_requires_ownership(tmp_path: Path) -> None:
    """Refuse to replace an unclaimed generated documentation directory."""
    (tmp_path / "html").mkdir()
    with pytest.raises(RuntimeError, match="unowned"):
        claim_output_root(tmp_path)
    (tmp_path / "html").rmdir()
    claim_output_root(tmp_path)
    assert (tmp_path / OUTPUT_MARKER).is_file()
