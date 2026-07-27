(release-verification)=
# Release verification

This checklist verifies a local candidate. It does not authorise changing the
version, tagging, publishing, or remote repository configuration.

Start from a reviewed worktree and verify dependency metadata:

```console
uv lock --check
uv sync --locked --all-groups
```

Run source quality, tests, coverage, and documentation:

```console
uv run --locked --no-sync ruff format --check regressioninc tests scripts
uv run --locked --no-sync ruff check regressioninc tests scripts
uv run --locked --no-sync pydoclint --config=pyproject.toml regressioninc
uv run --locked --no-sync pyrefly check --min-severity warn
uv run --locked --no-sync pytest
uv run --locked --no-sync python scripts/check_coverage.py
uv run --locked --no-sync python scripts/check_documentation.py
```

Then verify dependency floors, known vulnerabilities, packaging boundaries,
and artifacts:

```console
uv run --locked --no-sync python scripts/check_minimum_dependencies.py
uv run --locked --no-sync python scripts/audit_dependencies.py
uv run --locked --no-sync python scripts/check_no_legacy_packaging.py
uv build --no-sources
```

Inspect the wheel and source archive. The wheel must include `py.typed` and
must not include tests, documentation support, or `regressioninc.testing`.
Smoke tests must import the built distribution outside the source checkout.

## Owner follow-ups

- Update Resistics from `model.coef` to `model.coef_` before using a candidate
  with the hardened estimator API.
- Select a future version only after that integration boundary is verified.
- Protect release tags and the publishing environment before invoking Trusted
  Publishing.
- Publishing, tagging, and remote configuration remain explicit owner actions.
