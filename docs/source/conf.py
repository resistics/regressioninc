"""Sphinx configuration for the RegressionInC documentation."""

from __future__ import annotations

import sys
from pathlib import Path

import regressioninc

sys.path.insert(0, str(Path(__file__).parents[1]))

project = "RegressionInC"
copyright = "2022, Neeraj Shah"
author = "Neeraj Shah"
release = regressioninc.__version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.doctest",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinxext.opengraph",
    "myst_nb",
    "_ext.myst_autodoc",
]

exclude_patterns: list[str] = []
templates_path: list[str] = []

autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_undoc_members = False
nitpicky = True
nitpick_ignore_regex = [
    (
        "py:class",
        r"(?:Any|NumericArray|numpy\.ndarray|numpy\.dtype|"
        r"numpy\._typing\._array_like\.NDArray)",
    ),
]

copybutton_prompt_text = r">>> |\.\.\. |\$ |In \[\d*\]: | {2,5}\.\.\.: "
copybutton_prompt_is_regexp = True
myst_enable_extensions = ["fieldlist"]
myst_ref_domains = ["std", "py"]
nb_execution_mode = "force"
nb_execution_timeout = 120
nb_execution_raise_on_error = True

html_theme = "furo"
html_theme_options = {"navigation_with_keys": True}
