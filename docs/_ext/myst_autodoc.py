"""Allow standard Sphinx autodoc to render docstrings inside MyST pages."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from docutils import nodes
from docutils.parsers.rst import Parser, directives
from myst_parser.parsers.sphinx_ import MystParser
from sphinx.util.docutils import SphinxDirective, new_document

if TYPE_CHECKING:
    from sphinx.application import Sphinx


class MystDocstringDirective(SphinxDirective):
    """Parse an autodoc-generated directive body as MyST."""

    has_content = True
    required_arguments = 0
    optional_arguments = 0
    final_argument_whitespace = False
    option_spec: ClassVar[dict[str, Any]] = {}

    def run(self) -> list[nodes.Node]:
        """Render nested MyST content in the active Sphinx environment."""
        source, _ = self.get_source_info()
        source_path = source.partition(":docstring of ")[0]
        document = new_document(source_path, self.state.document.settings)
        MystParser().parse("\n".join(self.content), document)
        return list(document.children)


class MystAutoModuleDirective(SphinxDirective):
    """Expose standard autodoc module generation through a MyST directive."""

    has_content = False
    required_arguments = 1
    optional_arguments = 0
    final_argument_whitespace = False
    option_spec: ClassVar[dict[str, Any]] = {
        "members": directives.flag,
        "show-inheritance": directives.flag,
        "undoc-members": directives.flag,
    }

    def run(self) -> list[nodes.Node]:
        """Run standard automodule inside an RST document container."""
        source, _ = self.get_source_info()
        input_lines = [f".. automodule:: {self.arguments[0]}"]
        input_lines.extend(f"   :{name}:" for name in self.options)
        document = new_document(source, self.state.document.settings)
        Parser().parse("\n".join(input_lines), document)
        return list(document.children)


def wrap_myst_docstring(
    _app: Sphinx,
    _what: str,
    _name: str,
    _obj: object,
    _options: object,
    lines: list[str],
) -> None:
    """Wrap generated autodoc content in the nested MyST directive."""
    if lines:
        lines[:] = [".. myst-docstring::", "", *(f"   {line}" for line in lines)]


def setup(app: Sphinx) -> dict[str, bool]:
    """Register the MyST docstring and module directives."""
    app.add_directive("myst-docstring", MystDocstringDirective)
    app.add_directive("myst-automodule", MystAutoModuleDirective)
    app.connect("autodoc-process-docstring", wrap_myst_docstring)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
