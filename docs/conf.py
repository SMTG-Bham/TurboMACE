"""Sphinx configuration for the TurboMACE documentation."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import re
import sys

from sphinx.ext.viewcode import viewcode_anchor
from sphinx.transforms.post_transforms import SphinxPostTransform

# The package lives under python/; the documentation build does not need the
# compiled extension because autodoc mocks it below.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "_ext"))

project = "TurboMACE"
author = "TurboMACE contributors"
copyright = "2026, TurboMACE contributors"

try:
    release = version("turbomace")
except PackageNotFoundError:  # not installed (Read the Docs): read pyproject.toml
    import tomllib

    release = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())[
        "project"]["version"]
version = release

extensions = [
    "api_coverage",
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "_generated", "development/*-wip.md"]  # _generated: included pages

myst_heading_anchors = 3
myst_enable_extensions = [
    "amsmath",
    "dollarmath",
    "colon_fence",
    "deflist",
    "fieldlist",
    "substitution",
    "tasklist",
]

autosummary_generate = True
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "member-order": "bysource",
    "show-inheritance": True,
}
autodoc_typehints = "description"
autodoc_mock_imports = [
    "turbomace._core",
    "ase",
    "e3nn",
    "mace",
    "safetensors",
    "torch",
    "torch_sim",
    "vesin",
]
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_use_ivar = True  # "Attributes" sections as fields, so dataclass fields are not described twice

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_title = f"TurboMACE {release}"
html_theme_options = {
    "logo": {
        "image_light": "_static/logo/turbomace.svg",
        "image_dark": "_static/logo/turbomace-dark.svg",
        "alt_text": "TurboMACE home",
    },
    "navbar_start": ["navbar-logo"],
    "navbar_center": ["navbar-nav"],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "navbar_persistent": ["search-button-field"],
    "header_links_before_dropdown": 6,
    "show_toc_level": 2,
    "secondary_sidebar_items": ["page-toc", "edit-this-page"],
    "use_edit_page_button": True,
    "pygments_light_style": "tango",
    "pygments_dark_style": "monokai",
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/SMTG-Bham/TurboMACE",
            "icon": "fa-brands fa-github",
            "type": "fontawesome",
        }
    ],
}
html_context = {
    "github_user": "SMTG-Bham",
    "github_repo": "TurboMACE",
    "github_version": "main",
    "doc_path": "docs",
}


def _constructor_signature(app, what, name, obj, options, signature, return_annotation):
    """Use the package constructor when autodoc picks a mocked base class's generic signature."""
    if what == "class" and signature == "(*args, **kwargs)" and "__init__" in vars(obj):
        from sphinx.util.inspect import signature as inspect_signature, stringify_signature

        init = inspect_signature(obj.__init__, bound_method=True)
        return stringify_signature(init, show_annotation=False), return_annotation


class SourceBacklinks(SphinxPostTransform):
    """Give each API signature the backlink used by its highlighted source page."""

    # Run after all modules have been read, before Sphinx turns the source anchors into links.
    default_priority = 99

    def run(self, **kwargs):
        for link in self.document.findall(viewcode_anchor):
            module = link["reftarget"].removeprefix("_modules/").replace("/", ".")
            # Viewcode chooses a single import path for all objects in a source file,
            # even when some of them are documented through public re-exports.
            _, _, _, prefix = self.env._viewcode_modules[module]
            target = f"{prefix}.{link['refid']}"
            if target not in self.document.ids:
                link.parent["ids"].append(target)
                self.document.ids[target] = link.parent


def _repository_links(app, docname, source):
    """Render report links inline and use the index pages' lists for navigation."""
    # The same relative links open the checked-in benchmark tables on GitHub.
    source[0] = re.sub(
        r"^\[[^\]]+\]\(((?:\.\./)?_generated/[\w-]+\.md)\)$",
        r"```{include} \1\n:relative-images:\n```",
        source[0],
        flags=re.M,
    )
    if docname == "reference/api":
        prefix = r"^## "
    elif docname.rsplit("/", 1)[-1] == "index":
        prefix = r"^- "
    else:
        return
    entries = re.findall(prefix + r"\[([^\]]+)\]\(([^()#:]+)\.(?:md|rst)\)$", source[0], re.M)
    if entries:
        targets = "\n".join(f"{title} <{path}>" for title, path in entries)
        source[0] += f"\n```{{toctree}}\n:hidden:\n:maxdepth: 1\n\n{targets}\n```\n"


def _api_page_navigation(app, pagename, templatename, context, doctree):
    # Keep the current class's methods available as the reader scrolls.
    if pagename.startswith("reference/modules/"):
        context["theme_show_toc_level"] = 1


def setup(app):
    app.connect("html-page-context", _api_page_navigation)
    app.connect("autodoc-process-signature", _constructor_signature)
    app.connect("source-read", _repository_links)
    app.add_post_transform(SourceBacklinks)
