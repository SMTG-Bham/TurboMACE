"""Sphinx configuration for the TurboMACE documentation."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys

# The package lives under python/; the documentation build does not need the
# compiled extension because autodoc mocks it below.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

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
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_design",
    "sphinxcontrib.mermaid",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "myst-nb",
    ".ipynb": "myst-nb",
}
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "_generated"]  # _generated: included pages

myst_heading_anchors = 3
myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "fieldlist",
    "substitution",
    "tasklist",
]
nb_execution_mode = "off"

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

mermaid_version = "11.4.1"


def _public_api_source_targets(app, doctree):
    """Keep viewcode backlinks valid for objects re-exported by turbomace.

    The API uses the convenient top-level names, while a source module can also
    document helpers under its defining name. Sphinx viewcode uses one module
    prefix for all backlinks in that source page. Expose both anchor spellings
    on the same API signature, without duplicating the object documentation.
    """
    from sphinx import addnodes

    for signature in doctree.findall(addnodes.desc_signature):
        if signature.get("module") != "turbomace":
            continue
        # Only autodoc API pages need the package; ordinary guide pages must
        # work in the documentation-only environment without native modules.
        import turbomace

        fullname = signature.get("fullname", "")
        obj = getattr(turbomace, fullname.partition(".")[0], None)
        defining_module = getattr(obj, "__module__", None)
        if defining_module and defining_module != "turbomace":
            target = f"{defining_module}.{fullname}"
            if target not in signature["ids"] and target not in doctree.ids:
                signature["ids"].append(target)
                doctree.ids[target] = signature


def setup(app):
    app.connect("doctree-read", _public_api_source_targets)
