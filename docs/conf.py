"""Sphinx configuration for the TurboMACE documentation."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import re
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


def _public_api_source_targets(app, doctree):
    """Keep viewcode backlinks valid for objects re-exported by turbomace.

    The API uses the convenient top-level names, while a source module can also
    document helpers under its defining name. Sphinx viewcode uses one module
    prefix for all backlinks in that source page. Expose both anchor spellings
    on the same API signature, without duplicating the object documentation.
    """
    from sphinx import addnodes

    for signature in doctree.findall(addnodes.desc_signature):
        module = signature.get("module", "")
        fullname = signature.get("fullname", "")
        target = None
        if module == "turbomace":
            # Only API pages need the package, which autodoc has already imported.
            import turbomace

            obj = getattr(turbomace, fullname.partition(".")[0], None)
            defining_module = getattr(obj, "__module__", None)
            if defining_module and defining_module != module:
                target = f"{defining_module}.{fullname}"
        elif module.startswith("turbomace.pimd."):
            # A source module can include public re-exports and helpers documented
            # under their submodule. Viewcode can use the public prefix for both.
            target = f"turbomace.pimd.{fullname}"
        if target and target not in signature["ids"] and target not in doctree.ids:
            signature["ids"].append(target)
            doctree.ids[target] = signature


def _repository_links(app, docname, source):
    """Render report links inline and use the index pages' lists for navigation."""
    # The same relative links open the checked-in benchmark tables on GitHub.
    source[0] = re.sub(
        r"^\[[^\]]+\]\(((?:\.\./)?_generated/[\w-]+\.md)\)$",
        r"```{include} \1\n:relative-images:\n```",
        source[0],
        flags=re.M,
    )
    if docname.rsplit("/", 1)[-1] != "index" and docname != "reference/api":
        return
    entries = re.findall(r"^- \[([^\]]+)\]\(([^()#:]+)\.(?:md|rst)\)$", source[0], re.M)
    if entries:
        targets = "\n".join(f"{title} <{path}>" for title, path in entries)
        source[0] += f"\n```{{toctree}}\n:hidden:\n:maxdepth: 1\n\n{targets}\n```\n"


def setup(app):
    app.connect("autodoc-process-signature", _constructor_signature)
    app.connect("source-read", _repository_links)
    app.connect("doctree-read", _public_api_source_targets)
