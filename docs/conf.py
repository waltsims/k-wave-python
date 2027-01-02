# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

from kwave import __version__

project = "k-Wave-python"
copyright = "2024, Walter Simson, Farid Yagubbayli"
author = "Walter Simson, Farid Yagubbayli"
version = __version__

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.githubpages",
    "sphinx_toolbox.code",
    "sphinx_copybutton",
    "sphinx.ext.coverage",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_mdinclude",
    "sphinx.ext.extlinks",  # Enables :ghfile: external links
]

# Provide a simple GitHub branch/sha fallback for linking to example files.
# Priority: explicit override via _GITHUB_BRANCH →
#           READTHEDOCS_GIT_IDENTIFIER (commit) →
#           READTHEDOCS_GIT_BRANCH / GITHUB_REF_NAME →
#           "master".
import os


def _detect_current_branch() -> str:
    """Return a branch/commit identifier for GitHub links with minimal logic.

    Order: _GITHUB_BRANCH override → READTHEDOCS_GIT_IDENTIFIER (commit) →
    READTHEDOCS_GIT_BRANCH / GITHUB_REF_NAME → "master".
    """
    return (
        os.getenv("_GITHUB_BRANCH")
        or os.getenv("READTHEDOCS_GIT_IDENTIFIER")
        or os.getenv("READTHEDOCS_GIT_BRANCH")
        or os.getenv("GITHUB_REF_NAME")
        or "master"
    )


_GITHUB_BRANCH = _detect_current_branch()

# Define an extlink so we can write :ghfile:`examples/foo.py` in .rst/.md
extlinks = {
    "ghfile": (
        f"https://github.com/waltsims/k-wave-python/blob/{_GITHUB_BRANCH}/%s",
        "%s",  # pass-through caption
    ),
    "ghdir": (
        f"https://github.com/waltsims/k-wave-python/tree/{_GITHUB_BRANCH}/%s",
        "%s",
    ),
}

source_suffix = [".rst", ".md"]
templates_path = ["_templates"]
exclude_patterns = [
    "README.md",
    "porting-plan.md",
    "kwave.reconstruction.converter.rst",
    "kwave.reconstruction.shifted_transform.rst",
    "_build",
    "Thumbs.db",
    ".DS_Store",
]

language = "en"

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output
html_theme = "furo"
html_theme_options = {
    "source_repository": "https://github.com/waltsims/k-wave-python",
    "source_branch": _GITHUB_BRANCH,
    "source_directory": "docs/",
}

html_static_path = ["_static"]
html_css_files = ["custom.css"]

# -- Options for todo extension ----------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/extensions/todo.html#configuration

todo_include_todos = True

# -- Options for autodoc ----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/extensions/autodoc.html#configuration

# Automatically extract typehints when specified and place them in
# descriptions of the relevant function/method.
autodoc_typehints = "description"

# Don't show class signature with the class' name.
autodoc_class_signature = "separated"

# Remove module name from object names
add_module_names = False


def _generate_figures(app):
    """Run every docs/_figures/*_figure.py script before the build reads sources."""
    import subprocess
    import sys
    import time
    from pathlib import Path

    figures = Path(app.confdir) / "_figures"
    started = time.perf_counter()
    for script in sorted(figures.glob("*_figure.py")):
        subprocess.run([sys.executable, str(script)], check=True)
    print(f"generated docs figures in {time.perf_counter() - started:.1f}s")


def setup(app):
    app.connect("builder-inited", _generate_figures)
