import os
import sys

sys.path.insert(0, os.path.abspath('../../src'))

project = 'Christorch'
copyright = '2026, Christoph Barth'
author = 'Christoph Barth'
release = '1.0'

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.napoleon',
    'sphinx.ext.mathjax',
    'sphinx.ext.viewcode',
]

autosummary_generate = True
autodoc_typehints = 'none'
autodoc_member_order = 'bysource'
autodoc_default_options = {
    'members': True,
    'undoc-members': True,
    'show-inheritance': True,
}

# Numpy is the only runtime dependency, but mock kept for docs build robustness.
autodoc_mock_imports = ['numpy']

templates_path = ['_templates']
exclude_patterns = [
    '_build',
    'Thumbs.db',
    '.DS_Store',
]

html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']
