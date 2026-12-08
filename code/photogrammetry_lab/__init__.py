"""Photogrammetric geometry and experiments for CGEO7004 at UFPR."""

import sys as _sys

_ipython = _sys.modules.get("IPython")
if _ipython is not None and getattr(_ipython.get_ipython(), "kernel", None) is not None:
    from .notebook_display import _bind_legacy_plotting

    _bind_legacy_plotting()
