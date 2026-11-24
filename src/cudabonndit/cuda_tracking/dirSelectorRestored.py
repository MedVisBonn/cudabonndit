"""Compatibility module.

The upstream project had multiple selector variants; some pulled in CuPy.
For cudabonndit we keep the implementation in `dirSelector.py` and expose
this module as a lightweight re-export to avoid any CuPy dependency.
"""

from .dirSelector import *  # noqa: F401,F403
    

    def select(self, possibleDirs, oldDirs):
