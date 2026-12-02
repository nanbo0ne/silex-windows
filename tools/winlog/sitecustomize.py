"""Open dedicated UTF-8 logs when Windows spawns MoET Python processes."""

import os
from pathlib import Path
import sys


def reopen(name):
    path = os.environ.get(f"MOET_PYTHON_{name.upper()}")
    if path:
        log = Path(path).open("a", encoding="utf-8", errors="backslashreplace", buffering=1)
        setattr(sys, name, log)
        setattr(sys, f"__{name}__", log)


reopen("stdout")
reopen("stderr")
