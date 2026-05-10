"""Add the vendored 3rd_party/ tree to sys.path so `import cubercnn` works.

Import this module before any `from cubercnn...` import. Importing it has the
single side effect of prepending <repo>/3rd_party to sys.path (idempotent).
"""

import os
import sys

_THIRD_PARTY = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "3rd_party")
)

if _THIRD_PARTY not in sys.path:
    sys.path.insert(0, _THIRD_PARTY)
