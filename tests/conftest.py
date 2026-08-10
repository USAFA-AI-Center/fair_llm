"""Test bootstrap for editable-source runs.

Some CI runners invoke pytest with a working directory that does not put the
repository root on sys.path.  Keep the suite runnable both after `pip install -e .`
and directly from a source checkout.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest_plugins = ["tests.modules.agent.conftest"]
