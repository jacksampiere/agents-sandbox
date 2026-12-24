"""Put ``src/`` on ``sys.path`` so tests can ``import leadshift``.

The project uses a ``src/`` layout with ``[tool.uv] package = false``, mirroring the sibling.
"""

import sys
from pathlib import Path

_SRC = Path(__file__).parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
