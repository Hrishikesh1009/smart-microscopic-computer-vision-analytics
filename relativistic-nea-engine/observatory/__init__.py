"""Observatory: pick a body, then track, analyse, predict and check it for
anomalies, with a to-scale 3-D view. Run with `python -m observatory`."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "python", ROOT / "analysis", ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
