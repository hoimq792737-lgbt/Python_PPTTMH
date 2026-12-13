import sys
from pathlib import Path

_CH5_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _CH5_SRC not in sys.path:
    sys.path.append(_CH5_SRC)
