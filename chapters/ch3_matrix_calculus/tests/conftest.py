"""Tự động nạp thư mục src/ của Chương 3 để pytest chạy độc lập từ mọi vị trí."""

from pathlib import Path
import sys

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
