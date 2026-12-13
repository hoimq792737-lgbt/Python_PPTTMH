"""Cấu hình pytest cho Chương 2: tự động thêm thư mục `src/` vào `sys.path`."""

from pathlib import Path
import sys

SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
