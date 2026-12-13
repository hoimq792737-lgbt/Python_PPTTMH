"""Cấu hình đường dẫn tự động để pytest chạy độc lập từ bất kỳ thư mục nào."""

from __future__ import annotations

from pathlib import Path
import sys

# Thêm thư mục cha chứa ch4_probability vào sys.path để import ch4_probability.src.* luôn hoạt động
# dù người dùng đứng trong ch4_probability/ hay đứng ở thư mục gốc repo GitHub bất kỳ.
_PARENT_ROOT = str(Path(__file__).resolve().parents[2])
if _PARENT_ROOT not in sys.path:
    sys.path.insert(0, _PARENT_ROOT)
