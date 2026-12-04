"""Tiện ích dùng chung cho các ví dụ: nạp mlmath (kể cả khi chưa cài) và in ma trận."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
try:
    import mlmath  # noqa: F401
except ImportError:  # chưa `pip install -e .` ⇒ dùng trực tiếp thư mục src
    sys.path.insert(0, str(ROOT / "src"))
    import mlmath  # noqa: F401


def fmt(M, digits: int = 4) -> str:
    """Định dạng ma trận gọn để in."""
    arr = np.asarray(M)
    if arr.dtype.kind in "fc":
        arr = arr + 0.0  # đổi -0.0 thành 0.0
    return np.array2string(arr, precision=digits, suppress_small=True, floatmode="maxprec_equal")


def header(title: str) -> None:
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)
