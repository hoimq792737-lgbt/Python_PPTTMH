"""mlmath – thư viện toán cho Máy học tự cài đặt (Chương 1: Ma trận – Định thức)."""

from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)

from .ch1 import *  # noqa: F401,F403
from .ch1 import __all__  # noqa: F401

__version__ = "1.0.0"
