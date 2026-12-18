"""Reference implementation for PTB-XL five-label ECG classification."""

import os

# Conda environments can load Intel OpenMP through MKL and PyTorch simultaneously.
# This compatibility switch prevents a duplicate-runtime abort on Windows.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from .constants import LABEL_NAMES

__all__ = ["LABEL_NAMES"]

