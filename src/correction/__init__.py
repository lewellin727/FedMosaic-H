"""Correction core with explicit training and reliability entrypoints."""

from .operator import Adapter, Correction
from .model import CorrectionModel

__all__ = [
    'Adapter',
    'Correction',
    'CorrectionModel',
]
