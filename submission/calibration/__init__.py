"""Reusable calibration data and activation-observation utilities."""

from .dataset import load_calibration_texts
from .hooks import ActivationRecorder, ActivationSummary

__all__ = ["ActivationRecorder", "ActivationSummary", "load_calibration_texts"]
