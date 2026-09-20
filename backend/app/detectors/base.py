"""
Base detector interface and contracts.
"""
from abc import ABC, abstractmethod
from typing import List
import pandas as pd
from backend.app.models.schemas import DetectionResult


class BaseDetector(ABC):
    """Abstract base class for all anomaly detectors."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Name of the detector."""
        pass

    @abstractmethod
    def detect(self, df: pd.DataFrame) -> List[DetectionResult]:
        """
        Run detection on transaction DataFrame and return DetectionResult objects.
        """
        pass
