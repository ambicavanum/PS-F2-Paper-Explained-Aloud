"""Narration-to-content alignment interface."""

from __future__ import annotations

from dataclasses import dataclass

from utils import get_logger


@dataclass(frozen=True, slots=True)
class AlignmentResult:
    """Placeholder timing data for narration alignment."""

    timestamps: tuple[float, ...] = ()


class AlignmentService:
    """Aligns generated narration with source content."""

    def __init__(self) -> None:
        self._logger = get_logger(__name__)

    def align(self, narration: str, audio_duration_seconds: float) -> AlignmentResult:
        """Generate timing alignment for narration.

        TODO: Produce word- and section-level alignment metadata.
        """
        self._logger.info("Narration alignment requested.")
        return AlignmentResult()
