"""Output manifest generation interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from utils import get_logger


@dataclass(frozen=True, slots=True)
class OutputManifest:
    """Placeholder manifest for generated project assets."""

    output_path: Path
    assets: tuple[Path, ...] = ()


class ManifestGenerator:
    """Builds a machine-readable manifest of generated assets."""

    def __init__(self) -> None:
        self._logger = get_logger(__name__)

    def generate(self, output_path: Path) -> OutputManifest:
        """Create an output manifest.

        TODO: Serialize artifact metadata, provenance, and verification results.
        """
        self._logger.info("Manifest generation requested for: %s", output_path)
        return OutputManifest(output_path=output_path)
