"""Raw, block-level PDF extraction using PyMuPDF."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import fitz

from config import Settings, get_settings
from utils import configure_logging, get_logger


class PdfProcessingError(Exception):
    """Raised when a PDF cannot be safely processed."""


@dataclass(frozen=True, slots=True)
class TextBlock:
    """Text extracted from a single PDF block in native extraction order."""

    block_id: str
    page_number: int
    text: str
    bbox: list[float]
    block_type: int | None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "block_id": self.block_id,
            "page_number": self.page_number,
            "text": self.text,
            "bbox": self.bbox,
            "block_type": self.block_type,
        }


@dataclass(frozen=True, slots=True)
class ExtractedImage:
    """Metadata for one embedded image occurrence on a page."""

    image_id: str
    page_number: int
    bbox: list[float] | None
    width: int | None
    height: int | None
    extension: str | None
    saved_path: str | None
    xref: int | None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "image_id": self.image_id,
            "page_number": self.page_number,
            "bbox": self.bbox,
            "width": self.width,
            "height": self.height,
            "extension": self.extension,
            "saved_path": self.saved_path,
            "xref": self.xref,
        }


@dataclass(frozen=True, slots=True)
class PageExtraction:
    """Raw extraction output for one PDF page."""

    page_number: int
    width: float
    height: float
    text_blocks: tuple[TextBlock, ...] = ()
    images: tuple[ExtractedImage, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "page_number": self.page_number,
            "width": self.width,
            "height": self.height,
            "text_blocks": [block.to_dict() for block in self.text_blocks],
            "images": [image.to_dict() for image in self.images],
        }


@dataclass(frozen=True, slots=True)
class ProcessedPdf:
    """Serializable raw extraction result for a PDF document."""

    source_path: Path
    paper: str
    title: str | None
    page_count: int
    metadata: dict[str, str]
    pages: tuple[PageExtraction, ...] = ()
    extracted_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return the raw PDF extraction payload for JSON serialization."""
        return {
            "paper": self.paper,
            "title": self.title,
            "page_count": self.page_count,
            "metadata": self.metadata,
            "pages": [page.to_dict() for page in self.pages],
        }


class PdfProcessor:
    """Extract raw PDF blocks and embedded images without reordering content."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._logger = get_logger(__name__)

    def process(self, pdf_path: Path | str) -> ProcessedPdf:
        """Extract metadata, blocks, and embedded images from a PDF.

        Blocks retain PyMuPDF's native order. Reading-order recovery, OCR, and
        figure classification are intentionally outside this Phase 2 extractor.

        Raises:
            PdfProcessingError: If the input cannot be opened as a valid PDF.
        """
        source_path = self._validate_pdf_path(pdf_path)
        image_directory = self._settings.images_dir / source_path.stem
        image_directory.mkdir(parents=True, exist_ok=True)

        try:
            with fitz.open(source_path) as document:
                page_count = document.page_count
                metadata = self._normalise_metadata(document.metadata)
                title = metadata.get("title") or None
                self._logger.info(
                    "PDF opened: %s (%d pages)", source_path.name, page_count
                )

                pages = tuple(
                    self._extract_page(document, page, image_directory)
                    for page in document
                )
        except (fitz.FileDataError, OSError, RuntimeError) as error:
            self._logger.exception("PDF extraction failed for %s", source_path)
            raise PdfProcessingError(
                f"Could not extract PDF '{source_path.name}': {error}"
            ) from error

        text_block_count = sum(len(page.text_blocks) for page in pages)
        image_count = sum(len(page.images) for page in pages)
        self._logger.info(
            "Raw extraction complete: %s; text_blocks=%d; images=%d",
            source_path.name,
            text_block_count,
            image_count,
        )
        return ProcessedPdf(
            source_path=source_path,
            paper=source_path.name,
            title=title,
            page_count=page_count,
            metadata=metadata,
            pages=pages,
        )

    def save_raw_json(self, result: ProcessedPdf) -> Path:
        """Save raw extraction output as UTF-8 JSON and return its path."""
        self._settings.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = self._settings.output_dir / f"{result.source_path.stem}_raw.json"

        try:
            with output_path.open("w", encoding="utf-8") as output_file:
                json.dump(result.to_dict(), output_file, ensure_ascii=False, indent=2)
                output_file.write("\n")
        except OSError as error:
            self._logger.exception("Could not write raw JSON: %s", output_path)
            raise PdfProcessingError(f"Could not write raw JSON: {error}") from error

        self._logger.info("Raw JSON saved: %s", output_path)
        return output_path

    def _validate_pdf_path(self, pdf_path: Path | str) -> Path:
        """Validate and resolve a local PDF path."""
        source_path = Path(pdf_path).expanduser()
        if not source_path.is_file():
            raise PdfProcessingError(f"PDF file does not exist: {source_path}")
        if source_path.suffix.lower() != ".pdf":
            raise PdfProcessingError(f"Expected a .pdf file: {source_path.name}")
        return source_path.resolve()

    def _extract_page(
        self,
        document: fitz.Document,
        page: fitz.Page,
        image_directory: Path,
    ) -> PageExtraction:
        """Extract one page while preserving native PyMuPDF block order."""
        page_number = page.number + 1
        text_blocks = self._extract_text_blocks(page, page_number)
        images = self._extract_images(document, page, page_number, image_directory)
        return PageExtraction(
            page_number=page_number,
            width=float(page.rect.width),
            height=float(page.rect.height),
            text_blocks=tuple(text_blocks),
            images=tuple(images),
        )

    def _extract_text_blocks(
        self,
        page: fitz.Page,
        page_number: int,
    ) -> list[TextBlock]:
        """Extract text blocks in the raw order returned by PyMuPDF."""
        blocks: list[TextBlock] = []
        try:
            raw_blocks = page.get_text("blocks")
        except RuntimeError as error:
            self._logger.exception("Text extraction failed on page %d", page_number)
            return blocks

        for raw_block in raw_blocks:
            block_type = int(raw_block[6]) if len(raw_block) > 6 else None
            text = str(raw_block[4]) if len(raw_block) > 4 else ""
            if block_type not in (None, 0) or not text.strip():
                continue

            block_number = len(blocks) + 1
            blocks.append(
                TextBlock(
                    block_id=f"p{page_number}_b{block_number:03d}",
                    page_number=page_number,
                    text=text,
                    bbox=[float(value) for value in raw_block[:4]],
                    block_type=block_type,
                )
            )
        return blocks

    def _extract_images(
        self,
        document: fitz.Document,
        page: fitz.Page,
        page_number: int,
        image_directory: Path,
    ) -> list[ExtractedImage]:
        """Extract embedded images and any available placement rectangles."""
        images: list[ExtractedImage] = []
        try:
            image_references = page.get_images(full=True)
        except RuntimeError as error:
            self._logger.exception("Image discovery failed on page %d", page_number)
            return images

        for reference in image_references:
            xref = int(reference[0]) if reference else None
            rectangles = self._image_rectangles(page, xref, page_number)
            placements: Sequence[fitz.Rect | None] = rectangles or (None,)

            for rectangle in placements:
                image_number = len(images) + 1
                image_id = f"p{page_number}_img{image_number:03d}"
                images.append(
                    self._save_image(
                        document=document,
                        image_id=image_id,
                        page_number=page_number,
                        xref=xref,
                        rectangle=rectangle,
                        image_directory=image_directory,
                    )
                )
        return images

    def _image_rectangles(
        self,
        page: fitz.Page,
        xref: int | None,
        page_number: int,
    ) -> list[fitz.Rect]:
        """Return image placement rectangles when PyMuPDF can provide them."""
        if not xref:
            return []
        try:
            return list(page.get_image_rects(xref))
        except RuntimeError:
            self._logger.warning(
                "Image bounding box unavailable on page %d for xref %d",
                page_number,
                xref,
            )
            return []

    def _save_image(
        self,
        document: fitz.Document,
        image_id: str,
        page_number: int,
        xref: int | None,
        rectangle: fitz.Rect | None,
        image_directory: Path,
    ) -> ExtractedImage:
        """Extract one image resource to disk when possible."""
        bbox = self._rectangle_to_bbox(rectangle)
        if not xref:
            return ExtractedImage(
                image_id=image_id,
                page_number=page_number,
                bbox=bbox,
                width=None,
                height=None,
                extension=None,
                saved_path=None,
                xref=xref,
            )

        try:
            image_data = document.extract_image(xref)
            extension = str(image_data.get("ext", "bin")).lower()
            if not extension.isalnum():
                extension = "bin"
            output_path = image_directory / f"{image_id}.{extension}"
            output_path.write_bytes(image_data["image"])
            return ExtractedImage(
                image_id=image_id,
                page_number=page_number,
                bbox=bbox,
                width=self._optional_int(image_data.get("width")),
                height=self._optional_int(image_data.get("height")),
                extension=extension,
                saved_path=str(output_path),
                xref=xref,
            )
        except (KeyError, OSError, RuntimeError) as error:
            self._logger.exception(
                "Image extraction failed on page %d for xref %d",
                page_number,
                xref,
            )
            return ExtractedImage(
                image_id=image_id,
                page_number=page_number,
                bbox=bbox,
                width=None,
                height=None,
                extension=None,
                saved_path=None,
                xref=xref,
            )

    @staticmethod
    def _normalise_metadata(metadata: dict[str, Any] | None) -> dict[str, str]:
        """Convert PyMuPDF metadata values into JSON-safe strings."""
        return {
            str(key): str(value)
            for key, value in (metadata or {}).items()
            if value is not None
        }

    @staticmethod
    def _rectangle_to_bbox(rectangle: fitz.Rect | None) -> list[float] | None:
        """Convert a PyMuPDF rectangle to a JSON-safe bounding box."""
        if rectangle is None:
            return None
        return [rectangle.x0, rectangle.y0, rectangle.x1, rectangle.y1]

    @staticmethod
    def _optional_int(value: object) -> int | None:
        """Return an integer when an extraction field has a numeric value."""
        return int(value) if value is not None else None


def main() -> int:
    """Run raw extraction from the command line."""
    parser = argparse.ArgumentParser(description="Extract raw blocks and images from a PDF.")
    parser.add_argument("pdf_path", type=Path, help="Path to the source PDF file.")
    arguments = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level, settings.logs_dir)
    processor = PdfProcessor(settings)

    try:
        result = processor.process(arguments.pdf_path)
        json_path = processor.save_raw_json(result)
    except PdfProcessingError as error:
        logging.getLogger(__name__).error("Extraction failed: %s", error)
        return 1

    text_block_count = sum(len(page.text_blocks) for page in result.pages)
    image_count = sum(len(page.images) for page in result.pages)
    print(
        f"Extracted {result.paper}: pages={result.page_count}, "
        f"text_blocks={text_block_count}, images={image_count}\n"
        f"Raw JSON: {json_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
