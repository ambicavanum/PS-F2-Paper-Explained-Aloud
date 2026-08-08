"""Geometry-based layout analysis for raw scientific PDF extraction output."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Mapping, Sequence

from config import Settings, get_settings
from pdf_processor import ProcessedPdf
from utils import configure_logging, get_logger


CAPTION_PATTERN = re.compile(r"^\s*(?:fig(?:ure)?\.?\s*\d+|figure\s*\d+)\s*[:.]", re.I)
TABLE_CAPTION_PATTERN = re.compile(r"^\s*(?:table\s*\d+)\s*[:.]", re.I)


@dataclass(slots=True)
class LayoutBlock:
    """Normalized layout element with preserved source geometry."""

    id: str
    page: int
    type: str
    bbox: list[float]
    text: str
    column: str = "unknown"
    order: int = 0
    source_block_id: str | None = None
    source_image_id: str | None = None

    @property
    def x_center(self) -> float:
        """Return the horizontal midpoint of the block."""
        return (self.bbox[0] + self.bbox[2]) / 2

    @property
    def y_top(self) -> float:
        """Return the top edge of the block."""
        return self.bbox[1]

    @property
    def width(self) -> float:
        """Return the block width."""
        return self.bbox[2] - self.bbox[0]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "id": self.id,
            "page": self.page,
            "type": self.type,
            "bbox": self.bbox,
            "text": self.text,
            "column": self.column,
            "order": self.order,
            "source_block_id": self.source_block_id,
            "source_image_id": self.source_image_id,
        }


@dataclass(frozen=True, slots=True)
class FigureCaptionBinding:
    """A geometry-derived association between an image candidate and caption."""

    figure_id: str
    caption_block_id: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-serializable representation."""
        return {
            "figure_id": self.figure_id,
            "caption_block_id": self.caption_block_id,
        }


@dataclass(frozen=True, slots=True)
class LayoutAnalysis:
    """Predicted layout, reading order, and image-caption associations."""

    paper: str
    pages: tuple[dict[str, Any], ...]
    blocks: tuple[LayoutBlock, ...]
    reading_order: tuple[str, ...]
    figures: tuple[dict[str, Any], ...]
    figure_caption_bindings: tuple[FigureCaptionBinding, ...]
    diagnostics: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable prediction payload."""
        return {
            "paper": self.paper,
            "pages": list(self.pages),
            "blocks": [block.to_dict() for block in self.blocks],
            "reading_order": list(self.reading_order),
            "figures": list(self.figures),
            "figure_caption_bindings": [
                binding.to_dict() for binding in self.figure_caption_bindings
            ],
            "diagnostics": self.diagnostics,
        }


class LayoutAnalyzer:
    """Recover geometry-based reading order without using ground truth."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._logger = get_logger(__name__)

    def analyze(self, document: ProcessedPdf) -> LayoutAnalysis:
        """Analyze an in-memory Phase 2 extraction result."""
        return self.analyze_payload(document.to_dict())

    def analyze_raw_json(self, raw_json_path: Path | str) -> LayoutAnalysis:
        """Load and analyze a Phase 2 raw JSON payload."""
        path = Path(raw_json_path)
        try:
            with path.open("r", encoding="utf-8") as raw_file:
                payload = json.load(raw_file)
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Could not load raw extraction JSON '{path}': {error}") from error
        return self.analyze_payload(payload)

    def analyze_payload(self, payload: Mapping[str, Any]) -> LayoutAnalysis:
        """Analyze raw Phase 2 output using only its extraction geometry."""
        paper = str(payload.get("paper", "unknown.pdf"))
        raw_pages = payload.get("pages")
        if not isinstance(raw_pages, list):
            raise ValueError("Raw extraction payload must contain a 'pages' list.")

        blocks: list[LayoutBlock] = []
        page_summaries: list[dict[str, Any]] = []
        figures: list[dict[str, Any]] = []
        page_widths: dict[int, float] = {}

        for raw_page in raw_pages:
            if not isinstance(raw_page, Mapping):
                continue
            page_number = int(raw_page["page_number"])
            page_width = float(raw_page["width"])
            page_height = float(raw_page["height"])
            page_widths[page_number] = page_width
            page_blocks = self._normalise_text_blocks(raw_page, page_number)
            page_figures = self._normalise_image_blocks(raw_page, page_number)
            page_blocks.extend(page_figures)
            self._classify_columns(page_blocks, page_width)
            blocks.extend(page_blocks)
            figures.extend(self._figure_records(page_figures))
            page_summaries.append(
                {
                    "page_number": page_number,
                    "width": page_width,
                    "height": page_height,
                    "block_count": len(page_blocks),
                }
            )

        ordered_blocks = self._recover_reading_order(blocks)
        for order, block in enumerate(ordered_blocks, start=1):
            block.order = order

        bindings = self._associate_figures_and_captions(
            ordered_blocks,
            page_widths,
        )
        diagnostics = self._build_diagnostics(ordered_blocks, figures, bindings)
        self._logger.info(
            "Layout analysis complete: %s; blocks=%d; figures=%d; bindings=%d",
            paper,
            diagnostics["block_count"],
            diagnostics["figure_count"],
            diagnostics["figure_caption_binding_count"],
        )
        return LayoutAnalysis(
            paper=paper,
            pages=tuple(page_summaries),
            blocks=tuple(ordered_blocks),
            reading_order=tuple(block.id for block in ordered_blocks),
            figures=tuple(figures),
            figure_caption_bindings=tuple(bindings),
            diagnostics=diagnostics,
        )

    def save_layout_json(self, analysis: LayoutAnalysis) -> Path:
        """Write a layout prediction to the configured output directory."""
        self._settings.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = self._settings.output_dir / f"{Path(analysis.paper).stem}_layout.json"
        with output_path.open("w", encoding="utf-8") as output_file:
            json.dump(analysis.to_dict(), output_file, ensure_ascii=False, indent=2)
            output_file.write("\n")
        self._logger.info("Layout JSON saved: %s", output_path)
        return output_path

    def _normalise_text_blocks(
        self,
        raw_page: Mapping[str, Any],
        page_number: int,
    ) -> list[LayoutBlock]:
        """Convert raw text blocks into deterministic layout blocks."""
        normalized: list[LayoutBlock] = []
        for index, raw_block in enumerate(raw_page.get("text_blocks", []), start=1):
            if not isinstance(raw_block, Mapping):
                continue
            text = str(raw_block.get("text", ""))
            source_id = str(raw_block.get("block_id", f"p{page_number}_b{index:03d}"))
            normalized.append(
                LayoutBlock(
                    id=f"block_p{page_number}_{index:03d}",
                    page=page_number,
                    type=self._text_block_type(text),
                    bbox=self._bbox(raw_block.get("bbox")),
                    text=text,
                    source_block_id=source_id,
                )
            )
        return normalized

    def _normalise_image_blocks(
        self,
        raw_page: Mapping[str, Any],
        page_number: int,
    ) -> list[LayoutBlock]:
        """Preserve embedded-image regions as figure candidates for later phases."""
        normalized: list[LayoutBlock] = []
        for index, raw_image in enumerate(raw_page.get("images", []), start=1):
            if not isinstance(raw_image, Mapping) or raw_image.get("bbox") is None:
                continue
            source_id = str(raw_image.get("image_id", f"p{page_number}_img{index:03d}"))
            normalized.append(
                LayoutBlock(
                    id=f"figure_p{page_number}_{index:03d}",
                    page=page_number,
                    type="figure",
                    bbox=self._bbox(raw_image.get("bbox")),
                    text="",
                    source_image_id=source_id,
                )
            )
        return normalized

    @staticmethod
    def _bbox(value: object) -> list[float]:
        """Validate and normalize a four-value bounding box."""
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise ValueError("Layout blocks require a four-value bounding box.")
        if len(value) != 4:
            raise ValueError("Layout blocks require a four-value bounding box.")
        return [float(coordinate) for coordinate in value]

    @staticmethod
    def _text_block_type(text: str) -> str:
        """Classify text only from local caption and heading patterns."""
        if TABLE_CAPTION_PATTERN.match(text):
            return "table_caption"
        if CAPTION_PATTERN.match(text):
            return "caption"
        compact = " ".join(text.split())
        if compact == "Abstract" or (
            len(compact) <= 80
            and "\n" not in text.strip()
            and re.match(r"^(?:\d+(?:\.\d+)*\s+)?[A-Z][A-Za-z0-9 -]+$", compact)
        ):
            return "heading"
        return "text"

    @staticmethod
    def _classify_columns(blocks: Sequence[LayoutBlock], page_width: float) -> None:
        """Assign left, right, or full-width labels from page-relative geometry."""
        midpoint = page_width / 2
        for block in blocks:
            crosses_midpoint = block.bbox[0] < midpoint and block.bbox[2] > midpoint
            centered = abs(block.x_center - midpoint) <= page_width * 0.08
            is_wide = block.width >= page_width * 0.55
            is_centered_banner = centered and block.width >= page_width * 0.35
            if is_wide or (crosses_midpoint and is_centered_banner):
                block.column = "full_width"
            elif block.x_center < midpoint:
                block.column = "left"
            else:
                block.column = "right"

    @staticmethod
    def _recover_reading_order(blocks: Sequence[LayoutBlock]) -> list[LayoutBlock]:
        """Order page regions as full-width bands, then left and right columns."""
        ordered: list[LayoutBlock] = []
        for page_number in sorted({block.page for block in blocks}):
            page_blocks = [block for block in blocks if block.page == page_number]
            full_width = sorted(
                (block for block in page_blocks if block.column == "full_width"),
                key=LayoutAnalyzer._geometry_key,
            )
            column_blocks = [
                block for block in page_blocks if block.column != "full_width"
            ]
            remaining = list(column_blocks)

            for banner in full_width:
                before_banner = [block for block in remaining if block.y_top < banner.y_top]
                ordered.extend(LayoutAnalyzer._order_column_region(before_banner))
                remaining = [block for block in remaining if block.y_top >= banner.y_top]
                ordered.append(banner)
            ordered.extend(LayoutAnalyzer._order_column_region(remaining))
        return ordered

    @staticmethod
    def _order_column_region(blocks: Sequence[LayoutBlock]) -> list[LayoutBlock]:
        """Order an ordinary two-column region left top-to-bottom, then right."""
        left = sorted(
            (block for block in blocks if block.column == "left"),
            key=LayoutAnalyzer._geometry_key,
        )
        right = sorted(
            (block for block in blocks if block.column == "right"),
            key=LayoutAnalyzer._geometry_key,
        )
        unknown = sorted(
            (block for block in blocks if block.column == "unknown"),
            key=LayoutAnalyzer._geometry_key,
        )
        return [*left, *right, *unknown]

    @staticmethod
    def _geometry_key(block: LayoutBlock) -> tuple[float, float, str]:
        """Provide deterministic local geometry ordering."""
        return (block.y_top, block.bbox[0], block.id)

    @staticmethod
    def _figure_records(figure_blocks: Sequence[LayoutBlock]) -> list[dict[str, Any]]:
        """Create explicit candidate-figure records without semantic assumptions."""
        return [
            {
                "figure_id": block.id,
                "page": block.page,
                "bbox": block.bbox,
                "source_image_id": block.source_image_id,
                "candidate": True,
            }
            for block in figure_blocks
        ]

    def _associate_figures_and_captions(
        self,
        blocks: Sequence[LayoutBlock],
        page_widths: Mapping[int, float],
    ) -> list[FigureCaptionBinding]:
        """Match captions to image candidates by page, overlap, and distance."""
        bindings: list[FigureCaptionBinding] = []
        figures_by_page: dict[int, list[LayoutBlock]] = {}
        for figure in (block for block in blocks if block.type == "figure"):
            figures_by_page.setdefault(figure.page, []).append(figure)

        used_figures: set[str] = set()
        captions = [block for block in blocks if block.type == "caption"]
        for caption in captions:
            candidates = [
                figure
                for figure in figures_by_page.get(caption.page, [])
                if figure.id not in used_figures
            ]
            if not candidates:
                continue
            page_width = page_widths[caption.page]
            figure = min(
                candidates,
                key=lambda item: self._caption_distance_score(caption, item, page_width),
            )
            score = self._caption_distance_score(caption, figure, page_width)
            if score <= page_width * 0.75:
                bindings.append(
                    FigureCaptionBinding(
                        figure_id=figure.id,
                        caption_block_id=caption.id,
                    )
                )
                used_figures.add(figure.id)
        return bindings

    @staticmethod
    def _caption_distance_score(
        caption: LayoutBlock,
        figure: LayoutBlock,
        page_width: float,
    ) -> float:
        """Return a lower-is-better figure-caption geometry score."""
        overlap = max(
            0.0,
            min(caption.bbox[2], figure.bbox[2]) - max(caption.bbox[0], figure.bbox[0]),
        )
        minimum_width = max(1.0, min(caption.width, figure.width))
        horizontal_overlap = overlap / minimum_width
        vertical_gap = caption.bbox[1] - figure.bbox[3]
        vertical_penalty = vertical_gap if vertical_gap >= 0 else abs(vertical_gap) * 3
        no_overlap_penalty = page_width if horizontal_overlap == 0 else 0.0
        return vertical_penalty + (1 - horizontal_overlap) * page_width * 0.25 + no_overlap_penalty

    @staticmethod
    def _build_diagnostics(
        blocks: Sequence[LayoutBlock],
        figures: Sequence[Mapping[str, Any]],
        bindings: Sequence[FigureCaptionBinding],
    ) -> dict[str, int]:
        """Summarize the layout prediction without exposing source text in logs."""
        return {
            "block_count": len(blocks),
            "left_column_count": sum(block.column == "left" for block in blocks),
            "right_column_count": sum(block.column == "right" for block in blocks),
            "full_width_count": sum(block.column == "full_width" for block in blocks),
            "caption_count": sum(block.type == "caption" for block in blocks),
            "figure_count": len(figures),
            "figure_caption_binding_count": len(bindings),
        }


def validate_against_ground_truth(
    analysis: LayoutAnalysis,
    ground_truth_path: Path | str,
) -> dict[str, Any]:
    """Compare a completed prediction with ground truth without affecting it."""
    path = Path(ground_truth_path)
    try:
        ground_truth = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return {"available": False, "reason": str(error)}

    paper = next(
        (
            item
            for item in ground_truth.get("papers", [])
            if item.get("file") == analysis.paper
        ),
        None,
    )
    if paper is None:
        return {"available": False, "reason": "No matching paper in ground truth."}

    predicted_text_blocks = [block for block in analysis.blocks if block.type != "figure"]
    page_heights = {
        int(page["page_number"]): float(page["height"])
        for page in analysis.pages
    }
    matches, coordinate_origin = _match_semantic_blocks(
        predicted_text_blocks,
        paper.get("blocks", []),
        page_heights,
    )
    expected_figures = paper.get("figures", [])
    predicted_captions = [block for block in analysis.blocks if block.type == "caption"]
    caption_matches = sum(
        any(
            SequenceMatcher(None, _compact(caption.text), _compact(str(figure.get("caption", "")))).ratio()
            >= 0.75
            for figure in expected_figures
        )
        for caption in predicted_captions
    )
    matched_gt_order = [match for match in matches if match["predicted_block_ids"]]
    inversions = _count_inversions(matched_gt_order)
    order_agreement = _normalized_order_agreement(matched_gt_order, inversions)
    matched_predicted_ids = {
        block_id
        for match in matches
        for block_id in match["predicted_block_ids"]
    }
    ground_truth_order = [
        {
            "gt_block_id": match["gt_block_id"],
            "type": match["type"],
            "page": match["page"],
            "bbox": match["bbox"],
            "text_preview": match["text_preview"],
            "predicted_block_ids": match["predicted_block_ids"],
        }
        for match in matches
    ]
    predicted_order = [
        {
            "predicted_block_id": block.id,
            "type": block.type,
            "column": block.column,
            "bbox": block.bbox,
            "text_preview": _preview(block.text),
        }
        for block in predicted_text_blocks
    ]
    return {
        "available": True,
        "ground_truth_paper_id": paper.get("paper_id"),
        "coordinate_origin_used": coordinate_origin,
        "ground_truth_block_text_available": any(
            bool(block.get("text") or block.get("content"))
            for block in paper.get("blocks", [])
        ),
        "predicted_block_count": len(predicted_text_blocks),
        "ground_truth_block_count": len(paper.get("blocks", [])),
        "matched_ground_truth_block_count": len(matched_gt_order),
        "unmatched_ground_truth_blocks": [
            match["gt_block_id"]
            for match in matches
            if not match["predicted_block_ids"]
        ],
        "predicted_blocks_with_no_ground_truth_match": [
            block.id
            for block in predicted_text_blocks
            if block.id not in matched_predicted_ids
        ],
        "inversions": inversions,
        "reading_order_agreement": order_agreement,
        "predicted_caption_count": len(predicted_captions),
        "ground_truth_figure_count": len(expected_figures),
        "caption_text_matches": caption_matches,
        "predicted_figure_caption_binding_count": len(analysis.figure_caption_bindings),
        "ground_truth_reading_order": ground_truth_order,
        "predicted_text_reading_order": predicted_order,
        "checks": _validation_checks(
            analysis,
            matched_gt_order,
        ),
    }


def _match_semantic_blocks(
    predicted: Sequence[LayoutBlock],
    expected: Sequence[Mapping[str, Any]],
    page_heights: Mapping[int, float],
) -> tuple[list[dict[str, Any]], str]:
    """Match GT semantic regions to one or more raw blocks for validation only."""
    coordinate_origin = _select_ground_truth_origin(predicted, expected, page_heights)
    matches: list[dict[str, Any]] = []
    for index, target in enumerate(expected):
        page = int(target.get("page", -1))
        target_bbox = _normalise_ground_truth_bbox(
            target.get("bbox"),
            page_heights.get(page),
            coordinate_origin,
        )
        target_text = str(target.get("text", target.get("content", "")))
        candidates: list[tuple[LayoutBlock, float]] = []
        if target_bbox is not None:
            for block in predicted:
                if block.page != page:
                    continue
                overlap = _overlap_over_smaller_area(block.bbox, target_bbox)
                text_similarity = _text_similarity(block.text, target_text)
                if overlap >= 0.25 or text_similarity >= 0.8:
                    candidates.append((block, max(overlap, text_similarity)))
        candidates.sort(key=lambda candidate: candidate[0].order)
        preview = target_text or " ".join(block.text for block, _ in candidates)
        matches.append(
            {
                "gt_index": index,
                "gt_block_id": str(target.get("id", f"gt_block_{index + 1}")),
                "type": str(target.get("type", "semantic_region")),
                "page": page,
                "bbox": target_bbox,
                "text_preview": _preview(preview),
                "predicted_block_ids": [block.id for block, _ in candidates],
                "first_predicted_order": candidates[0][0].order if candidates else None,
            }
        )
    return matches, coordinate_origin


def _select_ground_truth_origin(
    predicted: Sequence[LayoutBlock],
    expected: Sequence[Mapping[str, Any]],
    page_heights: Mapping[int, float],
) -> str:
    """Choose the GT coordinate origin with stronger aggregate geometric overlap."""
    scores: dict[str, float] = {"top_left": 0.0, "bottom_left": 0.0}
    for origin in scores:
        for target in expected:
            page = int(target.get("page", -1))
            bbox = _normalise_ground_truth_bbox(
                target.get("bbox"), page_heights.get(page), origin
            )
            if bbox is None:
                continue
            scores[origin] += max(
                (
                    _overlap_over_smaller_area(block.bbox, bbox)
                    for block in predicted
                    if block.page == page
                ),
                default=0.0,
            )
    return max(scores, key=scores.get)


def _normalise_ground_truth_bbox(
    value: object,
    page_height: float | None,
    coordinate_origin: str,
) -> list[float] | None:
    """Convert validation bboxes to PyMuPDF's top-left coordinate system."""
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return None
    if len(value) != 4:
        return None
    x0, y0, x1, y1 = (float(coordinate) for coordinate in value)
    if coordinate_origin == "bottom_left" and page_height is not None:
        return [x0, page_height - y1, x1, page_height - y0]
    return [x0, y0, x1, y1]


def _count_inversions(matches: Sequence[Mapping[str, Any]]) -> int:
    """Count semantic GT pairs that appear in reverse predicted order."""
    orders = [int(match["first_predicted_order"]) for match in matches]
    return sum(
        later < earlier
        for index, earlier in enumerate(orders)
        for later in orders[index + 1 :]
    )


def _normalized_order_agreement(
    matches: Sequence[Mapping[str, Any]],
    inversions: int,
) -> float | None:
    """Return pairwise semantic order agreement after many-to-one matching."""
    match_count = len(matches)
    if match_count < 2:
        return None
    possible_pairs = match_count * (match_count - 1) / 2
    return 1 - (inversions / possible_pairs)


def _overlap_over_smaller_area(first: Sequence[float], second: Sequence[float]) -> float:
    """Measure region coverage, which is suitable for many-to-one matching."""
    intersection_width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    intersection_height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    intersection = intersection_width * intersection_height
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    return intersection / min(first_area, second_area) if min(first_area, second_area) else 0.0


def _text_similarity(first: str, second: str) -> float:
    """Return normalized text similarity when GT text is available."""
    if not second.strip():
        return 0.0
    return SequenceMatcher(None, _compact(first), _compact(second)).ratio()


def _preview(text: str, limit: int = 90) -> str:
    """Return a short whitespace-normalized diagnostic preview."""
    return " ".join(text.split())[:limit]


def _validation_checks(
    analysis: LayoutAnalysis,
    matches: Sequence[Mapping[str, Any]],
) -> dict[str, bool | None]:
    """Report requested structural checks without altering predictions."""
    text_blocks = [block for block in analysis.blocks if block.type != "figure"]
    non_full_width = [block for block in text_blocks if block.column != "full_width"]
    first_right_order = min(
        (block.order for block in non_full_width if block.column == "right"),
        default=None,
    )
    left_before_right = (
        all(
            block.order < first_right_order
            for block in non_full_width
            if block.column == "left"
        )
        if first_right_order is not None
        else None
    )
    title_author_first = all(
        block.column == "full_width" for block in text_blocks[:2]
    ) if len(text_blocks) >= 2 else None
    figure_before_caption = all(
        next(
            block.order for block in analysis.blocks if block.id == binding.figure_id
        ) < next(
            block.order
            for block in analysis.blocks
            if block.id == binding.caption_block_id
        )
        for binding in analysis.figure_caption_bindings
    )
    gt_orders = {str(match["gt_block_id"]): match["first_predicted_order"] for match in matches}
    abstract_intro = _in_expected_order(gt_orders, "abstract", "intro_1")
    results_caveat = _in_expected_order(gt_orders, "results_1", "limits_1")
    return {
        "title_author_before_content": title_author_first,
        "abstract_before_introduction": abstract_intro,
        "left_column_before_right_column": left_before_right,
        "figure_before_caption": figure_before_caption,
        "results_before_caveat": results_caveat,
    }


def _in_expected_order(
    orders: Mapping[str, int | None],
    first_id: str,
    second_id: str,
) -> bool | None:
    """Compare named GT semantic regions only when both are available."""
    first = orders.get(first_id)
    second = orders.get(second_id)
    if first is None or second is None:
        return None
    return first < second


def _compact(text: str) -> str:
    """Normalize whitespace and case for validation-only text comparison."""
    return " ".join(text.lower().split())


def _print_diagnostics(analysis: LayoutAnalysis, validation: Mapping[str, Any]) -> None:
    """Print a concise, human-readable Phase 3 diagnostics report."""
    print("ORDER | PAGE | COLUMN     | TYPE          | BBOX | TEXT PREVIEW")
    for block in analysis.blocks:
        preview = " ".join(block.text.split())[:70]
        print(
            f"{block.order:>5} | {block.page:>4} | {block.column:<10} | "
            f"{block.type:<13} | {tuple(round(value, 1) for value in block.bbox)} | "
            f"{preview}"
        )
    print(f"\nFigures detected: {len(analysis.figures)}")
    print("Caption bindings:")
    for binding in analysis.figure_caption_bindings:
        print(f"- {binding.figure_id} -> {binding.caption_block_id}")
    print(f"Column statistics: {analysis.diagnostics}")
    if validation.get("available"):
        print("\nGround-truth semantic reading order:")
        for block in validation.get("ground_truth_reading_order", []):
            print(
                f"- {block['gt_block_id']} | {block['type']} | "
                f"bbox={block['bbox']} | "
                f"{block['text_preview']}"
            )
        print("\nPredicted text-block reading order:")
        for block in validation.get("predicted_text_reading_order", []):
            print(
                f"- {block['predicted_block_id']} | {block['type']} | "
                f"{block['column']} | bbox={block['bbox']} | "
                f"{block['text_preview']}"
            )
    print(f"Ground-truth validation results: {dict(validation)}")


def main() -> int:
    """Run Phase 3 layout analysis for a Phase 2 raw JSON file."""
    parser = argparse.ArgumentParser(description="Recover PDF layout and reading order.")
    parser.add_argument("raw_json_path", type=Path, help="Phase 2 raw extraction JSON file.")
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=Path("datasets/psf2_synth_papers/ground_truth.json"),
        help="Optional validation-only ground truth file.",
    )
    arguments = parser.parse_args()
    settings = get_settings()
    configure_logging(settings.log_level, settings.logs_dir)
    analyzer = LayoutAnalyzer(settings)

    try:
        analysis = analyzer.analyze_raw_json(arguments.raw_json_path)
        output_path = analyzer.save_layout_json(analysis)
    except (OSError, ValueError) as error:
        logging.getLogger(__name__).error("Layout analysis failed: %s", error)
        return 1

    validation = validate_against_ground_truth(analysis, arguments.ground_truth)
    _print_diagnostics(analysis, validation)
    print(f"\nLayout JSON: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
