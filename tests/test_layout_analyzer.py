"""Focused unit tests for Phase 3 layout analysis."""

from __future__ import annotations

import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from layout_analyzer import LayoutAnalyzer, validate_against_ground_truth


class LayoutAnalyzerTests(unittest.TestCase):
    """Validate geometry-only layout behavior on a compact synthetic page."""

    def setUp(self) -> None:
        self.analyzer = LayoutAnalyzer()

    def test_left_and_right_column_classification(self) -> None:
        payload = self._payload()
        analysis = self.analyzer.analyze_payload(payload)

        columns = {block.text.strip(): block.column for block in analysis.blocks}
        self.assertEqual(columns["Left first"], "left")
        self.assertEqual(columns["Right first"], "right")

    def test_full_width_block_detection(self) -> None:
        analysis = self.analyzer.analyze_payload(self._payload())
        columns = {block.text.strip(): block.column for block in analysis.blocks}
        self.assertEqual(columns["Paper Title"], "full_width")

    def test_deterministic_reading_order(self) -> None:
        first = self.analyzer.analyze_payload(self._payload())
        second = self.analyzer.analyze_payload(self._payload())
        self.assertEqual(
            [block.text.strip() for block in first.blocks[:5]],
            [
                "Paper Title",
                "Left first",
                "Left second",
                "Table 2: A table",
                "Right first",
            ],
        )
        self.assertEqual(first.reading_order, second.reading_order)

    def test_caption_regexes(self) -> None:
        analysis = self.analyzer.analyze_payload(self._payload())
        types = {block.text.strip(): block.type for block in analysis.blocks}
        self.assertEqual(types["Figure 1: A result"], "caption")
        self.assertEqual(types["Table 2: A table"], "table_caption")

    def test_figure_caption_proximity_matching(self) -> None:
        analysis = self.analyzer.analyze_payload(self._payload())
        self.assertEqual(len(analysis.figure_caption_bindings), 1)
        binding = analysis.figure_caption_bindings[0]
        self.assertEqual(binding.figure_id, "figure_p1_001")
        self.assertEqual(binding.caption_block_id, "block_p1_005")

    def test_validation_normalizes_bottom_left_many_to_one_regions(self) -> None:
        analysis = self.analyzer.analyze_payload(self._payload())
        ground_truth = {
            "papers": [
                {
                    "file": "synthetic.pdf",
                    "paper_id": "synthetic",
                    "blocks": [
                        {
                            "id": "left_region",
                            "page": 1,
                            "bbox": [40, 650, 270, 700],
                        }
                    ],
                    "figures": [],
                }
            ]
        }
        with TemporaryDirectory() as temporary_directory:
            ground_truth_path = Path(temporary_directory) / "ground_truth.json"
            ground_truth_path.write_text(json.dumps(ground_truth), encoding="utf-8")
            validation = validate_against_ground_truth(analysis, ground_truth_path)

        self.assertEqual(validation["coordinate_origin_used"], "bottom_left")
        self.assertEqual(validation["matched_ground_truth_block_count"], 1)
        self.assertEqual(
            validation["ground_truth_reading_order"][0]["predicted_block_ids"],
            ["block_p1_002", "block_p1_003"],
        )

    @staticmethod
    def _payload() -> dict[str, object]:
        return {
            "paper": "synthetic.pdf",
            "pages": [
                {
                    "page_number": 1,
                    "width": 600,
                    "height": 800,
                    "text_blocks": [
                        {"block_id": "b1", "text": "Paper Title", "bbox": [90, 30, 510, 50]},
                        {"block_id": "b2", "text": "Left first", "bbox": [40, 100, 270, 120]},
                        {"block_id": "b3", "text": "Left second", "bbox": [40, 130, 270, 150]},
                        {"block_id": "b4", "text": "Right first", "bbox": [330, 80, 560, 100]},
                        {"block_id": "b5", "text": "Figure 1: A result", "bbox": [330, 240, 560, 260]},
                        {"block_id": "b6", "text": "Table 2: A table", "bbox": [40, 300, 270, 320]},
                    ],
                    "images": [
                        {"image_id": "img1", "bbox": [340, 140, 550, 230]},
                    ],
                }
            ],
        }


if __name__ == "__main__":
    unittest.main()
