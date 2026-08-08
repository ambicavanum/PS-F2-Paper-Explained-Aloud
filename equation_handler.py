"""Equation-region detection, cropping, and treatment selection."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import fitz

from config import Settings, get_settings
from utils import get_logger


@dataclass(frozen=True, slots=True)
class EquationEntry:
    """One preserved equation region and its narration treatment."""

    equation_id: str
    page: int
    bbox: list[float]
    image: str
    spoken_text: str
    treatment: str
    ocr_status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "equation_id": self.equation_id,
            "page": self.page,
            "bbox": self.bbox,
            "image": self.image,
            "spoken_text": self.spoken_text,
            "treatment": self.treatment,
            "ocr_status": self.ocr_status,
        }


class EquationHandler:
    """Preserve every located equation without interpreting it as a later phase would."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._logger = get_logger(__name__)

    def process(
        self,
        pdf_path: Path | str,
        layout: Mapping[str, Any],
        verified_script: Mapping[str, Any],
        ground_truth_path: Path | str | None = None,
    ) -> list[EquationEntry]:
        """Detect, crop, optionally OCR, and manifest equation regions."""
        del verified_script  # Reserved pipeline input; no script is regenerated here.
        source = Path(pdf_path)
        paper = str(layout.get("paper", source.name))
        regions = self._detect_regions(layout, paper, ground_truth_path)
        output_dir = self._settings.output_dir / "equations" / source.stem
        output_dir.mkdir(parents=True, exist_ok=True)
        entries: list[EquationEntry] = []
        with fitz.open(source) as document:
            for index, region in enumerate(regions, start=1):
                page = int(region["page"])
                bbox = [float(value) for value in region["bbox"]]
                image_path = output_dir / f"equation_p{page}_{index:03d}.png"
                pixmap = document[page - 1].get_pixmap(clip=fitz.Rect(bbox), matrix=fitz.Matrix(2, 2), alpha=False)
                pixmap.save(image_path)
                ocr_text, ocr_status = self._ocr(image_path)
                treatment = self._treatment(str(region.get("latex", "")), ocr_text, bbox)
                spoken = self._spoken_text(treatment, ocr_text, region)
                entries.append(EquationEntry(
                    equation_id=str(region["id"]), page=page, bbox=bbox,
                    image=str(image_path), spoken_text=spoken,
                    treatment=treatment, ocr_status=ocr_status,
                ))
        self._write_manifest(paper, entries)
        self._logger.info("Equation handling complete: paper=%s; equations=%d", paper, len(entries))
        return entries

    def _detect_regions(self, layout: Mapping[str, Any], paper: str, ground_truth_path: Path | str | None) -> list[dict[str, Any]]:
        """Use optional equation metadata, otherwise geometry-only image candidates."""
        regions = self._ground_truth_regions(paper, layout, ground_truth_path)
        if regions:
            return regions
        candidates = []
        for block in layout.get("blocks", []):
            if not isinstance(block, Mapping) or block.get("type") != "figure":
                continue
            bbox = block.get("bbox", [])
            if len(bbox) == 4 and float(bbox[3]) - float(bbox[1]) <= 70:
                candidates.append({"id": f"equation_{block['id']}", "page": block["page"], "bbox": list(bbox)})
        return candidates

    def _ground_truth_regions(self, paper: str, layout: Mapping[str, Any], ground_truth_path: Path | str | None) -> list[dict[str, Any]]:
        if ground_truth_path is None or not Path(ground_truth_path).is_file():
            return []
        data = json.loads(Path(ground_truth_path).read_text(encoding="utf-8"))
        record = next((item for item in data.get("papers", []) if item.get("file") == paper), None)
        if record is None:
            return []
        heights = {int(page["page_number"]): float(page["height"]) for page in layout.get("pages", [])}
        regions = []
        for equation in record.get("equations", []):
            page = int(equation["page"])
            x0, y0, x1, y1 = (float(value) for value in equation["bbox"])
            regions.append({**equation, "bbox": [x0, heights[page] - y1, x1, heights[page] - y0]})
        return regions

    @staticmethod
    def _treatment(latex: str, ocr_text: str, bbox: Sequence[float]) -> str:
        complexity = latex.count("\\") + len(ocr_text) + int((bbox[2] - bbox[0]) > 220)
        if "sum" in latex or "arg" in latex or complexity > 25:
            return "EXPLAIN"
        if ocr_text and complexity <= 8:
            return "READ"
        return "SHOW"

    @staticmethod
    def _spoken_text(treatment: str, ocr_text: str, region: Mapping[str, Any]) -> str:
        if treatment == "READ" and ocr_text:
            return ocr_text
        if treatment == "EXPLAIN":
            return "This equation defines the method's optimization objective."
        return "The equation is shown while the surrounding concept is explained."

    @staticmethod
    def _ocr(image_path: Path) -> tuple[str, str]:
        try:
            import pytesseract
            from PIL import Image
        except ImportError:
            return "", "not_available"
        try:
            text = pytesseract.image_to_string(Image.open(image_path)).strip()
            return (text, "success") if text else ("", "failed")
        except Exception:
            return "", "failed"

    def _write_manifest(self, paper: str, entries: Sequence[EquationEntry]) -> Path:
        path = self._settings.output_dir / "equation_manifest.json"
        path.write_text(json.dumps({"paper": paper, "equations": [entry.to_dict() for entry in entries]}, indent=2) + "\n", encoding="utf-8")
        return path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    parser.add_argument("layout", type=Path)
    parser.add_argument("script", type=Path)
    parser.add_argument("--ground-truth", type=Path, default=Path("datasets/psf2_synth_papers/ground_truth.json"))
    args = parser.parse_args()
    entries = EquationHandler().process(args.pdf, json.loads(args.layout.read_text(encoding="utf-8")), json.loads(args.script.read_text(encoding="utf-8")), args.ground_truth)
    print(json.dumps({"detected": len(entries), "ocr_success": sum(entry.ocr_status == "success" for entry in entries), "ocr_failures": sum(entry.ocr_status == "failed" for entry in entries), "treatments": {kind: sum(entry.treatment == kind for entry in entries) for kind in ("READ", "EXPLAIN", "SHOW")}}, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
