"""Explainable text-layer and text-quality checks for source PDFs."""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Mapping, Sequence

from pdf_processor import PdfProcessingError, PdfProcessor, ProcessedPdf
from utils import get_logger

try:
    from langdetect import DetectorFactory, detect_langs

    DetectorFactory.seed = 0
except ImportError:  # pragma: no cover - dependency availability is environment-specific.
    detect_langs = None

try:
    from wordfreq import zipf_frequency
except ImportError:  # pragma: no cover - dependency availability is environment-specific.
    zipf_frequency = None


class TrustReasonCode(StrEnum):
    """Stable reasons for declining a document before later pipeline stages."""

    NO_TEXT_LAYER = "NO_TEXT_LAYER"
    CORRUPTED_TEXT = "CORRUPTED_TEXT"


@dataclass(frozen=True, slots=True)
class TrustDecision:
    """Serializable, explainable document-admission decision."""

    declined: bool
    reason: str | None
    reason_code: TrustReasonCode | None
    metrics: Mapping[str, Any]

    @property
    def approved(self) -> bool:
        """Return whether the document may proceed to later pipeline stages."""
        return not self.declined

    def to_dict(self) -> dict[str, Any]:
        """Return a manifest-ready representation of the decision."""
        return {
            "declined": self.declined,
            "reason": self.reason,
            "reason_code": self.reason_code.value if self.reason_code else None,
            "metrics": dict(self.metrics),
        }


class TrustGate:
    """Decline documents with no usable text or clearly corrupted extraction."""

    _MIN_NON_WHITESPACE_CHARACTERS = 3
    _MEANINGFUL_PAGE_CHARACTERS = 8
    _CORRUPTION_SIGNAL_COUNT = 2
    _REPLACEMENT_RATIO_THRESHOLD = 0.01
    _SUSPICIOUS_UNICODE_RATIO_THRESHOLD = 0.03
    _CONTROL_RATIO_THRESHOLD = 0.02
    _PRINTABLE_RATIO_THRESHOLD = 0.85
    _ALPHABETIC_RATIO_THRESHOLD = 0.20
    _LOW_DICTIONARY_RATIO_THRESHOLD = 0.45
    _MIN_TOKENS_FOR_DICTIONARY_SIGNAL = 12
    _LOW_LANGUAGE_CONFIDENCE_THRESHOLD = 0.60
    _MIN_TOKENS_FOR_LANGUAGE_SIGNAL = 100

    _TOKEN_PATTERN = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)?")
    _MOJIBAKE_MARKERS = frozenset({"Ã", "Â", "â", "ð", "¤", "�"})
    _FALLBACK_WORDS = frozenset(
        {
            "a",
            "an",
            "and",
            "are",
            "as",
            "by",
            "for",
            "from",
            "in",
            "is",
            "of",
            "on",
            "or",
            "that",
            "the",
            "this",
            "to",
            "we",
            "with",
        }
    )

    def __init__(self) -> None:
        self._logger = get_logger(__name__)

    def evaluate(self, raw_document: ProcessedPdf | Mapping[str, Any] | str) -> TrustDecision:
        """Evaluate a raw extraction payload before downstream processing.

        A string is accepted for lightweight callers and tests. Production callers
        should pass a ``ProcessedPdf`` or the equivalent raw JSON payload.
        """
        paper, page_texts, text_block_count = self._extract_text_inputs(raw_document)
        text = "\n".join(page_texts)
        metrics = self._collect_metrics(text, page_texts, text_block_count)

        if self._has_no_usable_text(metrics):
            decision = TrustDecision(
                declined=True,
                reason="No usable text layer; document appears image-only.",
                reason_code=TrustReasonCode.NO_TEXT_LAYER,
                metrics=metrics,
            )
        elif self._is_corrupted_text(metrics):
            decision = TrustDecision(
                declined=True,
                reason="Extracted text appears corrupted or is not reliably readable.",
                reason_code=TrustReasonCode.CORRUPTED_TEXT,
                metrics=metrics,
            )
        else:
            decision = TrustDecision(
                declined=False,
                reason=None,
                reason_code=None,
                metrics=metrics,
            )

        self._logger.info(
            "Trust gate decision: paper=%s; declined=%s; reason_code=%s; "
            "characters=%d; blocks=%d",
            paper,
            decision.declined,
            decision.reason_code.value if decision.reason_code else None,
            metrics["total_characters"],
            metrics["text_block_count"],
        )
        return decision

    def evaluate_text(self, text: str) -> TrustDecision:
        """Evaluate standalone extracted text for tests or lightweight callers."""
        return self.evaluate(text)

    def _extract_text_inputs(
        self,
        raw_document: ProcessedPdf | Mapping[str, Any] | str,
    ) -> tuple[str, list[str], int]:
        """Read raw text blocks without performing PDF extraction or OCR."""
        if isinstance(raw_document, str):
            return "inline-text", [raw_document], int(bool(raw_document.strip()))
        payload = (
            raw_document.to_dict()
            if isinstance(raw_document, ProcessedPdf)
            else raw_document
        )
        paper = str(payload.get("paper", "unknown.pdf"))
        page_texts: list[str] = []
        text_block_count = 0
        for page in payload.get("pages", []):
            if not isinstance(page, Mapping):
                continue
            page_blocks = page.get("text_blocks", [])
            texts = [
                str(block.get("text", ""))
                for block in page_blocks
                if isinstance(block, Mapping)
            ]
            text_block_count += sum(bool(text.strip()) for text in texts)
            page_texts.append("\n".join(texts))
        return paper, page_texts, text_block_count

    def _collect_metrics(
        self,
        text: str,
        page_texts: Sequence[str],
        text_block_count: int,
    ) -> dict[str, Any]:
        """Compute independent, explainable text-layer and quality signals."""
        normalized = unicodedata.normalize("NFKC", text)
        non_whitespace = [character for character in normalized if not character.isspace()]
        non_whitespace_count = len(non_whitespace)
        printable_count = sum(character.isprintable() for character in non_whitespace)
        alphabetic_count = sum(character.isalpha() for character in non_whitespace)
        control_count = sum(
            unicodedata.category(character) == "Cc" and not character.isspace()
            for character in normalized
        )
        replacement_count = normalized.count("\ufffd")
        suspicious_count = sum(self._is_suspicious_unicode(character) for character in non_whitespace)
        tokens = self._TOKEN_PATTERN.findall(normalized.lower())
        dictionary_ratio = self._dictionary_hit_ratio(tokens)
        language, language_confidence = self._detect_language(normalized, len(tokens))

        return {
            "total_characters": len(text),
            "non_whitespace_characters": non_whitespace_count,
            "text_block_count": text_block_count,
            "page_count": len(page_texts),
            "pages_with_meaningful_text": sum(
                sum(not character.isspace() for character in page_text)
                >= self._MEANINGFUL_PAGE_CHARACTERS
                for page_text in page_texts
            ),
            "text_characters_per_page": [len(page_text) for page_text in page_texts],
            "printable_ratio": self._ratio(printable_count, non_whitespace_count),
            "alphabetic_ratio": self._ratio(alphabetic_count, non_whitespace_count),
            "control_ratio": self._ratio(control_count, max(1, len(normalized))),
            "replacement_character_count": replacement_count,
            "replacement_character_ratio": self._ratio(
                replacement_count,
                non_whitespace_count,
            ),
            "suspicious_unicode_ratio": self._ratio(
                suspicious_count,
                non_whitespace_count,
            ),
            "token_count": len(tokens),
            "average_token_length": (
                sum(len(token) for token in tokens) / len(tokens) if tokens else 0.0
            ),
            "dictionary_hit_ratio": dictionary_ratio,
            "language": language,
            "language_confidence": language_confidence,
        }

    def _has_no_usable_text(self, metrics: Mapping[str, Any]) -> bool:
        """Identify image-only or effectively empty documents."""
        return (
            metrics["non_whitespace_characters"] < self._MIN_NON_WHITESPACE_CHARACTERS
            or metrics["text_block_count"] == 0
        )

    def _is_corrupted_text(self, metrics: Mapping[str, Any]) -> bool:
        """Require multiple independent quality signals before declining text."""
        signals = [
            metrics["replacement_character_ratio"] >= self._REPLACEMENT_RATIO_THRESHOLD,
            metrics["suspicious_unicode_ratio"] >= self._SUSPICIOUS_UNICODE_RATIO_THRESHOLD,
            metrics["control_ratio"] >= self._CONTROL_RATIO_THRESHOLD,
            metrics["printable_ratio"] < self._PRINTABLE_RATIO_THRESHOLD,
            (
                metrics["alphabetic_ratio"] < self._ALPHABETIC_RATIO_THRESHOLD
                and metrics["token_count"] >= self._MIN_TOKENS_FOR_DICTIONARY_SIGNAL
            ),
            (
                metrics["dictionary_hit_ratio"] is not None
                and metrics["dictionary_hit_ratio"] < self._LOW_DICTIONARY_RATIO_THRESHOLD
                and metrics["token_count"] >= self._MIN_TOKENS_FOR_DICTIONARY_SIGNAL
            ),
            (
                metrics["language_confidence"] is not None
                and metrics["language_confidence"]
                < self._LOW_LANGUAGE_CONFIDENCE_THRESHOLD
                and metrics["token_count"] >= self._MIN_TOKENS_FOR_LANGUAGE_SIGNAL
            ),
        ]
        return sum(signals) >= self._CORRUPTION_SIGNAL_COUNT

    @classmethod
    def _is_suspicious_unicode(cls, character: str) -> bool:
        """Flag invalid/private Unicode and common mojibake marker characters."""
        category = unicodedata.category(character)
        return (
            category in {"Cc", "Co", "Cs", "Cn"}
            or character in cls._MOJIBAKE_MARKERS
        )

    @classmethod
    def _dictionary_hit_ratio(cls, tokens: Sequence[str]) -> float | None:
        """Return an optional word-frequency signal without requiring downloads."""
        if not tokens:
            return None
        if zipf_frequency is not None:
            hits = sum(zipf_frequency(token, "en") >= 2.0 for token in tokens)
        else:
            hits = sum(token in cls._FALLBACK_WORDS for token in tokens)
        return hits / len(tokens)

    @staticmethod
    def _detect_language(text: str, token_count: int) -> tuple[str | None, float | None]:
        """Return an advisory language signal, never a stand-alone rejection."""
        if detect_langs is None or token_count < 12:
            return None, None
        try:
            result = detect_langs(text)
        except Exception:  # pragma: no cover - third-party detector failure.
            return None, None
        if not result:
            return None, None
        return result[0].lang, float(result[0].prob)

    @staticmethod
    def _ratio(numerator: int, denominator: int) -> float:
        """Safely return a ratio in the closed interval [0, 1]."""
        return numerator / denominator if denominator else 0.0


def _print_diagnostic(paper: str, decision: TrustDecision) -> None:
    """Print concise, explainable CLI diagnostics without printing source text."""
    metrics = decision.metrics
    print(f"Paper: {paper}")
    print(f"Decision: {'DECLINE' if decision.declined else 'ACCEPT'}")
    if decision.declined:
        print(f"Reason code: {decision.reason_code.value}")
        print(f"Reason: {decision.reason}")
    print(
        "Metrics: "
        f"characters={metrics['total_characters']}, "
        f"blocks={metrics['text_block_count']}, "
        f"printable={metrics['printable_ratio']:.3f}, "
        f"alphabetic={metrics['alphabetic_ratio']:.3f}, "
        f"dictionary={metrics['dictionary_hit_ratio']}, "
        f"language={metrics['language']} ({metrics['language_confidence']}), "
        f"suspicious_unicode={metrics['suspicious_unicode_ratio']:.3f}"
    )


def main() -> int:
    """Evaluate one or more PDFs through raw extraction and the Trust Gate."""
    parser = argparse.ArgumentParser(description="Evaluate PDF text trustworthiness.")
    parser.add_argument("pdf_paths", type=Path, nargs="+", help="PDF files to evaluate.")
    arguments = parser.parse_args()
    processor = PdfProcessor()
    gate = TrustGate()
    failed = False

    for pdf_path in arguments.pdf_paths:
        try:
            document = processor.process(pdf_path)
            decision = gate.evaluate(document)
        except PdfProcessingError as error:
            print(f"Paper: {pdf_path.name}\nDecision: ERROR\nReason: {error}")
            failed = True
            continue
        _print_diagnostic(pdf_path.name, decision)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
