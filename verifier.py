"""Deterministic verification pass for grounded, unverified narration scripts."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from utils import get_logger


NUMBER_PATTERN = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:\s*[x×%])?", re.I)
CAVEAT_PATTERN = re.compile(r"\b(?:limit|capp|untested|fail|worse|not significant|no improvement|did not|only)\w*", re.I)
POSITIVE_PATTERN = re.compile(r"\b(?:improv|significant|prove|guarantee|outperform)\w*", re.I)
WORD_PATTERN = re.compile(r"[a-z]{3,}", re.I)
STOPWORDS = frozenset({"the", "and", "for", "this", "that", "with", "from", "paper", "study", "method", "results", "their", "into", "across", "under", "were", "has", "are"})


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Per-unit outcome with deterministic failure reasons."""

    unit_id: str
    passed: bool
    reasons: tuple[str, ...]


class Verifier:
    """Verify existing narration without modifying or regenerating its text."""

    def __init__(self) -> None:
        self._logger = get_logger(__name__)

    def verify_script(
        self,
        script: Mapping[str, Any],
        layout: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return verified script payload and an explicit verification report."""
        sources = {
            str(block["id"]): str(block.get("text", ""))
            for block in layout.get("blocks", [])
            if isinstance(block, Mapping) and block.get("id")
        }
        verified_units: list[dict[str, Any]] = []
        results: list[VerificationResult] = []
        for unit in script.get("units", []):
            if not isinstance(unit, Mapping):
                continue
            result = self.verify_unit(unit, sources)
            results.append(result)
            verified = dict(unit)
            verified["verification_status"] = "verified" if result.passed else "failed"
            verified_units.append(verified)
        report = self._report(results)
        verified_script = dict(script)
        verified_script["units"] = verified_units
        return verified_script, report

    def verify_unit(
        self,
        unit: Mapping[str, Any],
        sources: Mapping[str, str],
    ) -> VerificationResult:
        """Run source, support, number, hedge, and caveat checks for one unit."""
        unit_id = str(unit.get("id", "unknown"))
        text = str(unit.get("text", ""))
        source_ids = [str(item) for item in unit.get("source", [])]
        reasons: list[str] = []
        missing = [source_id for source_id in source_ids if source_id not in sources]
        if missing or (unit.get("kind") == "substantive" and not source_ids):
            reasons.append("MISSING_SOURCE")
        source_text = " ".join(sources[source_id] for source_id in source_ids if source_id in sources)
        if unit.get("kind") == "substantive" and source_text:
            if not self._claim_supported(text, source_text, str(unit.get("claim_type", ""))):
                reasons.append("UNSUPPORTED_CLAIM")
            unsupported = set(self._numbers(text)) - set(self._numbers(source_text))
            if unsupported:
                reasons.append("UNSUPPORTED_NUMBER")
            if self._hedge_strengthened(text, source_text):
                reasons.append("HEDGE_STRENGTHENED")
            if unit.get("claim_type") in {"caveat", "scope"} and not self._caveat_preserved(text, source_text):
                reasons.append("MISSING_CAVEAT")
        return VerificationResult(unit_id, not reasons, tuple(reasons))

    @staticmethod
    def _numbers(text: str) -> list[str]:
        return [match.group(0).replace(" ", "") for match in NUMBER_PATTERN.finditer(text)]

    @staticmethod
    def _claim_supported(text: str, source: str, claim_type: str = "") -> bool:
        generated = set(WORD_PATTERN.findall(text.lower())) - STOPWORDS
        cited = set(WORD_PATTERN.findall(source.lower())) - STOPWORDS
        if claim_type in {"caveat", "scope"} and CAVEAT_PATTERN.search(text) and CAVEAT_PATTERN.search(source):
            return True
        return not generated or len(generated & cited) >= min(2, len(generated))

    @staticmethod
    def _hedge_strengthened(text: str, source: str) -> bool:
        source_lower = source.lower()
        text_lower = text.lower()
        has_negative = bool(re.search(r"not statistically significant|does not help|did not improve|worse|fails", source_lower))
        strengthened = bool(POSITIVE_PATTERN.search(text_lower)) and not bool(CAVEAT_PATTERN.search(text_lower))
        return has_negative and strengthened

    @staticmethod
    def _caveat_preserved(text: str, source: str) -> bool:
        if not CAVEAT_PATTERN.search(source):
            return True
        return bool(CAVEAT_PATTERN.search(text))

    @staticmethod
    def _report(results: Sequence[VerificationResult]) -> dict[str, Any]:
        failures = [result for result in results if not result.passed]
        return {
            "verified_units": [result.unit_id for result in results if result.passed],
            "failed_units": [result.unit_id for result in failures],
            "failure_reasons": {result.unit_id: list(result.reasons) for result in failures},
            "unsupported_claims": [result.unit_id for result in failures if "UNSUPPORTED_CLAIM" in result.reasons],
            "unsupported_numbers": [result.unit_id for result in failures if "UNSUPPORTED_NUMBER" in result.reasons],
            "hedge_failures": [result.unit_id for result in failures if "HEDGE_STRENGTHENED" in result.reasons],
            "missing_caveats": [result.unit_id for result in failures if "MISSING_CAVEAT" in result.reasons],
            "verification_rate": (len(results) - len(failures)) / len(results) if results else 0.0,
        }


def main() -> int:
    """Verify an existing unverified script against an existing layout JSON."""
    parser = argparse.ArgumentParser()
    parser.add_argument("script", type=Path)
    parser.add_argument("layout", type=Path)
    arguments = parser.parse_args()
    script = json.loads(arguments.script.read_text(encoding="utf-8"))
    layout = json.loads(arguments.layout.read_text(encoding="utf-8"))
    verified, report = Verifier().verify_script(script, layout)
    stem = Path(str(script.get("paper", "paper.pdf"))).stem
    output = arguments.script.parent / f"{stem}_script_verified.json"
    report_path = arguments.script.parent / "verification_report.json"
    output.write_text(json.dumps(verified, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for unit in verified["units"]:
        reason = report["failure_reasons"].get(unit["id"], "PASS")
        print(f"{unit['id']} | {'PASS' if unit['verification_status'] == 'verified' else 'FAIL'} | {reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
