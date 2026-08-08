"""Presentation narration derived from a verified, grounded script.

This stage intentionally leaves the verified script untouched.  It adds only
plain-language framing and keeps the verified sentence in each unit, ensuring
that factual claims, numbers, caveats, and source provenance are retained.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class PresentationUnit:
    """A spoken version of one verified narration unit."""

    spoken_text: str
    source_ids: tuple[str, ...]
    visual: str | None
    timing: dict[str, float | None]
    claim_type: str
    kind: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "spoken_text": self.spoken_text,
            "source_ids": list(self.source_ids),
            "visual": self.visual,
            "timing": self.timing,
            "claim_type": self.claim_type,
            "kind": self.kind,
        }


class PresentationNarrator:
    """Make verified narration easier to follow without changing its facts."""

    _LEADS = {
        "background": "First, here is the context. ",
        "method": "The main idea is straightforward. ",
        "result": "Here is what the results show. ",
        "caveat": "There is an important limitation to keep in mind. ",
        "scope": "It is important to keep the scope of this result in mind. ",
        "conclusion": "The takeaway is this. ",
        "transition": "Next, ",
    }

    _EXPLANATIONS = (
        (
            re.compile(r"\bdrift-corrected\b", re.IGNORECASE),
            "This accounts for slow changes in the hardware over time. ",
        ),
        (
            re.compile(r"\breadout\b", re.IGNORECASE),
            "Here, readout means measuring the state of the system. ",
        ),
        (
            re.compile(r"\bfidelity\b", re.IGNORECASE),
            "In this context, fidelity is a measure of how accurately that measurement works. ",
        ),
        (
            re.compile(r"\bstatistically significant\b", re.IGNORECASE),
            "This asks whether the observed difference is strong enough to stand out from ordinary variation. ",
        ),
    )

    @staticmethod
    def _normalise_text(value: object) -> str:
        """Convert a verified unit to a single, TTS-friendly sentence stream."""
        return " ".join(str(value or "").split())

    def _plain_language_bridge(
        self,
        text: str,
        claim_type: str,
        visual: str | None,
    ) -> str:
        """Add only generic explanatory context; retain the verified statement."""
        bridge = self._LEADS.get(claim_type, "")
        if visual and "equation" in visual.lower():
            bridge += (
                "Rather than reading every symbol, focus on what this equation "
                "represents. "
            )
        for pattern, explanation in self._EXPLANATIONS:
            if pattern.search(text):
                bridge += explanation
                break
        return bridge

    def build(self, verified_script: Mapping[str, Any]) -> dict[str, Any]:
        """Build TTS-ready presentation units while retaining unit provenance."""
        units: list[dict[str, Any]] = []
        for unit in verified_script.get("units", []):
            text = self._normalise_text(unit.get("text"))
            claim_type = str(unit.get("claim_type", ""))
            kind = str(unit.get("kind", "substantive"))
            visual = unit.get("visual")
            bridge = self._plain_language_bridge(text, claim_type, visual)
            spoken_text = f"{bridge}{text}" if kind != "transition" else f"{bridge}{text}"

            units.append(
                PresentationUnit(
                    spoken_text=spoken_text,
                    source_ids=tuple(str(item) for item in unit.get("source", [])),
                    visual=visual,
                    timing={"start_time": None, "end_time": None},
                    claim_type=claim_type,
                    kind=kind,
                ).to_dict()
            )

        return {"paper": verified_script.get("paper"), "units": units}
