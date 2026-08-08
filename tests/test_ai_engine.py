"""Offline tests for Phase 5 provenance-preserving narration generation."""

from __future__ import annotations

import json
import unittest

from ai_engine import AiEngine, GenerationError, ModelOutputError
from trust_gate import TrustDecision


class FixtureModel:
    """Return source-ID-specific fixture responses without a live API."""

    def __init__(self, responses: dict[str, str]) -> None:
        self._responses = responses

    def generate_json(self, prompt: str) -> str:
        source_id = prompt.split("Source ID: ", maxsplit=1)[1].splitlines()[0]
        return self._responses[source_id]


class AiEngineTests(unittest.TestCase):
    """Validate structured output checks and deterministic assembly."""

    def setUp(self) -> None:
        self.engine = AiEngine()
        self.accepted = TrustDecision(False, None, None, {})

    def test_valid_structured_response_generates_provenance(self) -> None:
        script = self._generate({
            "block_p1_001": self._response("The method improved fidelity from 66.8 to 73.1.", "result"),
            "block_p1_002": self._response("The result was not statistically significant.", "caveat"),
        })
        self.assertEqual(len(script.units), 1)
        self.assertEqual(script.audit.provenance_coverage_percent, 100.0)
        self.assertEqual(script.units[0].numbers, ("66.8", "73.1"))

    def test_malformed_json_is_rejected(self) -> None:
        with self.assertRaises(ModelOutputError):
            self.engine._validate_response("not json", self._sources()[0])

    def test_invented_source_id_is_rejected(self) -> None:
        response = json.dumps({"units": [{"text": "A fact.", "claim_type": "result", "source_ids": ["fake"], "visual_hint": None}]})
        with self.assertRaises(ModelOutputError):
            self.engine._validate_response(response, self._sources()[0])

    def test_unsupported_number_is_rejected(self) -> None:
        response = self._response("The method improved fidelity to 99.9.", "result")
        with self.assertRaises(ModelOutputError):
            self.engine._validate_response(response, self._sources()[0])

    def test_valid_number_is_accepted(self) -> None:
        response = self._response("The method improved fidelity from 66.8 to 73.1.", "result")
        units = self.engine._validate_response(response, self._sources()[0])
        self.assertEqual(units[0].numbers, ("66.8", "73.1"))

    def test_substantive_sentence_without_provenance_is_rejected(self) -> None:
        response = json.dumps({"units": [{"text": "A fact.", "claim_type": "result", "source_ids": [], "visual_hint": None}]})
        with self.assertRaises(ModelOutputError):
            self.engine._validate_response(response, self._sources()[0])

    def test_transition_sentence_is_allowed(self) -> None:
        response = json.dumps({"units": [{"text": "Next, the paper turns to its results.", "claim_type": "transition", "source_ids": [], "visual_hint": None}]})
        units = self.engine._validate_response(response, self._sources()[0])
        self.assertEqual(units[0].kind, "transition")

    def test_caveat_cue_and_hedge_risk_detection(self) -> None:
        self.assertEqual(self._sources()[0].priority, "mandatory_candidate")
        self.assertTrue(
            self.engine._has_hedge_risk(
                "The method significantly improves results.",
                self._sources()[0].text,
            )
        )

    def test_assembly_order_is_deterministic(self) -> None:
        responses = {
            "block_p1_001": self._response("The method improved fidelity from 66.8 to 73.1.", "result"),
            "block_p1_002": self._response("The result was not statistically significant.", "caveat"),
        }
        first = self._generate(responses)
        second = self._generate(responses)
        self.assertEqual([unit.id for unit in first.units], [unit.id for unit in second.units])
        self.assertEqual([unit.text for unit in first.units], [unit.text for unit in second.units])

    def test_declined_document_cannot_generate(self) -> None:
        declined = TrustDecision(True, "No text", None, {})
        with self.assertRaises(GenerationError):
            self.engine.generate(self._layout(), declined, FixtureModel({}))

    def _generate(self, responses: dict[str, str]):
        return self.engine.generate(self._layout(), self.accepted, FixtureModel(responses))

    def _response(self, text: str, claim_type: str) -> str:
        return json.dumps({"units": [{"text": text, "claim_type": claim_type, "source_ids": ["block_p1_001"], "visual_hint": None}]})

    def _sources(self):
        return self.engine.build_source_units(self._layout())

    @staticmethod
    def _layout() -> dict[str, object]:
        return {
            "paper": "synthetic.pdf",
            "figure_caption_bindings": [],
            "blocks": [
                {"id": "block_p1_001", "page": 1, "bbox": [0, 0, 1, 1], "text": "The method improved fidelity from 66.8 to 73.1.", "type": "text", "order": 1},
                {"id": "block_p1_002", "page": 1, "bbox": [0, 2, 1, 3], "text": "This result was not statistically significant and is limited to one study.", "type": "text", "order": 2},
            ],
        }


if __name__ == "__main__":
    unittest.main()
