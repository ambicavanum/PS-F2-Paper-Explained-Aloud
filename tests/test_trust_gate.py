"""Focused unit tests for Phase 4 Trust Gate decisions."""

from __future__ import annotations

import unittest

from trust_gate import TrustGate, TrustReasonCode


class TrustGateTests(unittest.TestCase):
    """Exercise generic text-layer and corruption checks."""

    def setUp(self) -> None:
        self.gate = TrustGate()

    def test_empty_text_is_declined_for_missing_text_layer(self) -> None:
        decision = self.gate.evaluate_text("")
        self.assertTrue(decision.declined)
        self.assertEqual(decision.reason_code, TrustReasonCode.NO_TEXT_LAYER)

    def test_whitespace_only_text_is_declined_for_missing_text_layer(self) -> None:
        decision = self.gate.evaluate_text(" \n\t ")
        self.assertTrue(decision.declined)
        self.assertEqual(decision.reason_code, TrustReasonCode.NO_TEXT_LAYER)

    def test_scientific_prose_is_accepted(self) -> None:
        decision = self.gate.evaluate_text(
            "We evaluate the proposed measurement protocol across three datasets "
            "and report confidence intervals for every experiment."
        )
        self.assertTrue(decision.approved)

    def test_equations_and_symbols_do_not_cause_rejection(self) -> None:
        decision = self.gate.evaluate_text(
            "For x ∈ R, we minimize L(θ) = Σᵢ (yᵢ - fθ(xᵢ))². "
            "The p-value is 1.2e-3 and α = 0.05."
        )
        self.assertTrue(decision.approved)

    def test_mojibake_like_text_is_declined(self) -> None:
        decision = self.gate.evaluate_text(
            "ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ � � � ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ " * 8
        )
        self.assertTrue(decision.declined)
        self.assertEqual(decision.reason_code, TrustReasonCode.CORRUPTED_TEXT)

    def test_very_short_valid_text_is_accepted(self) -> None:
        decision = self.gate.evaluate_text("Valid result.")
        self.assertTrue(decision.approved)

    def test_decisions_are_deterministic(self) -> None:
        text = "A compact scientific abstract reports a reproducible experimental result."
        first = self.gate.evaluate_text(text)
        second = self.gate.evaluate_text(text)
        self.assertEqual(first.to_dict(), second.to_dict())


if __name__ == "__main__":
    unittest.main()
