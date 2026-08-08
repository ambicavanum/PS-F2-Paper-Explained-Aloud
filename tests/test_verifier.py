"""Focused tests for Phase 6 deterministic verification."""
import unittest
from verifier import Verifier

class VerifierTests(unittest.TestCase):
    def setUp(self): self.verifier = Verifier(); self.sources = {"b1": "The method did not improve accuracy from 2.0 to 2.0 and is limited to one study."}
    def unit(self, text, source=["b1"], claim="result"): return {"id":"u1","text":text,"source":source,"kind":"substantive","claim_type":claim}
    def test_unsupported_claim(self): self.assertIn("UNSUPPORTED_CLAIM", self.verifier.verify_unit(self.unit("The model cures disease."), self.sources).reasons)
    def test_wrong_number(self): self.assertIn("UNSUPPORTED_NUMBER", self.verifier.verify_unit(self.unit("Accuracy was 3.0."), self.sources).reasons)
    def test_hedge_strengthening(self): self.assertIn("HEDGE_STRENGTHENED", self.verifier.verify_unit(self.unit("The method significantly improves accuracy."), self.sources).reasons)
    def test_missing_source(self): self.assertIn("MISSING_SOURCE", self.verifier.verify_unit(self.unit("A claim.",["missing"]), self.sources).reasons)
    def test_missing_caveat(self): self.assertIn("MISSING_CAVEAT", self.verifier.verify_unit(self.unit("The method is discussed.", claim="caveat"), self.sources).reasons)
    def test_successful_verification(self): self.assertTrue(self.verifier.verify_unit(self.unit("The method did not improve accuracy from 2.0 to 2.0 and is limited to one study.", claim="caveat"), self.sources).passed)

if __name__ == "__main__": unittest.main()
