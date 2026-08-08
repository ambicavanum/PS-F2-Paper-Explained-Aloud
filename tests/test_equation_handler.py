"""Focused tests for Phase 7 equation handling."""
import unittest
from equation_handler import EquationHandler

class EquationHandlerTests(unittest.TestCase):
    def test_simple_equation_is_read(self): self.assertEqual(EquationHandler._treatment("F = 1", "F = 1", [0,0,100,20]), "READ")
    def test_complex_equation_is_explained(self): self.assertEqual(EquationHandler._treatment("\\sum \\mathrm{arg}", "", [0,0,300,30]), "EXPLAIN")
    def test_intermediate_equation_is_shown(self): self.assertEqual(EquationHandler._treatment("\\frac", "", [0,0,180,30]), "SHOW")
    def test_ocr_failure_is_preserved(self): self.assertEqual(EquationHandler._spoken_text("SHOW", "", {}), "The equation is shown while the surrounding concept is explained.")

if __name__ == "__main__": unittest.main()
