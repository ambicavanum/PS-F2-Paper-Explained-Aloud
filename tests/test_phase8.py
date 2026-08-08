"""Focused Phase 8 timing and caption tests."""
import unittest
from caption_generator import format_time
from timeline_builder import TimelineBuilder
class Phase8Tests(unittest.TestCase):
 def test_srt_time(self): self.assertEqual(format_time(61.25),"00:01:01,250")
 def test_timeline(self):
  data=TimelineBuilder().build({"paper":"p.pdf","units":[{"id":"a","text":"one two","source":["b"],"kind":"substantive"},{"id":"b","text":"one","source":["c"],"kind":"transition"}]},9)
  self.assertEqual(data["units"][-1]["end_time"],9)
if __name__ == "__main__": unittest.main()
