"""Build narration timing and visual assignments for final assembly."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping
from moviepy import AudioFileClip

class TimelineBuilder:
    def build(self, script: Mapping[str, Any], layout: Mapping[str, Any] | float, equations: Mapping[str, Any] | None = None, audio_path: Path | None = None) -> dict[str, Any]:
        if isinstance(layout, (int, float)):
            duration=float(layout); layout={}; equations={}
        else:
            audio = AudioFileClip(str(audio_path)); duration = audio.duration; audio.close(); equations=equations or {}
        units = script["units"]; weights = [max(1, len(u["text"].split())) for u in units]; total=sum(weights); cursor=0.0
        figure_paths={f["figure_id"]: self._image_path(f["source_image_id"], layout) for f in layout.get("figures", [])}
        equation_paths={e["equation_id"]: e["image"] for e in equations.get("equations", [])}
        timeline=[]
        for index,(unit,weight) in enumerate(zip(units,weights),start=1):
            end=duration if index==len(units) else cursor+duration*weight/total
            visual=unit.get("visual"); path=figure_paths.get(visual)
            if not path and equation_paths and index % max(1,len(units)//len(equation_paths)) == 0:
                visual=next(iter(equation_paths)); path=equation_paths[visual]
            timeline.append({"caption_id":f"caption_{index:03d}","start_time":cursor,"end_time":end,"visual_id":visual,"visual_path":path,"text":unit["text"]})
            cursor=end
        return {"paper":script["paper"],"duration":duration,"units":timeline}
    @staticmethod
    def _image_path(image_id: str, layout: Mapping[str, Any]) -> str | None:
        paper = Path(str(layout.get("paper", "paper.pdf"))).stem
        matches = list((Path("data/output/images") / paper).glob(f"{image_id}.*"))
        return str(matches[0]) if matches else None
