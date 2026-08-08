"""SRT caption generation from an assembled narration timeline."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping
def format_time(value: float) -> str:
    """Format seconds in SRT timestamp notation."""
    ms=round(value*1000); h,ms=divmod(ms,3600000); m,ms=divmod(ms,60000); s,ms=divmod(ms,1000); return f"{h:02}:{m:02}:{s:02},{ms:03}"
class CaptionGenerator:
    def write(self,timeline:Mapping[str,Any],path:Path)->Path:
        lines=[]
        for index,unit in enumerate(timeline["units"],1): lines += [str(index),f"{format_time(unit['start_time'])} --> {format_time(unit['end_time'])}",unit["text"].replace("\n"," "),""]
        path.write_text("\n".join(lines),encoding="utf-8"); return path
