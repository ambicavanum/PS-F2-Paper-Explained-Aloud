"""Windows SAPI narration synthesis for the final assembly stage."""
from __future__ import annotations
import subprocess
from pathlib import Path
class TtsEngine:
    def synthesize(self, text: str, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        escaped = text.replace("'", "''")
        command = "Add-Type -AssemblyName System.Speech; $s=New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.SetOutputToWaveFile('" + str(output_path).replace("'", "''") + "'); $s.Speak('" + escaped + "'); $s.Dispose()"
        subprocess.run(["powershell", "-NoProfile", "-Command", command], check=True, capture_output=True, text=True)
        return output_path
