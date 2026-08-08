"""Streamlit interface for The Paper, Explained Aloud pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from ai_engine import AiEngine, GenerationError
from caption_generator import CaptionGenerator
from config import get_settings
from equation_handler import EquationHandler
from layout_analyzer import LayoutAnalyzer
from pdf_processor import PdfProcessingError, PdfProcessor
from presentation_narration import PresentationNarrator
from timeline_builder import TimelineBuilder
from trust_gate import TrustGate
from tts_engine import TtsEngine
from utils import configure_logging, get_logger
from verifier import Verifier
from video_generator import VideoGenerator


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _run_pipeline(pdf_path: Path) -> dict[str, Path | dict[str, Any]]:
    """Run the frozen backend stages in their established order."""
    settings = get_settings()
    logger = get_logger(__name__)
    progress = st.progress(0, text="Starting pipeline...")

    processor = PdfProcessor(settings)
    document = processor.process(pdf_path)
    raw_json = processor.save_raw_json(document)
    progress.progress(14, text="PDF extraction complete")

    analyzer = LayoutAnalyzer(settings)
    layout = analyzer.analyze(document)
    layout_json = analyzer.save_layout_json(layout)
    progress.progress(28, text="Layout analysis complete")

    trust_decision = TrustGate().evaluate(document)
    progress.progress(40, text="Trust Gate complete")
    if trust_decision.declined:
        progress.empty()
        return {"trust_decision": trust_decision.to_dict()}

    script = AiEngine(settings).generate(layout.to_dict(), trust_decision)
    script_json, _ = AiEngine(settings).save_script(script)
    progress.progress(55, text="Grounded script generated")

    unverified = json.loads(script_json.read_text(encoding="utf-8"))
    verified, report = Verifier().verify_script(unverified, layout.to_dict())
    stem = pdf_path.stem
    verified_json = _write_json(settings.output_dir / f"{stem}_script_verified.json", verified)
    report_json = _write_json(settings.output_dir / "verification_report.json", report)
    progress.progress(68, text="Verification complete")

    presentation = PresentationNarrator().build(verified)
    presentation_json = _write_json(settings.output_dir / f"{stem}_presentation_narration.json", presentation)
    tts_script = {
        "paper": verified["paper"],
        "units": [
            {
                "text": unit["spoken_text"],
                "source": unit["source_ids"],
                "visual": unit["visual"],
                "kind": unit["kind"],
            }
            for unit in presentation["units"]
        ],
    }
    equation_manifest_path = settings.output_dir / "equation_manifest.json"
    equation_entries = EquationHandler(settings).process(
        pdf_path,
        layout.to_dict(),
        verified,
        Path("datasets/psf2_synth_papers/ground_truth.json"),
    )
    equations = json.loads(equation_manifest_path.read_text(encoding="utf-8"))
    progress.progress(78, text=f"Equation handling complete ({len(equation_entries)} found)")

    audio_path = TtsEngine().synthesize(
        "\n".join(unit["text"] for unit in tts_script["units"]),
        settings.audio_dir / f"{stem}_narration.wav",
    )
    timeline = TimelineBuilder().build(tts_script, layout.to_dict(), equations, audio_path)
    timeline_path = _write_json(settings.output_dir / "timeline.json", timeline)
    for presentation_unit, timeline_unit in zip(
        presentation["units"], timeline.get("units", []), strict=True
    ):
        presentation_unit["timing"] = {
            "start_time": timeline_unit["start_time"],
            "end_time": timeline_unit["end_time"],
        }
    presentation_json = _write_json(presentation_json, presentation)
    captions_path = CaptionGenerator().write(
        timeline,
        settings.output_dir / f"{stem}_captions.srt",
    )
    progress.progress(88, text="Audio, captions, and timeline generated")

    video_path = VideoGenerator().assemble(
        timeline,
        audio_path,
        settings.video_dir / f"{stem}_final.mp4",
    )
    manifest_path = VideoGenerator.write_manifest(
        tts_script,
        timeline,
        settings.output_dir / "submission_manifest.json",
    )
    progress.progress(100, text="Video assembly complete")
    logger.info("Pipeline completed for %s", pdf_path.name)
    return {
        "trust_decision": trust_decision.to_dict(),
        "raw_json": raw_json,
        "layout_json": layout_json,
        "verified_script": verified_json,
        "presentation_narration": presentation_json,
        "verification_report": report_json,
        "equation_manifest": equation_manifest_path,
        "audio": audio_path,
        "timeline": timeline_path,
        "captions": captions_path,
        "video": video_path,
        "manifest": manifest_path,
    }


def _download(label: str, path: Path, mime: str) -> None:
    """Render a download button for an existing pipeline artifact."""
    st.download_button(label, data=path.read_bytes(), file_name=path.name, mime=mime)


def _display_verified_explanation(result: dict[str, Any], settings: Any) -> None:
    """Present the TTS narration instead of raw extraction or verified script text."""
    del settings
    script_path = result.get("presentation_narration")
    if not isinstance(script_path, Path) or not script_path.is_file():
        return
    script = json.loads(script_path.read_text(encoding="utf-8"))
    units = script.get("units", [])

    st.header("AI Summary")
    for unit in units:
        st.write(unit.get("spoken_text", unit.get("text", "")))

    st.header("Key Contributions")
    for unit in units:
        if unit.get("kind") == "substantive":
            st.markdown(f"- {unit.get('spoken_text', unit.get('text', ''))}")

    st.header("Limitations")
    limitations = [
        unit.get("spoken_text", unit.get("text", ""))
        for unit in units
        if unit.get("claim_type") in {"caveat", "scope"}
    ]
    if limitations:
        for text in limitations:
            st.markdown(f"- {text}")
    else:
        st.info("No verified limitation units were produced.")


def main() -> None:
    """Render upload, execution, and artifact-download controls."""
    settings = get_settings()
    configure_logging(settings.log_level, settings.logs_dir)
    st.set_page_config(page_title=settings.app_name, layout="wide")
    st.title(settings.app_name)
    st.caption("Upload a scientific PDF to generate a verified narrated video.")

    uploaded_pdf = st.file_uploader(
        "Upload Scientific Paper",
        type=["pdf"],
    )
    if uploaded_pdf is not None:
        st.success(f"Ready: {uploaded_pdf.name}")

    if st.button("Generate Video", type="primary", disabled=uploaded_pdf is None):
        assert uploaded_pdf is not None
        settings.input_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = settings.input_dir / Path(uploaded_pdf.name).name
        pdf_path.write_bytes(uploaded_pdf.getvalue())
        try:
            st.session_state["pipeline_result"] = _run_pipeline(pdf_path)
        except (GenerationError, PdfProcessingError, OSError, ValueError) as error:
            st.error(f"Pipeline failed: {error}")

    result = st.session_state.get("pipeline_result")
    if not result:
        return
    decision = result["trust_decision"]
    if decision["declined"]:
        st.error(f"Trust Gate: DECLINED — {decision['reason']}")
        return
    st.success("Trust Gate: ACCEPTED")

    _display_verified_explanation(result, settings)

    video_path = result.get("video")
    if isinstance(video_path, Path) and video_path.is_file():
        st.video(video_path.read_bytes())
        _download("Download MP4", video_path, "video/mp4")
    columns = st.columns(3)
    artifact_specs = [
        ("Download Verified Script", "verified_script", "application/json"),
        ("Download Manifest", "manifest", "application/json"),
        ("Download Verification Report", "verification_report", "application/json"),
    ]
    for column, (label, key, mime) in zip(columns, artifact_specs):
        path = result.get(key)
        if isinstance(path, Path) and path.is_file():
            with column:
                _download(label, path, mime)


if __name__ == "__main__":
    main()
