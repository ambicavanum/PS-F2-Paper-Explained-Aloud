"""MoviePy final-video assembly and scorer-compatible submission manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from moviepy import AudioFileClip, CompositeVideoClip, ImageClip
from PIL import Image, ImageDraw, ImageFont


class VideoGenerator:
    """Render existing timeline units into readable 1920x1080 video cards."""

    _FRAME_SIZE = (1920, 1080)
    _CAPTION_LEFT = 192
    _CAPTION_RIGHT = 1728
    _CAPTION_BOTTOM = 1000
    _CAPTION_PADDING_X = 42
    _CAPTION_PADDING_Y = 26
    _CAPTION_FONT_SIZE = 48
    _CAPTION_LINE_SPACING = 14
    _MAX_CAPTION_LINES = 3
    _VISUAL_BOX = (160, 130, 1760, 735)

    def assemble(
        self,
        timeline: Mapping[str, Any],
        audio_path: Path,
        output_path: Path,
    ) -> Path:
        """Assemble cards using the supplied timeline times without altering them."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        clips: list[ImageClip] = []
        for index, unit in enumerate(timeline["units"]):
            start_time = float(unit["start_time"])
            end_time = float(unit["end_time"])
            duration = end_time - start_time
            caption_pages = self._caption_pages(str(unit.get("text", "")))
            page_durations = self._page_durations(caption_pages, duration)
            page_start = start_time

            for page_index, (caption_text, page_duration) in enumerate(
                zip(caption_pages, page_durations, strict=True)
            ):
                card_path = output_path.parent / f"_card_{index:03d}_{page_index:02d}.png"
                self._card(
                    card_path,
                    str(timeline["paper"]),
                    caption_text,
                    unit.get("visual_path"),
                    str(unit.get("visual_id") or unit.get("visual") or ""),
                )
                clips.append(
                    ImageClip(str(card_path))
                    .with_start(page_start)
                    .with_duration(page_duration)
                )
                page_start += page_duration

        audio = AudioFileClip(str(audio_path))
        video = CompositeVideoClip(clips, size=self._FRAME_SIZE).with_audio(audio)
        try:
            video.write_videofile(
                str(output_path),
                fps=2,
                codec="libx264",
                audio_codec="aac",
                logger=None,
            )
        finally:
            video.close()
            audio.close()
            for clip in clips:
                clip.close()
        return output_path

    @classmethod
    def _caption_pages(cls, text: str) -> list[str]:
        """Wrap text into readable, at-most-three-line caption pages."""
        font = cls._font(cls._CAPTION_FONT_SIZE)
        max_width = (
            cls._CAPTION_RIGHT
            - cls._CAPTION_LEFT
            - (2 * cls._CAPTION_PADDING_X)
        )
        lines = cls._wrap_text(text, font, max_width)
        if not lines:
            return [""]
        return [
            "\n".join(lines[index : index + cls._MAX_CAPTION_LINES])
            for index in range(0, len(lines), cls._MAX_CAPTION_LINES)
        ]

    @staticmethod
    def _page_durations(pages: Iterable[str], total_duration: float) -> list[float]:
        """Divide one existing timeline span among its caption pages."""
        page_list = list(pages)
        weights = [max(1, len(page.split())) for page in page_list]
        weight_total = sum(weights)
        durations = [total_duration * weight / weight_total for weight in weights]
        if durations:
            durations[-1] = total_duration - sum(durations[:-1])
        return durations

    @classmethod
    def _card(
        cls,
        path: Path,
        title: str,
        caption: str,
        visual_path: str | None,
        visual_id: str = "",
    ) -> None:
        """Create one full-frame card with a separate visual and caption area."""
        background = Image.new("RGBA", cls._FRAME_SIZE, (15, 23, 42, 255))
        draw = ImageDraw.Draw(background)
        title_font = cls._font(34)
        caption_font = cls._font(cls._CAPTION_FONT_SIZE)
        cls._draw_title(draw, title, title_font)

        if visual_path and Path(visual_path).is_file():
            cls._paste_visual(
                background,
                Path(visual_path),
                equation="equation" in visual_id.lower(),
            )

        cls._draw_caption_panel(
            draw,
            caption,
            caption_font,
            has_visual=bool(visual_id or visual_path),
        )
        background.convert("RGB").save(path)

    @classmethod
    def _draw_title(
        cls,
        draw: ImageDraw.ImageDraw,
        title: str,
        font: ImageFont.ImageFont,
    ) -> None:
        """Draw a compact paper title without competing with the visual."""
        title_lines = cls._wrap_text(title, font, 1500)[:1]
        if title_lines:
            draw.text((160, 60), title_lines[0], fill=(224, 231, 255), font=font)

    @classmethod
    def _paste_visual(cls, canvas: Image.Image, visual_path: Path, equation: bool) -> None:
        """Fit a figure or equation proportionally into the upper visual area."""
        with Image.open(visual_path) as source:
            asset = source.convert("RGBA")
        left, top, right, bottom = cls._VISUAL_BOX
        max_width = right - left
        max_height = bottom - top
        if equation:
            max_width = min(max_width, 1300)
            max_height = min(max_height, 480)

        scale = min(max_width / asset.width, max_height / asset.height, 1.0)
        target_size = (
            max(1, round(asset.width * scale)),
            max(1, round(asset.height * scale)),
        )
        asset = asset.resize(target_size, Image.Resampling.LANCZOS)
        x_pos = (cls._FRAME_SIZE[0] - asset.width) // 2
        y_pos = top + (max_height - asset.height) // 2
        canvas.alpha_composite(asset, (x_pos, y_pos))

    @classmethod
    def _draw_caption_panel(
        cls,
        draw: ImageDraw.ImageDraw,
        caption: str,
        font: ImageFont.ImageFont,
        has_visual: bool,
    ) -> None:
        """Draw a high-contrast caption panel in the correct visual hierarchy."""
        line_count = max(1, caption.count("\n") + 1)
        line_height = cls._line_height(font)
        panel_height = (
            (2 * cls._CAPTION_PADDING_Y)
            + (line_count * line_height)
            + ((line_count - 1) * cls._CAPTION_LINE_SPACING)
        )
        if has_visual:
            panel_top = cls._CAPTION_BOTTOM - panel_height
        else:
            panel_top = (cls._FRAME_SIZE[1] - panel_height) // 2
        panel_box = (
            cls._CAPTION_LEFT,
            panel_top,
            cls._CAPTION_RIGHT,
            cls._CAPTION_BOTTOM,
        )
        draw.rounded_rectangle(panel_box, radius=28, fill=(4, 9, 20, 224))
        draw.multiline_text(
            (cls._CAPTION_LEFT + cls._CAPTION_PADDING_X, panel_top + cls._CAPTION_PADDING_Y),
            caption,
            fill=(255, 255, 255),
            font=font,
            spacing=cls._CAPTION_LINE_SPACING,
        )

    @staticmethod
    def _line_height(font: ImageFont.ImageFont) -> int:
        """Get the full drawable height of a caption font."""
        bounding_box = font.getbbox("Ag")
        return bounding_box[3] - bounding_box[1]

    @staticmethod
    def _font(size: int) -> ImageFont.ImageFont:
        """Use a production-size system font, with portable fallbacks."""
        candidates = (
            Path("C:/Windows/Fonts/segoeui.ttf"),
            Path("C:/Windows/Fonts/arial.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        )
        for candidate in candidates:
            if candidate.is_file():
                return ImageFont.truetype(str(candidate), size=size)
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()

    @staticmethod
    def _wrap_text(text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
        """Measure and wrap text so no rendered line exceeds ``max_width``."""
        normalised = " ".join(text.split())
        if not normalised:
            return []

        lines: list[str] = []
        line = ""
        for word in normalised.split(" "):
            candidate = word if not line else f"{line} {word}"
            if ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength(candidate, font=font) <= max_width:
                line = candidate
                continue
            if line:
                lines.append(line)
                line = word
                continue
            lines.extend(VideoGenerator._split_long_word(word, font, max_width))
            line = ""
        if line:
            lines.append(line)
        return lines

    @staticmethod
    def _split_long_word(word: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
        """Prevent a single oversized token from leaving the frame."""
        draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        chunks: list[str] = []
        chunk = ""
        for character in word:
            candidate = f"{chunk}{character}"
            if chunk and draw.textlength(candidate, font=font) > max_width:
                chunks.append(chunk)
                chunk = character
            else:
                chunk = candidate
        if chunk:
            chunks.append(chunk)
        return chunks

    @staticmethod
    def write_manifest(
        script: Mapping[str, Any],
        timeline: Mapping[str, Any],
        path: Path,
    ) -> Path:
        """Write the unchanged scorer-compatible manifest structure."""
        spans = []
        for unit, time in zip(script["units"], timeline["units"]):
            spans.append(
                {
                    "t_start": time["start_time"],
                    "t_end": time["end_time"],
                    "text": unit["text"],
                    "source": (unit.get("source") or [None])[0],
                    "visual": unit.get("visual"),
                    "kind": unit.get("kind", "substantive"),
                }
            )
        payload = {
            "paper": script["paper"],
            "declined": False,
            "decline_reason": None,
            "runtime_s": timeline["duration"],
            "script": spans,
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return path
