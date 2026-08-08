"""Grounded, provenance-preserving narration generation for accepted papers."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from config import Settings, get_settings
from trust_gate import TrustDecision, TrustGate
from utils import configure_logging, get_logger


CLAIM_TYPES = frozenset(
    {"background", "method", "result", "caveat", "scope", "conclusion", "transition"}
)
CAVEAT_PATTERN = re.compile(
    r"\b(?:limitation|limited|only|up to|capped|not significant|"
    r"not statistically significant|no improvement|did not improve|fails?|failure|"
    r"however|although)\b",
    re.IGNORECASE,
)
NUMBER_PATTERN = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:\s*[x×%])?", re.I)
HEDGE_SOURCE_PATTERN = re.compile(
    r"\b(?:not statistically significant|not significant|does not help|did not improve|"
    r"no improvement|limited to|capped at|only evaluated|untested|within uncertainty)\b",
    re.IGNORECASE,
)
STRONGER_CLAIM_PATTERN = re.compile(
    r"\b(?:proves?|demonstrates?|significantly improves?|outperforms?|guarantees?|"
    r"always improves?|solves?)\b",
    re.IGNORECASE,
)
TRANSITION_PATTERN = re.compile(
    r"^(?:next|now|with that context|the paper then|let's turn|finally|in summary)\b",
    re.IGNORECASE,
)


class GenerationError(RuntimeError):
    """Raised when unverified script generation cannot safely complete."""


class ModelOutputError(GenerationError):
    """Raised when a structured model response violates the source contract."""


@dataclass(frozen=True, slots=True)
class SourceUnit:
    """One ordered source region supplied to the model as bounded context."""

    id: str
    page: int
    bbox: list[float]
    text: str
    block_type: str
    order: int
    column: str = "unknown"
    visual: str | None = None
    priority: str = "normal"
    source_ids: tuple[str, ...] = ()
    caveat_source_ids: tuple[str, ...] = ()
    source_texts: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class NarrationUnit:
    """A provenance-bearing, unverified narration statement."""

    id: str
    text: str
    source: tuple[str, ...]
    visual: str | None
    kind: str
    claim_type: str
    numbers: tuple[str, ...]
    verification_status: str = "unverified"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready narration unit."""
        return {
            "id": self.id,
            "text": self.text,
            "source": list(self.source),
            "visual": self.visual,
            "kind": self.kind,
            "claim_type": self.claim_type,
            "numbers": list(self.numbers),
            "verification_status": self.verification_status,
        }


@dataclass(frozen=True, slots=True)
class ProvenanceAudit:
    """Audit information required before persisting an unverified script."""

    substantive_unit_count: int
    substantive_units_with_valid_source: int
    provenance_coverage_percent: float
    generated_numeric_expressions: tuple[str, ...]
    unsupported_numeric_expressions: tuple[str, ...]
    caveat_candidate_blocks: tuple[str, ...]
    caveat_candidate_blocks_represented: tuple[str, ...]
    total_word_count: int

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-ready audit data."""
        return {
            "substantive_unit_count": self.substantive_unit_count,
            "substantive_units_with_valid_source": self.substantive_units_with_valid_source,
            "provenance_coverage_percent": self.provenance_coverage_percent,
            "generated_numeric_expressions": list(self.generated_numeric_expressions),
            "unsupported_numeric_expressions": list(self.unsupported_numeric_expressions),
            "caveat_candidate_blocks": list(self.caveat_candidate_blocks),
            "caveat_candidate_blocks_represented": list(
                self.caveat_candidate_blocks_represented
            ),
            "total_word_count": self.total_word_count,
        }


@dataclass(frozen=True, slots=True)
class NarrationScript:
    """An unverified narration script assembled in source reading order."""

    paper: str
    declined: bool
    word_count: int
    units: tuple[NarrationUnit, ...]
    audit: ProvenanceAudit

    def to_dict(self) -> dict[str, Any]:
        """Return the required unverified script JSON payload."""
        return {
            "paper": self.paper,
            "declined": self.declined,
            "word_count": self.word_count,
            "units": [unit.to_dict() for unit in self.units],
            "provenance_audit": self.audit.to_dict(),
        }


class StructuredModelClient(Protocol):
    """Minimal interface permitting offline model fixtures in tests."""

    def generate_json(self, prompt: str) -> str:
        """Return one structured JSON response for one bounded source prompt."""


class GeminiClient:
    """Google GenAI structured-output adapter with bounded retries."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._api_key = settings.gemini_api_key or os.getenv("GEMINI_API_KEY")
        self.request_count = 0
        self.successful_responses = 0
        self.rejected_responses = 0
        self.retry_count = 0
        self.final_failures = 0

    def generate_json(self, prompt: str) -> str:
        """Request JSON from Gemini, retrying only transient SDK failures."""
        if not self._api_key:
            raise GenerationError("GEMINI_API_KEY is not configured.")
        try:
            from google import genai
        except ImportError as error:
            raise GenerationError("google-genai SDK is not installed.") from error

        client = genai.Client(api_key=self._api_key)
        last_error: Exception | None = None
        for attempt in range(1, self._settings.gemini_max_retries + 1):
            try:
                self.request_count += 1
                response = client.models.generate_content(
                    model=self._settings.gemini_model,
                    contents=prompt,
                    config={
                        "temperature": self._settings.gemini_temperature,
                        "response_mime_type": "application/json",
                    },
                )
                if not response.text:
                    raise GenerationError("Gemini returned an empty response.")
                self.successful_responses += 1
                return response.text
            except Exception as error:  # SDK exception types vary across releases.
                last_error = error
                if (
                    attempt == self._settings.gemini_max_retries
                    or not self._is_transient_error(error)
                ):
                    break
                self.retry_count += 1
                time.sleep(0.5 * attempt)
        self.final_failures += 1
        raise GenerationError(f"Gemini request failed after retries: {last_error}")

    @staticmethod
    def _is_transient_error(error: Exception) -> bool:
        """Retry only rate-limit and server failures, never bad credentials."""
        status_code = getattr(error, "code", None) or getattr(error, "status_code", None)
        try:
            status = int(status_code)
        except (TypeError, ValueError):
            match = re.search(r"\b([45]\d{2})\b", str(error))
            status = int(match.group(1)) if match else 0
        return status == 429 or 500 <= status < 600

    def execution_stats(self) -> dict[str, int | str]:
        """Return safe API counters without exposing configuration values."""
        return {
            "model": self._settings.gemini_model,
            "requests": self.request_count,
            "successful_responses": self.successful_responses,
            "rejected_responses": self.rejected_responses,
            "retries": self.retry_count,
            "final_failures": self.final_failures,
        }


class AiEngine:
    """Generate small, source-grounded narration units in reading order."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._logger = get_logger(__name__)
        self._prompt_template = self._load_prompt_template()
        self.last_run_stats: dict[str, int | bool] = {}
        self._last_skipped_blocks = 0

    def generate(
        self,
        layout: Mapping[str, Any],
        trust_decision: TrustDecision,
        model_client: StructuredModelClient | None = None,
    ) -> NarrationScript:
        """Generate an unverified script from accepted, ordered layout blocks."""
        if trust_decision.declined:
            raise GenerationError(
                "Narration generation is blocked because the Trust Gate declined this paper."
            )
        client = model_client or GeminiClient(self._settings)
        paper = str(layout.get("paper", "unknown.pdf"))
        source_units = self.build_source_units(layout)
        candidates: list[tuple[int, NarrationUnit]] = []
        rejected: list[str] = []
        cache_hits = 0
        request_count = 0
        quota_exhausted = False

        for source_unit in source_units:
            try:
                prompt = self.build_prompt(source_unit)
                response = self._read_cached_response(prompt)
                if response is None:
                    response = client.generate_json(prompt)
                    self._write_cached_response(prompt, response)
                    request_count += 1
                else:
                    cache_hits += 1
                units = self._validate_response(response, source_unit)
                candidates.extend((source_unit.order, unit) for unit in units)
            except ModelOutputError as error:
                rejected.append(f"{source_unit.id}: {error}")
                self._logger.warning("Rejected model output for %s: %s", source_unit.id, error)
            except GenerationError as error:
                if "429" in str(error) or "RESOURCE_EXHAUSTED" in str(error):
                    quota_exhausted = True
                    self._logger.warning("Quota exhausted; assembling partial script.")
                    break
                raise

        candidates.extend(self._missing_caveat_fallbacks(candidates, source_units))
        assembled = self._assemble(candidates, source_units)
        script = self._build_script(paper, assembled, source_units)
        if script.audit.provenance_coverage_percent < 100:
            raise GenerationError("Provenance coverage is below 100%; refusing to save script.")
        if script.audit.unsupported_numeric_expressions:
            raise GenerationError("Unsupported generated numbers remain; refusing to save script.")
        self.last_run_stats = {
            "gemini_requests": request_count,
            "cache_hits": cache_hits,
            "blocks_skipped": self._last_skipped_blocks,
            "blocks_merged": sum(len(unit.source_ids) - 1 for unit in source_units),
            "complete": not quota_exhausted,
            "rejected_outputs": len(rejected),
        }
        self._logger.info(
            "Unverified script generated: paper=%s; units=%d; rejected_outputs=%d",
            paper,
            len(script.units),
            len(rejected),
        )
        return script

    def build_source_units(self, layout: Mapping[str, Any]) -> list[SourceUnit]:
        """Create bounded source contexts from the recovered reading order."""
        visual_by_caption = {
            str(binding["caption_block_id"]): str(binding["figure_id"])
            for binding in layout.get("figure_caption_bindings", [])
            if isinstance(binding, Mapping)
        }
        blocks = sorted(
            (block for block in layout.get("blocks", []) if isinstance(block, Mapping)),
            key=lambda block: int(block.get("order", 0)),
        )
        source_units: list[SourceUnit] = []
        raw_units: list[SourceUnit] = []
        for block in blocks:
            text = str(block.get("text", "")).strip()
            if not text:
                continue
            source_id = str(block.get("id", ""))
            if not source_id:
                continue
            raw_units.append(
                SourceUnit(
                    id=source_id,
                    page=int(block.get("page", 0)),
                    bbox=[float(value) for value in block.get("bbox", [])],
                    text=text,
                    block_type=str(block.get("type", "unknown")),
                    order=int(block.get("order", len(source_units) + 1)),
                    column=str(block.get("column", "unknown")),
                    visual=visual_by_caption.get(source_id),
                    priority=(
                        "mandatory_candidate"
                        if CAVEAT_PATTERN.search(text)
                        else "normal"
                    ),
                    source_ids=(source_id,),
                    caveat_source_ids=(source_id,) if CAVEAT_PATTERN.search(text) else (),
                    source_texts=((source_id, text),),
                )
            )
        kept = [unit for unit in raw_units if not self._should_skip_source(unit)]
        self._last_skipped_blocks = len(raw_units) - len(kept)
        return self._merge_adjacent_sources(kept)

    def build_prompt(self, source_unit: SourceUnit) -> str:
        """Fill the external prompt template for exactly one source region."""
        return self._prompt_template.format(
            source_id=source_unit.id,
            page=source_unit.page,
            bbox=json.dumps(source_unit.bbox),
            block_type=source_unit.block_type,
            priority=source_unit.priority,
            visual=source_unit.visual or "null",
            source_text=source_unit.text,
        )

    def save_script(self, script: NarrationScript) -> tuple[Path, Path]:
        """Write unverified JSON and a readable text preview after the audit passes."""
        self._settings.output_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(script.paper).stem
        json_path = self._settings.output_dir / f"{stem}_script_unverified.json"
        text_path = self._settings.output_dir / f"{stem}_script_unverified.txt"
        json_path.write_text(
            json.dumps(script.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        text_path.write_text(
            "\n\n".join(unit.text for unit in script.units) + "\n",
            encoding="utf-8",
        )
        return json_path, text_path

    def _validate_response(
        self,
        response: str,
        source_unit: SourceUnit,
    ) -> list[NarrationUnit]:
        """Reject malformed, ungrounded, numeric-unsafe, or hedge-risky outputs."""
        try:
            payload = json.loads(response)
        except json.JSONDecodeError as error:
            raise ModelOutputError("Malformed JSON response.") from error
        raw_units = payload.get("units") if isinstance(payload, Mapping) else None
        if not isinstance(raw_units, list):
            raise ModelOutputError("Response must contain a 'units' list.")

        accepted: list[NarrationUnit] = []
        for index, raw_unit in enumerate(raw_units, start=1):
            if not isinstance(raw_unit, Mapping):
                raise ModelOutputError("Narration units must be JSON objects.")
            text = str(raw_unit.get("text", "")).strip()
            claim_type = str(raw_unit.get("claim_type", ""))
            source_ids = raw_unit.get("source_ids", [])
            if claim_type not in CLAIM_TYPES:
                raise ModelOutputError("Narration unit has an unsupported claim type.")
            if not isinstance(source_ids, list) or any(str(source_id) != source_unit.id for source_id in source_ids):
                raise ModelOutputError("Narration unit references an unavailable source ID.")

            kind = "transition" if claim_type == "transition" else "substantive"
            if kind == "substantive" and (not text or not source_ids):
                raise ModelOutputError("Substantive narration requires text and provenance.")
            if kind == "transition":
                if source_ids or not text or not TRANSITION_PATTERN.match(text):
                    raise ModelOutputError("Transition must be non-factual and source-free.")

            numbers = tuple(self._extract_numbers(text))
            if kind == "substantive" and not self._numbers_supported(numbers, source_unit.text):
                raise ModelOutputError("Narration contains a number unsupported by its source.")
            if kind == "substantive" and self._has_hedge_risk(text, source_unit.text):
                raise ModelOutputError("Narration strengthens a hedge or negative source finding.")

            visual_hint = raw_unit.get("visual_hint")
            visual = None
            if visual_hint is not None:
                if str(visual_hint) != source_unit.visual:
                    raise ModelOutputError("Narration requests a figure unavailable to its source.")
                visual = source_unit.visual
            accepted.append(
                NarrationUnit(
                    id=f"pending_{source_unit.order:03d}_{index:02d}",
                    text=text,
                    source=source_unit.source_ids,
                    visual=visual,
                    kind=kind,
                    claim_type=claim_type,
                    numbers=numbers,
                )
            )
        return accepted

    def _assemble(
        self,
        candidates: Sequence[tuple[int, NarrationUnit]],
        source_units: Sequence[SourceUnit],
    ) -> list[NarrationUnit]:
        """Keep document order and avoid dropping mandatory caveat candidates."""
        ordered = [unit for _, unit in sorted(candidates, key=lambda item: item[0])]
        if self._word_count(ordered) <= self._settings.script_max_words:
            return self._with_final_ids(ordered)
        mandatory_ids = {
            source.id for source in source_units if source.priority == "mandatory_candidate"
        }
        retained: list[NarrationUnit] = []
        for unit in ordered:
            is_mandatory = bool(set(unit.source) & mandatory_ids)
            if is_mandatory or (
                self._word_count([*retained, unit]) <= self._settings.script_max_words
            ):
                retained.append(unit)
        return self._with_final_ids(retained)

    def _build_script(
        self,
        paper: str,
        units: Sequence[NarrationUnit],
        source_units: Sequence[SourceUnit],
    ) -> NarrationScript:
        """Create the script and its blocking provenance audit."""
        audit = self.audit(units, source_units)
        return NarrationScript(
            paper=paper,
            declined=False,
            word_count=audit.total_word_count,
            units=tuple(units),
            audit=audit,
        )

    def audit(
        self,
        units: Sequence[NarrationUnit],
        source_units: Sequence[SourceUnit],
    ) -> ProvenanceAudit:
        """Audit every substantive output before it is persisted downstream."""
        sources = {
            source_id: source
            for source in source_units
            for source_id in source.source_ids
        }
        substantive = [unit for unit in units if unit.kind == "substantive"]
        valid = [
            unit
            for unit in substantive
            if unit.source and all(source_id in sources for source_id in unit.source)
        ]
        generated_numbers = tuple(number for unit in units for number in unit.numbers)
        unsupported = tuple(
            number
            for unit in substantive
            for number in unit.numbers
            if not self._numbers_supported(
                (number,),
                " ".join(sources[source_id].text for source_id in unit.source),
            )
        )
        caveat_ids = tuple(
            source_id
            for source in source_units
            for source_id in source.caveat_source_ids
        )
        represented = tuple(
            source_id
            for source_id in caveat_ids
            if any(source_id in unit.source for unit in substantive)
        )
        coverage = 100.0 if not substantive else 100 * len(valid) / len(substantive)
        return ProvenanceAudit(
            substantive_unit_count=len(substantive),
            substantive_units_with_valid_source=len(valid),
            provenance_coverage_percent=coverage,
            generated_numeric_expressions=generated_numbers,
            unsupported_numeric_expressions=unsupported,
            caveat_candidate_blocks=caveat_ids,
            caveat_candidate_blocks_represented=represented,
            total_word_count=self._word_count(units),
        )

    @staticmethod
    def _extract_numbers(text: str) -> list[str]:
        """Extract numeric expressions that must remain grounded in source text."""
        return [match.group(0).replace(" ", "") for match in NUMBER_PATTERN.finditer(text)]

    def _numbers_supported(self, numbers: Sequence[str], source_text: str) -> bool:
        """Require every generated numeric expression to appear in cited text."""
        source_numbers = set(self._extract_numbers(source_text))
        return all(number in source_numbers for number in numbers)

    @staticmethod
    def _has_hedge_risk(generated_text: str, source_text: str) -> bool:
        """Reject stronger phrasing when a source contains an explicit hedge."""
        if not HEDGE_SOURCE_PATTERN.search(source_text):
            return False
        if not STRONGER_CLAIM_PATTERN.search(generated_text):
            return False
        return not HEDGE_SOURCE_PATTERN.search(generated_text)

    @staticmethod
    def _word_count(units: Sequence[NarrationUnit]) -> int:
        """Count words for approximate spoken-duration control."""
        return sum(len(unit.text.split()) for unit in units)

    @staticmethod
    def _with_final_ids(units: Sequence[NarrationUnit]) -> list[NarrationUnit]:
        """Assign stable sequence IDs only after final assembly."""
        return [
            NarrationUnit(
                id=f"narration_{index:03d}",
                text=unit.text,
                source=unit.source,
                visual=unit.visual,
                kind=unit.kind,
                claim_type=unit.claim_type,
                numbers=unit.numbers,
            )
            for index, unit in enumerate(units, start=1)
        ]

    def _load_prompt_template(self) -> str:
        """Load the dedicated one-source prompt without embedding it in client code."""
        prompt_path = self._settings.prompts_dir / "narration_unit_prompt.txt"
        try:
            return prompt_path.read_text(encoding="utf-8")
        except OSError as error:
            raise GenerationError(f"Could not load prompt template: {prompt_path}") from error

    @staticmethod
    def _should_skip_source(source: SourceUnit) -> bool:
        """Skip empty boilerplate regions that cannot add narration value."""
        compact = " ".join(source.text.split())
        return not compact or compact.isdigit() or bool(
            re.match(r"^(?:references|acknowledg(?:e)?ments?)\b", compact, re.I)
        )

    @staticmethod
    def _merge_adjacent_sources(sources: Sequence[SourceUnit]) -> list[SourceUnit]:
        """Merge contiguous prose/heading regions while retaining every source ID."""
        merged: list[SourceUnit] = []
        for source in sources:
            if merged and AiEngine._can_merge(merged[-1], source):
                previous = merged[-1]
                merged[-1] = SourceUnit(
                    id=previous.id, page=previous.page, bbox=previous.bbox,
                    text=f"{previous.text}\n\n[Source ID: {source.id}]\n{source.text}",
                    block_type=previous.block_type, order=previous.order, column=previous.column,
                    visual=previous.visual, priority=("mandatory_candidate" if "mandatory_candidate" in {previous.priority, source.priority} else "normal"),
                    source_ids=(*previous.source_ids, *source.source_ids),
                    caveat_source_ids=(*previous.caveat_source_ids, *source.caveat_source_ids),
                    source_texts=(*previous.source_texts, *source.source_texts),
                )
            else:
                merged.append(source)
        return merged

    @staticmethod
    def _can_merge(first: SourceUnit, second: SourceUnit) -> bool:
        return (
            first.page == second.page
            and first.block_type in {"heading", "text"}
            and second.block_type in {"heading", "text"}
            and first.column == second.column
            and first.visual is None
            and second.visual is None
        )

    def _cache_path(self, prompt: str) -> Path:
        digest = hashlib.sha256(
            f"{self._settings.gemini_model}\0{prompt}".encode("utf-8")
        ).hexdigest()
        path = self._settings.output_dir / "gemini_cache"
        path.mkdir(parents=True, exist_ok=True)
        return path / f"{digest}.json"

    def _read_cached_response(self, prompt: str) -> str | None:
        path = self._cache_path(prompt)
        try:
            return path.read_text(encoding="utf-8") if path.is_file() else None
        except OSError:
            return None

    def _write_cached_response(self, prompt: str, response: str) -> None:
        self._cache_path(prompt).write_text(response, encoding="utf-8")

    def _missing_caveat_fallbacks(
        self,
        candidates: Sequence[tuple[int, NarrationUnit]],
        sources: Sequence[SourceUnit],
    ) -> list[tuple[int, NarrationUnit]]:
        """Preserve omitted caveat source text without introducing new facts."""
        represented = {source_id for _, unit in candidates for source_id in unit.source}
        fallbacks = []
        for source in sources:
            texts = dict(source.source_texts)
            for source_id in source.caveat_source_ids:
                if source_id not in represented:
                    text = texts[source_id]
                    fallbacks.append((source.order, NarrationUnit(
                        id=f"fallback_{source_id}", text=text, source=(source_id,),
                        visual=None, kind="substantive", claim_type="caveat",
                        numbers=tuple(self._extract_numbers(text)),
                    )))
        return fallbacks


def main() -> int:
    """Run a live P01 generation only when Gemini credentials are configured."""
    parser = argparse.ArgumentParser(description="Generate an unverified grounded script.")
    parser.add_argument("layout_json", type=Path)
    parser.add_argument("raw_json", type=Path)
    arguments = parser.parse_args()
    settings = get_settings()
    configure_logging(settings.log_level, settings.logs_dir)
    if not settings.gemini_api_key and not os.getenv("GEMINI_API_KEY"):
        print("Live Gemini test skipped: GEMINI_API_KEY not configured.")
        return 0
    layout = json.loads(arguments.layout_json.read_text(encoding="utf-8"))
    raw_document = json.loads(arguments.raw_json.read_text(encoding="utf-8"))
    decision = TrustGate().evaluate(raw_document)
    engine = AiEngine(settings)
    client = GeminiClient(settings)
    try:
        script = engine.generate(layout, decision, client)
        json_path, _ = engine.save_script(script)
    except GenerationError as error:
        print(f"Generation failed: {error}")
        print(f"API execution statistics: {client.execution_stats()}")
        return 1
    for unit in script.units:
        print(
            f"{unit.id} | {unit.claim_type} | {list(unit.source)} | "
            f"{unit.visual} | {unit.text}"
        )
    print(f"Provenance audit: {script.audit.to_dict()}")
    print(f"API execution statistics: {client.execution_stats()}")
    print(f"Script JSON: {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
