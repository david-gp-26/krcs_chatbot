"""Voice note -> text (AI/ML spec 6.3, 7.2). The transcript is then handled exactly like typed free text.

The spec's model is a Kiswahili fine-tune of Whisper Large-v3-Turbo; the speech-to-text target (WER <= 25%) must be
measured on real CHP audio with `python -m krcs_chatbot.transcription <manifest.jsonl>`. faster-whisper is used
because it decodes OGG/Opus itself and runs on CPU, so KRCS_STT_MODEL must be a CTranslate2 conversion of that model.
No model configured means no transcription: POST /transcribe answers 503 and the channel asks the reporter to type.

With a Kiswahili model as well (KRCS_STT_MODEL_SW), RoutedTranscriber picks the model by the spoken language: on the
30 recorded test notes (Nov 2026) Sauti did best on Kiswahili and Whisper Large-v3-Turbo on English.
"""

from __future__ import annotations

import io
import json
import math
import re
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class AudioRejected(ValueError):
    """The audio could not be decoded, or is longer than allowed."""


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str
    confidence: float  # 0-1, from Whisper's average log-probability; provisional until calibrated on real audio
    duration_seconds: float
    model: str


class Transcriber(Protocol):
    def transcribe(self, audio: bytes, language: str | None) -> Transcript: ...


# Fine-tunes such as Paza and Sauti are trained without timestamps and loop when decoded with them; the token cap
# (per 30-second window, far above what speech needs) stops a model that never ends its text from running for minutes.
DECODE_OPTIONS = {"without_timestamps": True, "condition_on_previous_text": False, "beam_size": 5}


class FasterWhisperTranscriber:
    """Loaded on the first voice note, so a service that never gets one doesn't pay for the model."""

    def __init__(
        self,
        model: str,
        device: str = "cpu",
        compute_type: str = "int8",
        max_seconds: int = 300,
        max_new_tokens: int = 128,
    ) -> None:
        self.model_name = model
        self.device = device
        self.compute_type = compute_type
        self.max_seconds = max_seconds
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(self.model_name, device=self.device, compute_type=self.compute_type)
            return self._model

    def transcribe(self, audio: bytes, language: str | None) -> Transcript:
        import av

        model = self._load()
        try:
            segments, info = model.transcribe(
                io.BytesIO(audio),
                language=language if language in ("en", "sw") else None,
                vad_filter=True,
                max_new_tokens=self.max_new_tokens,
                **DECODE_OPTIONS,
            )
        except av.error.FFmpegError as exc:
            raise AudioRejected(f"audio could not be decoded: {type(exc).__name__}") from exc
        if info.duration > self.max_seconds:
            raise AudioRejected(f"audio is longer than {self.max_seconds} seconds")
        parts = list(segments)  # the work happens here: segments is a generator
        return Transcript(
            text=" ".join(p.text.strip() for p in parts).strip(),
            language=info.language,
            confidence=_confidence([(p.avg_logprob, p.end - p.start) for p in parts]),
            duration_seconds=round(info.duration, 2),
            model=self.model_name,
        )

    def detect(self, audio: bytes) -> dict[str, float]:
        """Probability of each language from the first 30 seconds of speech."""
        import av
        from faster_whisper import decode_audio

        model = self._load()
        try:
            samples = decode_audio(io.BytesIO(audio))
        except av.error.FFmpegError as exc:
            raise AudioRejected(f"audio could not be decoded: {type(exc).__name__}") from exc
        if len(samples) / 16000 > self.max_seconds:
            raise AudioRejected(f"audio is longer than {self.max_seconds} seconds")
        _, _, probabilities = model.detect_language(audio=samples, vad_filter=True)
        return dict(probabilities)


class LanguageDetector(Protocol):
    def detect(self, audio: bytes) -> dict[str, float]: ...


class RoutedTranscriber:
    """Each voice note goes to the model for the language spoken in it, as detected by `detector`.

    Only English and Kiswahili are compared, so a note always goes to one of the two models; mixed speech mostly
    detects as Kiswahili, where the Kiswahili model also did better. A `language` from the caller forces the
    choice, which is how the evaluation scores each model on known languages."""

    def __init__(self, detector: LanguageDetector, models: dict[str, Transcriber]) -> None:
        if set(models) != {"en", "sw"}:
            raise ValueError("RoutedTranscriber needs an 'en' and a 'sw' model")
        self.detector = detector
        self.models = models

    def route(self, audio: bytes) -> str:
        p = self.detector.detect(audio)
        return "en" if p.get("en", 0.0) > p.get("sw", 0.0) else "sw"

    def transcribe(self, audio: bytes, language: str | None) -> Transcript:
        spoken = language if language in self.models else self.route(audio)
        t = self.models[spoken].transcribe(audio, spoken)
        return Transcript(t.text, spoken, t.confidence, t.duration_seconds, t.model)


def build_transcriber(settings) -> Transcriber | None:
    """None when no model is configured. The general model also detects the language when a Kiswahili one is set."""
    if not settings.stt_model:
        return None

    def make(model: str) -> FasterWhisperTranscriber:
        return FasterWhisperTranscriber(
            model,
            settings.model_device,
            settings.stt_compute_type,
            settings.stt_max_seconds,
            settings.stt_max_new_tokens,
        )

    general = make(settings.stt_model)
    if not settings.stt_model_sw:
        return general
    return RoutedTranscriber(general, {"en": general, "sw": make(settings.stt_model_sw)})


def _confidence(segments: list[tuple[float, float]]) -> float:
    """Average log-probability weighted by segment length, as a probability."""
    total = sum(length for _, length in segments)
    if total <= 0:
        return 0.0
    return round(math.exp(sum(logprob * length for logprob, length in segments) / total), 4)


def _words(text: str) -> list[str]:
    return re.sub(r"[^\w' ]+", " ", text.lower()).split()


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Edit distance over words, divided by the length of the reference."""
    ref, hyp = _words(reference), _words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        current = [i]
        for j, h in enumerate(hyp, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (r != h)))
        previous = current
    return previous[-1] / len(ref)


def evaluate(manifest: Path, transcriber: Transcriber, detect: bool = False) -> dict:
    """Corpus WER over a JSONL manifest of {"audio": path relative to the manifest, "text": ..., "language": ...}.
    detect: leave the language to the transcriber, as the channel does, instead of giving it the manifest's."""
    errors = words = 0
    rows = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        got = transcriber.transcribe(
            (manifest.parent / row["audio"]).read_bytes(), None if detect else row.get("language")
        )
        length = len(_words(row["text"]))
        errors += word_error_rate(row["text"], got.text) * length
        words += length
        rows += 1
    return {"clips": rows, "words": words, "wer": round(errors / words, 4) if words else None}


def main(argv: list[str] | None = None) -> None:
    from .config import Settings

    args = argv if argv is not None else sys.argv[1:]
    detect = "--detect" in args
    args = [a for a in args if a != "--detect"]
    if len(args) != 1:
        raise SystemExit("usage: python -m krcs_chatbot.transcription [--detect] <manifest.jsonl>")
    s = Settings.from_env()
    t = build_transcriber(s)
    if t is None:
        raise SystemExit("set KRCS_STT_MODEL first")
    print(
        json.dumps(
            {"model": s.stt_model, "model_sw": s.stt_model_sw, "detect": detect, **evaluate(Path(args[0]), t, detect)}
        )
    )


if __name__ == "__main__":
    main()
