from __future__ import annotations

from abc import ABC, abstractmethod
from hashlib import sha256

from identity_resolution.models import (
    ActiveSpeakerLink,
    EvidenceKind,
    MediaAnalysis,
    Observation,
    TimeSpan,
    TranscriptSegment,
    WordTimestamp,
)


class MediaProcessor(ABC):
    """Extracts multimodal identity observations from media."""

    @abstractmethod
    def process(self, media_uri: str) -> MediaAnalysis:
        raise NotImplementedError


class DemoMediaProcessor(MediaProcessor):
    """Deterministic processor used before real diarisation and face models are connected."""

    def process(self, media_uri: str) -> MediaAnalysis:
        first_voice = Observation(
            kind=EvidenceKind.VOICE,
            embedding=_embedding_for(f"{media_uri}:voice:0"),
            span=TimeSpan(0.0, 7.5),
            transcript=TranscriptSegment(
                text="Synthetic transcript segment for the first detected speaker.",
                span=TimeSpan(0.0, 7.5),
                words=[
                    WordTimestamp("Synthetic", 0.0, 0.4, 0.99),
                    WordTimestamp("transcript", 0.4, 0.9, 0.98),
                ],
            ),
            source_track_id="speaker_track_0",
            media_uri=media_uri,
            quality_score=0.91,
        )
        first_face = Observation(
            kind=EvidenceKind.FACE,
            embedding=_embedding_for(f"{media_uri}:face:0"),
            span=TimeSpan(1.2, 7.1),
            source_track_id="face_track_0",
            media_uri=media_uri,
            quality_score=0.94,
            metadata={"detector": "demo_insightface_adapter"},
        )
        second_voice = Observation(
            kind=EvidenceKind.VOICE,
            embedding=_embedding_for(f"{media_uri}:voice:1"),
            span=TimeSpan(8.0, 13.0),
            transcript=TranscriptSegment(
                text="Synthetic transcript segment for the second detected speaker.",
                span=TimeSpan(8.0, 13.0),
            ),
            source_track_id="speaker_track_1",
            media_uri=media_uri,
            quality_score=0.87,
        )
        return MediaAnalysis(
            media_uri=media_uri,
            observations=[
                first_voice,
                first_face,
                second_voice,
            ],
            active_speaker_links=[
                ActiveSpeakerLink(
                    face_observation_id=first_face.observation_id,
                    voice_observation_id=first_voice.observation_id,
                    score=0.88,
                    span=TimeSpan(1.2, 7.1),
                    metadata={"source": "demo_active_speaker_linker"},
                ),
            ],
            transcript_words=[
                WordTimestamp("Synthetic", 0.0, 0.4, 0.99),
                WordTimestamp("transcript", 0.4, 0.9, 0.98),
            ],
        )


def _embedding_for(value: str, dimensions: int = 16) -> list[float]:
    digest = sha256(value.encode("utf-8")).digest()
    raw = [digest[index] / 255.0 for index in range(dimensions)]
    magnitude = sum(item * item for item in raw) ** 0.5
    return [item / magnitude for item in raw]
