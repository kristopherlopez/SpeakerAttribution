from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any
from uuid import uuid4


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:12]}"


class EvidenceKind(StrEnum):
    VOICE = "voice"
    FACE = "face"


class ClusterType(StrEnum):
    SPEAKER = "speaker_cluster"
    FACE = "face_cluster"


class EvidenceStatus(StrEnum):
    UNKNOWN = "unknown"
    CANDIDATE = "candidate"
    VERIFIED = "verified"
    REJECTED = "rejected"


class IdentityStatus(StrEnum):
    CANDIDATE = "candidate"
    UNKNOWN = "unknown"
    NEEDS_REVIEW = "needs_review"
    VERIFIED = "verified"


class ReviewDecision(StrEnum):
    CONFIRM = "confirm"
    REJECT = "reject"


def cluster_type_for(kind: EvidenceKind) -> ClusterType:
    if kind == EvidenceKind.VOICE:
        return ClusterType.SPEAKER
    return ClusterType.FACE


@dataclass(slots=True)
class TimeSpan:
    start_seconds: float
    end_seconds: float


@dataclass(slots=True)
class TranscriptSegment:
    text: str
    span: TimeSpan
    words: list["WordTimestamp"] = field(default_factory=list)


@dataclass(slots=True)
class WordTimestamp:
    word: str
    start_seconds: float
    end_seconds: float
    confidence: float | None = None


@dataclass(slots=True)
class Observation:
    kind: EvidenceKind
    embedding: list[float]
    span: TimeSpan | None = None
    transcript: TranscriptSegment | None = None
    source_track_id: str | None = None
    media_uri: str | None = None
    quality_score: float | None = None
    observation_id: str = field(default_factory=lambda: new_id("obs"))
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ActiveSpeakerLink:
    face_observation_id: str
    voice_observation_id: str
    score: float
    span: TimeSpan | None = None
    link_id: str = field(default_factory=lambda: new_id("link"))
    status: EvidenceStatus = EvidenceStatus.CANDIDATE
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Person:
    display_name: str
    person_id: str = field(default_factory=lambda: new_id("person"))
    aliases: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class EvidenceExample:
    person_id: str
    kind: EvidenceKind
    embedding: list[float]
    status: EvidenceStatus
    observation_id: str | None = None
    source_cluster_id: str | None = None
    source_job_id: str | None = None
    score: float | None = None
    example_id: str = field(default_factory=lambda: new_id("example"))
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class PersonProfile:
    person: Person
    examples: list[EvidenceExample] = field(default_factory=list)


@dataclass(slots=True)
class UnknownCluster:
    cluster_type: ClusterType
    kind: EvidenceKind
    centroid: list[float]
    cluster_id: str = field(default_factory=lambda: new_id("cluster"))
    observation_ids: list[str] = field(default_factory=list)
    evidence: list[Observation] = field(default_factory=list)
    label_person_id: str | None = None
    candidate_person_id: str | None = None
    candidate_score: float | None = None
    status: EvidenceStatus = EvidenceStatus.UNKNOWN


@dataclass(slots=True)
class MatchCandidate:
    identity_id: str
    identity_type: str
    score: float
    display_name: str | None = None


@dataclass(slots=True)
class ResolvedObservation:
    observation: Observation
    status: IdentityStatus
    person_id: str | None
    candidate_person_id: str | None
    cluster_id: str | None
    score: float
    label: str


@dataclass(slots=True)
class MediaAnalysis:
    media_uri: str
    observations: list[Observation]
    active_speaker_links: list[ActiveSpeakerLink] = field(default_factory=list)
    transcript_words: list[WordTimestamp] = field(default_factory=list)


@dataclass(slots=True)
class ResolveJob:
    media_uri: str
    observations: list[ResolvedObservation]
    active_speaker_links: list[ActiveSpeakerLink] = field(default_factory=list)
    job_id: str = field(default_factory=lambda: new_id("job"))
