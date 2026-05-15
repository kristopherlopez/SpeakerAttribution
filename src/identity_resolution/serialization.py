from __future__ import annotations

from dataclasses import asdict

from identity_resolution.models import (
    ActiveSpeakerLink,
    EvidenceExample,
    Observation,
    Person,
    PersonProfile,
    ResolveJob,
    ResolvedObservation,
    TimeSpan,
    TranscriptSegment,
    UnknownCluster,
    WordTimestamp,
)


def person_to_dict(person: Person) -> dict:
    return asdict(person)


def person_profile_to_dict(profile: PersonProfile) -> dict:
    return {
        "person": person_to_dict(profile.person),
        "verified_examples": [
            example_to_dict(example)
            for example in profile.examples
            if example.status.value == "verified"
        ],
        "candidate_examples": [
            example_to_dict(example)
            for example in profile.examples
            if example.status.value == "candidate"
        ],
        "rejected_examples": [
            example_to_dict(example)
            for example in profile.examples
            if example.status.value == "rejected"
        ],
    }


def word_to_dict(word: WordTimestamp) -> dict:
    return asdict(word)


def timespan_to_dict(span: TimeSpan | None) -> dict | None:
    if span is None:
        return None
    return asdict(span)


def transcript_to_dict(transcript: TranscriptSegment | None) -> dict | None:
    if transcript is None:
        return None
    return {
        "text": transcript.text,
        "span": timespan_to_dict(transcript.span),
        "words": [word_to_dict(word) for word in transcript.words],
    }


def observation_to_dict(observation: Observation) -> dict:
    return {
        "kind": observation.kind.value,
        "embedding": observation.embedding,
        "span": timespan_to_dict(observation.span),
        "transcript": transcript_to_dict(observation.transcript),
        "source_track_id": observation.source_track_id,
        "media_uri": observation.media_uri,
        "quality_score": observation.quality_score,
        "observation_id": observation.observation_id,
        "metadata": observation.metadata,
    }


def example_to_dict(example: EvidenceExample) -> dict:
    return {
        "person_id": example.person_id,
        "kind": example.kind.value,
        "embedding": example.embedding,
        "status": example.status.value,
        "observation_id": example.observation_id,
        "source_cluster_id": example.source_cluster_id,
        "source_job_id": example.source_job_id,
        "score": example.score,
        "example_id": example.example_id,
        "metadata": example.metadata,
    }


def active_speaker_link_to_dict(link: ActiveSpeakerLink) -> dict:
    return {
        "face_observation_id": link.face_observation_id,
        "voice_observation_id": link.voice_observation_id,
        "score": link.score,
        "span": timespan_to_dict(link.span),
        "link_id": link.link_id,
        "status": link.status.value,
        "metadata": link.metadata,
    }


def cluster_to_dict(cluster: UnknownCluster) -> dict:
    return {
        "cluster_type": cluster.cluster_type.value,
        "kind": cluster.kind.value,
        "centroid": cluster.centroid,
        "cluster_id": cluster.cluster_id,
        "observation_ids": cluster.observation_ids,
        "evidence": [observation_to_dict(observation) for observation in cluster.evidence],
        "label_person_id": cluster.label_person_id,
        "candidate_person_id": cluster.candidate_person_id,
        "candidate_score": cluster.candidate_score,
        "status": cluster.status.value,
    }


def resolved_observation_to_dict(resolved: ResolvedObservation) -> dict:
    return {
        "observation": observation_to_dict(resolved.observation),
        "status": resolved.status.value,
        "person_id": resolved.person_id,
        "candidate_person_id": resolved.candidate_person_id,
        "cluster_id": resolved.cluster_id,
        "score": resolved.score,
        "label": resolved.label,
    }


def job_to_dict(job: ResolveJob) -> dict:
    return {
        "media_uri": job.media_uri,
        "observations": [resolved_observation_to_dict(item) for item in job.observations],
        "active_speaker_links": [
            active_speaker_link_to_dict(link) for link in job.active_speaker_links
        ],
        "job_id": job.job_id,
    }
