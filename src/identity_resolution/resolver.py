from __future__ import annotations

from identity_resolution.models import (
    ActiveSpeakerLink,
    EvidenceStatus,
    IdentityStatus,
    MatchCandidate,
    Observation,
    ResolvedObservation,
)
from identity_resolution.registry import IdentityRegistry


class IdentityResolver:
    """Resolves model observations without treating model output as ground truth."""

    def __init__(
        self,
        registry: IdentityRegistry,
        candidate_match_threshold: float = 0.82,
        cluster_match_threshold: float = 0.74,
        active_speaker_threshold: float = 0.78,
        known_match_threshold: float | None = None,
    ) -> None:
        if known_match_threshold is not None:
            candidate_match_threshold = known_match_threshold
        if cluster_match_threshold > candidate_match_threshold:
            raise ValueError("cluster_match_threshold should not exceed candidate_match_threshold.")
        self.registry = registry
        self.candidate_match_threshold = candidate_match_threshold
        self.cluster_match_threshold = cluster_match_threshold
        self.active_speaker_threshold = active_speaker_threshold

    def resolve(
        self,
        observations: list[Observation],
        active_speaker_links: list[ActiveSpeakerLink] | None = None,
        source_job_id: str | None = None,
    ) -> list[ResolvedObservation]:
        resolved: list[ResolvedObservation] = []
        for observation in observations:
            person_match = self.registry.find_best_person_match(
                observation.kind,
                observation.embedding,
            )
            if person_match and person_match.score >= self.candidate_match_threshold:
                self.registry.add_person_example(
                    person_id=person_match.identity_id,
                    observation=observation,
                    status=EvidenceStatus.CANDIDATE,
                    source_job_id=source_job_id,
                    score=person_match.score,
                    metadata={"candidate_source": "embedding_similarity"},
                )
                resolved.append(
                    ResolvedObservation(
                        observation=observation,
                        status=IdentityStatus.CANDIDATE,
                        person_id=None,
                        candidate_person_id=person_match.identity_id,
                        cluster_id=None,
                        score=person_match.score,
                        label=person_match.display_name or person_match.identity_id,
                    )
                )
                continue

            cluster_match = self.registry.find_best_cluster_match(
                observation.kind,
                observation.embedding,
            )
            if cluster_match and cluster_match.score >= self.cluster_match_threshold:
                cluster = self.registry.add_observation_to_cluster(
                    cluster_match.identity_id,
                    observation,
                )
                resolved.append(
                    ResolvedObservation(
                        observation=observation,
                        status=IdentityStatus.NEEDS_REVIEW,
                        person_id=None,
                        candidate_person_id=None,
                        cluster_id=cluster.cluster_id,
                        score=cluster_match.score,
                        label=cluster.cluster_id,
                    )
                )
                continue

            cluster = self.registry.create_cluster(observation)
            resolved.append(
                ResolvedObservation(
                    observation=observation,
                    status=IdentityStatus.UNKNOWN,
                    person_id=None,
                    candidate_person_id=None,
                    cluster_id=cluster.cluster_id,
                    score=0.0,
                    label=cluster.cluster_id,
                )
            )
        self._apply_active_speaker_candidates(
            resolved=resolved,
            active_speaker_links=active_speaker_links or [],
            source_job_id=source_job_id,
        )
        return resolved

    def rescore_unknown_clusters(self) -> list[dict]:
        candidates: list[dict] = []
        for cluster in self.registry.list_clusters(include_labeled=False):
            if cluster.status == EvidenceStatus.REJECTED:
                continue
            match = self.registry.find_best_person_match(cluster.kind, cluster.centroid)
            if not match or match.score < self.candidate_match_threshold:
                continue
            updated = self.registry.set_cluster_candidate(
                cluster_id=cluster.cluster_id,
                person_id=match.identity_id,
                score=match.score,
            )
            candidates.append(
                {
                    "cluster_id": updated.cluster_id,
                    "candidate_person_id": match.identity_id,
                    "score": match.score,
                    "display_name": match.display_name,
                }
            )
        return candidates

    def _apply_active_speaker_candidates(
        self,
        resolved: list[ResolvedObservation],
        active_speaker_links: list[ActiveSpeakerLink],
        source_job_id: str | None,
    ) -> None:
        by_observation_id = {
            item.observation.observation_id: item
            for item in resolved
        }
        for link in active_speaker_links:
            if link.score < self.active_speaker_threshold:
                continue
            face_result = by_observation_id.get(link.face_observation_id)
            voice_result = by_observation_id.get(link.voice_observation_id)
            if face_result is None or voice_result is None:
                continue
            if voice_result.candidate_person_id or voice_result.person_id:
                continue
            candidate = self._candidate_from_face(face_result)
            if candidate is None:
                continue

            score = min(face_result.score, link.score)
            voice_result.status = IdentityStatus.CANDIDATE
            voice_result.candidate_person_id = candidate.identity_id
            voice_result.score = score
            voice_result.label = candidate.display_name or candidate.identity_id
            self.registry.add_person_example(
                person_id=candidate.identity_id,
                observation=voice_result.observation,
                status=EvidenceStatus.CANDIDATE,
                source_cluster_id=voice_result.cluster_id,
                source_job_id=source_job_id,
                score=score,
                metadata={
                    "candidate_source": "active_speaker_link",
                    "active_speaker_link_id": link.link_id,
                    "face_observation_id": link.face_observation_id,
                },
            )

    def _candidate_from_face(self, resolved: ResolvedObservation) -> MatchCandidate | None:
        person_id = resolved.person_id or resolved.candidate_person_id
        if person_id is None:
            return None
        profile = self.registry.get_person(person_id)
        if profile is None:
            return None
        return MatchCandidate(
            identity_id=person_id,
            identity_type="person",
            score=resolved.score,
            display_name=profile.person.display_name,
        )
