from __future__ import annotations

from dataclasses import replace

from identity_resolution.models import (
    ClusterType,
    EvidenceExample,
    EvidenceKind,
    EvidenceStatus,
    MatchCandidate,
    Observation,
    Person,
    PersonProfile,
    UnknownCluster,
    cluster_type_for,
)
from identity_resolution.vector import centroid, cosine_similarity


class IdentityRegistry:
    """Mutable identity registry.

    The in-memory implementation keeps the API easy to run during early iteration.
    Replace this with a durable store and vector index before production use.
    """

    def __init__(self) -> None:
        self._people: dict[str, PersonProfile] = {}
        self._clusters: dict[str, UnknownCluster] = {}

    def create_person(
        self,
        display_name: str,
        aliases: list[str] | None = None,
        metadata: dict | None = None,
    ) -> Person:
        person = Person(
            display_name=display_name,
            aliases=aliases or [],
            metadata=metadata or {},
        )
        self._people[person.person_id] = PersonProfile(person=person)
        return person

    def list_people(self) -> list[PersonProfile]:
        return list(self._people.values())

    def get_person(self, person_id: str) -> PersonProfile | None:
        return self._people.get(person_id)

    def add_person_embedding(
        self,
        person_id: str,
        kind: EvidenceKind,
        embedding: list[float],
        status: EvidenceStatus = EvidenceStatus.VERIFIED,
        metadata: dict | None = None,
    ) -> EvidenceExample:
        profile = self._require_person(person_id)
        example = EvidenceExample(
            person_id=person_id,
            kind=kind,
            embedding=embedding,
            status=status,
            metadata=metadata or {},
        )
        profile.examples.append(example)
        return example

    def add_person_example(
        self,
        person_id: str,
        observation: Observation,
        status: EvidenceStatus,
        source_cluster_id: str | None = None,
        source_job_id: str | None = None,
        score: float | None = None,
        metadata: dict | None = None,
    ) -> EvidenceExample:
        profile = self._require_person(person_id)
        example = EvidenceExample(
            person_id=person_id,
            kind=observation.kind,
            embedding=observation.embedding,
            status=status,
            observation_id=observation.observation_id,
            source_cluster_id=source_cluster_id,
            source_job_id=source_job_id,
            score=score,
            metadata=metadata or {},
        )
        profile.examples.append(example)
        return example

    def list_person_examples(
        self,
        person_id: str,
        status: EvidenceStatus | None = None,
        kind: EvidenceKind | None = None,
    ) -> list[EvidenceExample]:
        profile = self._require_person(person_id)
        examples = profile.examples
        if status is not None:
            examples = [example for example in examples if example.status == status]
        if kind is not None:
            examples = [example for example in examples if example.kind == kind]
        return list(examples)

    def find_best_person_match(
        self,
        kind: EvidenceKind,
        embedding: list[float],
    ) -> MatchCandidate | None:
        best: MatchCandidate | None = None
        for profile in self._people.values():
            vectors = [
                example.embedding
                for example in profile.examples
                if example.kind == kind and example.status == EvidenceStatus.VERIFIED
            ]
            if not vectors:
                continue
            score = max(cosine_similarity(embedding, vector) for vector in vectors)
            if best is None or score > best.score:
                best = MatchCandidate(
                    identity_id=profile.person.person_id,
                    identity_type="person",
                    score=score,
                    display_name=profile.person.display_name,
                )
        return best

    def find_best_cluster_match(
        self,
        kind: EvidenceKind,
        embedding: list[float],
        cluster_type: ClusterType | None = None,
    ) -> MatchCandidate | None:
        best: MatchCandidate | None = None
        expected_type = cluster_type or cluster_type_for(kind)
        for cluster in self._clusters.values():
            if (
                cluster.kind != kind
                or cluster.cluster_type != expected_type
                or cluster.label_person_id
                or cluster.status == EvidenceStatus.REJECTED
            ):
                continue
            score = cosine_similarity(embedding, cluster.centroid)
            if best is None or score > best.score:
                best = MatchCandidate(
                    identity_id=cluster.cluster_id,
                    identity_type="cluster",
                    score=score,
                )
        return best

    def add_observation_to_cluster(
        self,
        cluster_id: str,
        observation: Observation,
    ) -> UnknownCluster:
        cluster = self._require_cluster(cluster_id)
        if cluster.kind != observation.kind:
            raise ValueError(f"Cluster {cluster_id} accepts {cluster.kind}, got {observation.kind}.")
        evidence = [*cluster.evidence, observation]
        updated = replace(
            cluster,
            evidence=evidence,
            observation_ids=[*cluster.observation_ids, observation.observation_id],
            centroid=centroid([item.embedding for item in evidence]),
        )
        self._clusters[cluster_id] = updated
        return updated

    def create_cluster(self, observation: Observation) -> UnknownCluster:
        cluster = UnknownCluster(
            cluster_type=cluster_type_for(observation.kind),
            kind=observation.kind,
            centroid=observation.embedding,
            evidence=[observation],
            observation_ids=[observation.observation_id],
        )
        self._clusters[cluster.cluster_id] = cluster
        return cluster

    def get_cluster(self, cluster_id: str) -> UnknownCluster | None:
        return self._clusters.get(cluster_id)

    def list_clusters(
        self,
        include_labeled: bool = False,
        cluster_type: ClusterType | None = None,
    ) -> list[UnknownCluster]:
        clusters = list(self._clusters.values())
        if include_labeled:
            filtered = clusters
        else:
            filtered = [cluster for cluster in clusters if not cluster.label_person_id]
        if cluster_type is not None:
            filtered = [cluster for cluster in filtered if cluster.cluster_type == cluster_type]
        return filtered

    def label_cluster(
        self,
        cluster_id: str,
        person_id: str,
        promote_evidence: bool = True,
        source_job_id: str | None = None,
    ) -> UnknownCluster:
        cluster = self._require_cluster(cluster_id)
        self._require_person(person_id)
        if promote_evidence:
            for observation in cluster.evidence:
                self.add_person_example(
                    person_id=person_id,
                    observation=observation,
                    status=EvidenceStatus.VERIFIED,
                    source_cluster_id=cluster_id,
                    source_job_id=source_job_id,
                )
        labeled = replace(
            cluster,
            label_person_id=person_id,
            candidate_person_id=None,
            candidate_score=None,
            status=EvidenceStatus.VERIFIED,
        )
        self._clusters[cluster_id] = labeled
        return labeled

    def reject_cluster(self, cluster_id: str, person_id: str | None = None) -> UnknownCluster:
        cluster = self._require_cluster(cluster_id)
        if person_id is not None:
            self._require_person(person_id)
            for observation in cluster.evidence:
                self.add_person_example(
                    person_id=person_id,
                    observation=observation,
                    status=EvidenceStatus.REJECTED,
                    source_cluster_id=cluster_id,
                )
        rejected = replace(
            cluster,
            candidate_person_id=None,
            candidate_score=None,
            status=EvidenceStatus.REJECTED,
        )
        self._clusters[cluster_id] = rejected
        return rejected

    def set_cluster_candidate(
        self,
        cluster_id: str,
        person_id: str,
        score: float,
    ) -> UnknownCluster:
        cluster = self._require_cluster(cluster_id)
        self._require_person(person_id)
        candidate = replace(
            cluster,
            candidate_person_id=person_id,
            candidate_score=score,
            status=EvidenceStatus.CANDIDATE,
        )
        self._clusters[cluster_id] = candidate
        return candidate

    def merge_clusters(self, target_cluster_id: str, source_cluster_id: str) -> UnknownCluster:
        target = self._require_cluster(target_cluster_id)
        source = self._require_cluster(source_cluster_id)
        if target.kind != source.kind or target.cluster_type != source.cluster_type:
            raise ValueError("Only clusters with the same evidence kind can be merged.")
        evidence = [*target.evidence, *source.evidence]
        merged = replace(
            target,
            evidence=evidence,
            observation_ids=[item.observation_id for item in evidence],
            centroid=centroid([item.embedding for item in evidence]),
        )
        self._clusters[target_cluster_id] = merged
        del self._clusters[source_cluster_id]
        return merged

    def split_cluster(self, cluster_id: str, observation_ids: list[str]) -> UnknownCluster:
        cluster = self._require_cluster(cluster_id)
        moving = [
            observation
            for observation in cluster.evidence
            if observation.observation_id in set(observation_ids)
        ]
        if not moving:
            raise ValueError("No requested observations were found in the cluster.")

        remaining = [
            observation
            for observation in cluster.evidence
            if observation.observation_id not in set(observation_ids)
        ]
        if not remaining:
            raise ValueError("Cannot split all observations out of a cluster.")

        updated_source = replace(
            cluster,
            evidence=remaining,
            observation_ids=[observation.observation_id for observation in remaining],
            centroid=centroid([observation.embedding for observation in remaining]),
            candidate_person_id=None,
            candidate_score=None,
            status=EvidenceStatus.UNKNOWN,
        )
        new_cluster = UnknownCluster(
            cluster_type=cluster.cluster_type,
            kind=cluster.kind,
            centroid=centroid([observation.embedding for observation in moving]),
            evidence=moving,
            observation_ids=[observation.observation_id for observation in moving],
        )
        self._clusters[cluster_id] = updated_source
        self._clusters[new_cluster.cluster_id] = new_cluster
        return new_cluster

    def _require_person(self, person_id: str) -> PersonProfile:
        profile = self._people.get(person_id)
        if not profile:
            raise KeyError(f"Unknown person_id: {person_id}")
        return profile

    def _require_cluster(self, cluster_id: str) -> UnknownCluster:
        cluster = self._clusters.get(cluster_id)
        if not cluster:
            raise KeyError(f"Unknown cluster_id: {cluster_id}")
        return cluster
