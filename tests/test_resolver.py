import unittest

from identity_resolution.models import (
    ActiveSpeakerLink,
    EvidenceKind,
    EvidenceStatus,
    IdentityStatus,
    Observation,
)
from identity_resolution.registry import IdentityRegistry
from identity_resolution.resolver import IdentityResolver


class IdentityResolverTests(unittest.TestCase):
    def test_verified_gallery_match_returns_candidate_not_truth(self):
        registry = IdentityRegistry()
        person = registry.create_person("Ada Lovelace")
        registry.add_person_embedding(person.person_id, EvidenceKind.VOICE, [1.0, 0.0, 0.0])

        resolver = IdentityResolver(registry, candidate_match_threshold=0.8)
        result = resolver.resolve(
            [Observation(kind=EvidenceKind.VOICE, embedding=[0.98, 0.02, 0.0])]
        )

        self.assertEqual(result[0].status, IdentityStatus.CANDIDATE)
        self.assertIsNone(result[0].person_id)
        self.assertEqual(result[0].candidate_person_id, person.person_id)
        self.assertEqual(result[0].label, "Ada Lovelace")
        self.assertIsNone(result[0].cluster_id)

    def test_unknown_observations_are_clustered_before_human_labeling(self):
        registry = IdentityRegistry()
        resolver = IdentityResolver(registry, cluster_match_threshold=0.7)

        first = resolver.resolve([Observation(kind=EvidenceKind.VOICE, embedding=[0.0, 1.0, 0.0])])
        second = resolver.resolve([Observation(kind=EvidenceKind.VOICE, embedding=[0.0, 0.95, 0.05])])

        self.assertEqual(first[0].cluster_id, second[0].cluster_id)
        self.assertEqual(len(registry.list_clusters()), 1)
        self.assertEqual(len(registry.list_clusters()[0].observation_ids), 2)

    def test_labeling_cluster_promotes_evidence_to_person_registry(self):
        registry = IdentityRegistry()
        resolver = IdentityResolver(registry)
        person = registry.create_person("Grace Hopper")

        unknown = resolver.resolve([Observation(kind=EvidenceKind.FACE, embedding=[0.0, 0.0, 1.0])])
        registry.label_cluster(unknown[0].cluster_id, person.person_id)

        known = resolver.resolve([Observation(kind=EvidenceKind.FACE, embedding=[0.0, 0.0, 0.99])])

        self.assertEqual(known[0].candidate_person_id, person.person_id)
        self.assertEqual(known[0].label, "Grace Hopper")
        self.assertEqual(
            len(registry.list_person_examples(person.person_id, EvidenceStatus.VERIFIED)),
            1,
        )

    def test_candidate_examples_are_not_used_for_future_matching(self):
        registry = IdentityRegistry()
        person = registry.create_person("Katherine Johnson")
        registry.add_person_embedding(
            person.person_id,
            EvidenceKind.VOICE,
            [1.0, 0.0, 0.0],
            status=EvidenceStatus.CANDIDATE,
        )

        resolver = IdentityResolver(registry, candidate_match_threshold=0.8)
        result = resolver.resolve(
            [Observation(kind=EvidenceKind.VOICE, embedding=[0.99, 0.01, 0.0])]
        )

        self.assertIsNone(result[0].candidate_person_id)
        self.assertIsNotNone(result[0].cluster_id)

    def test_rejected_examples_are_stored_as_hard_negatives(self):
        registry = IdentityRegistry()
        person = registry.create_person("Margaret Hamilton")
        observation = Observation(kind=EvidenceKind.FACE, embedding=[0.0, 1.0, 0.0])

        registry.add_person_example(person.person_id, observation, EvidenceStatus.REJECTED)

        rejected = registry.list_person_examples(person.person_id, EvidenceStatus.REJECTED)
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0].observation_id, observation.observation_id)

    def test_active_speaker_link_creates_voice_candidate_from_face_candidate(self):
        registry = IdentityRegistry()
        person = registry.create_person("Dorothy Vaughan")
        registry.add_person_embedding(person.person_id, EvidenceKind.FACE, [1.0, 0.0, 0.0])
        face = Observation(kind=EvidenceKind.FACE, embedding=[0.99, 0.01, 0.0])
        voice = Observation(kind=EvidenceKind.VOICE, embedding=[0.0, 1.0, 0.0])
        link = ActiveSpeakerLink(
            face_observation_id=face.observation_id,
            voice_observation_id=voice.observation_id,
            score=0.9,
        )

        resolver = IdentityResolver(registry, candidate_match_threshold=0.8)
        result = resolver.resolve([face, voice], active_speaker_links=[link])
        voice_result = next(item for item in result if item.observation.observation_id == voice.observation_id)

        self.assertEqual(voice_result.status, IdentityStatus.CANDIDATE)
        self.assertEqual(voice_result.candidate_person_id, person.person_id)
        self.assertIsNotNone(voice_result.cluster_id)


if __name__ == "__main__":
    unittest.main()
