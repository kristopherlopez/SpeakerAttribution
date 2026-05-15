from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from identity_resolution.models import (
    ClusterType,
    EvidenceKind,
    EvidenceStatus,
    Observation,
    ResolveJob,
    ReviewDecision,
)
from identity_resolution.processors import DemoMediaProcessor, MediaProcessor
from identity_resolution.registry import IdentityRegistry
from identity_resolution.resolver import IdentityResolver
from identity_resolution.serialization import (
    cluster_to_dict,
    job_to_dict,
    person_profile_to_dict,
    person_to_dict,
)


class CreatePersonRequest(BaseModel):
    display_name: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)


class AddEmbeddingRequest(BaseModel):
    kind: EvidenceKind
    embedding: list[float] = Field(min_length=1)
    status: EvidenceStatus = EvidenceStatus.VERIFIED


class ResolveMediaRequest(BaseModel):
    media_uri: str = Field(min_length=1)


class LabelClusterRequest(BaseModel):
    person_id: str = Field(min_length=1)
    promote_evidence: bool = True


class RejectClusterRequest(BaseModel):
    person_id: str | None = None


class MergeClustersRequest(BaseModel):
    source_cluster_id: str = Field(min_length=1)


class SplitClusterRequest(BaseModel):
    observation_ids: list[str] = Field(min_length=1)


class ReviewObservationRequest(BaseModel):
    person_id: str = Field(min_length=1)
    decision: ReviewDecision


registry = IdentityRegistry()
resolver = IdentityResolver(registry)
processor: MediaProcessor = DemoMediaProcessor()
jobs: dict[str, ResolveJob] = {}

app = FastAPI(
    title="Multimodal Identity Resolution API",
    version="0.1.0",
    description=(
        "Speaker-attributed transcription API scaffold with known-person registry, "
        "unknown clusters, and human verification."
    ),
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/people", status_code=201)
def create_person(request: CreatePersonRequest) -> dict:
    person = registry.create_person(
        display_name=request.display_name,
        aliases=request.aliases,
        metadata=request.metadata,
    )
    return person_to_dict(person)


@app.get("/people")
def list_people() -> list[dict]:
    return [person_profile_to_dict(profile) for profile in registry.list_people()]


@app.post("/people/{person_id}/embeddings", status_code=204)
def add_person_embedding(person_id: str, request: AddEmbeddingRequest) -> None:
    try:
        registry.add_person_embedding(
            person_id,
            request.kind,
            request.embedding,
            status=request.status,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/resolve", status_code=202)
def resolve_media(request: ResolveMediaRequest) -> dict:
    analysis = processor.process(request.media_uri)
    resolved = resolver.resolve(
        observations=analysis.observations,
        active_speaker_links=analysis.active_speaker_links,
    )
    job = ResolveJob(
        media_uri=request.media_uri,
        observations=resolved,
        active_speaker_links=analysis.active_speaker_links,
    )
    jobs[job.job_id] = job
    return job_to_dict(job)


@app.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Unknown job_id: {job_id}")
    return job_to_dict(job)


@app.get("/clusters")
def list_clusters(
    include_labeled: bool = False,
    cluster_type: ClusterType | None = None,
) -> list[dict]:
    return [
        cluster_to_dict(cluster)
        for cluster in registry.list_clusters(
            include_labeled=include_labeled,
            cluster_type=cluster_type,
        )
    ]


@app.post("/clusters/{cluster_id}/label")
def label_cluster(cluster_id: str, request: LabelClusterRequest) -> dict:
    try:
        cluster = registry.label_cluster(
            cluster_id=cluster_id,
            person_id=request.person_id,
            promote_evidence=request.promote_evidence,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return cluster_to_dict(cluster)


@app.post("/clusters/{cluster_id}/reject")
def reject_cluster(cluster_id: str, request: RejectClusterRequest) -> dict:
    try:
        cluster = registry.reject_cluster(
            cluster_id=cluster_id,
            person_id=request.person_id,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return cluster_to_dict(cluster)


@app.post("/clusters/{cluster_id}/merge")
def merge_clusters(cluster_id: str, request: MergeClustersRequest) -> dict:
    try:
        cluster = registry.merge_clusters(
            target_cluster_id=cluster_id,
            source_cluster_id=request.source_cluster_id,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return cluster_to_dict(cluster)


@app.post("/clusters/{cluster_id}/split", status_code=201)
def split_cluster(cluster_id: str, request: SplitClusterRequest) -> dict:
    try:
        cluster = registry.split_cluster(
            cluster_id=cluster_id,
            observation_ids=request.observation_ids,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return cluster_to_dict(cluster)


@app.post("/observations/{observation_id}/review", status_code=204)
def review_observation(observation_id: str, request: ReviewObservationRequest) -> None:
    observation = _find_observation(observation_id)
    if observation is None:
        raise HTTPException(status_code=404, detail=f"Unknown observation_id: {observation_id}")
    try:
        registry.add_person_example(
            person_id=request.person_id,
            observation=observation,
            status=(
                EvidenceStatus.VERIFIED
                if request.decision == ReviewDecision.CONFIRM
                else EvidenceStatus.REJECTED
            ),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/rescore")
def rescore_unknowns() -> dict:
    return {"candidates": resolver.rescore_unknown_clusters()}


def _find_observation(observation_id: str) -> Observation | None:
    for job in jobs.values():
        for resolved in job.observations:
            if resolved.observation.observation_id == observation_id:
                return resolved.observation
    for cluster in registry.list_clusters(include_labeled=True):
        for observation in cluster.evidence:
            if observation.observation_id == observation_id:
                return observation
    return None
