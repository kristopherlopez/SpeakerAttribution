# Speaker Attribution

This project is an API scaffold for incrementally improving multimodal
identity resolution for speaker-attributed transcription.

The goal is not only diarisation. The system should learn which real person is
speaking or appearing by combining face evidence, voice evidence, transcript
timing, active-speaker links, and human review.

## Core Idea

```text
video/audio
-> Deepgram transcript + word timestamps
-> pyannote diarisation + speaker segments
-> voice embeddings
-> InsightFace face detections/tracks + face embeddings
-> active speaker links
-> face clusters and speaker clusters
-> candidate identity matches
-> human review
-> verified registry examples
-> future automatic attribution
```

Early on, face identity is expected to be the strongest signal. When a visible
face can be confidently linked to a speech segment, the linked voice segment
becomes a high-value candidate voice example for that person. A reviewer can
confirm it, and only then does it become verified voice-gallery evidence.

Over time, each person accumulates verified voice examples across videos,
microphones, rooms, and speaking conditions. That verified gallery should
eventually support voice-only identification when faces are not visible.

## Important Distinctions

The system keeps these concepts separate:

- `speaker_cluster`: audio segments that sound like the same speaker.
- `face_cluster`: face crops or tracks that look like the same person.
- `identity`: a real-world person, such as Jane Smith.

The matcher is not the diarisation engine. The matcher maps embeddings to known
people:

```text
face embedding  -> likely person
voice embedding -> likely person
```

Every model output is evidence, not truth, until verified by a human.

## Evidence States

The registry separates:

- `candidate` examples: model-suggested matches awaiting review.
- `verified` examples: human-confirmed examples used for future matching.
- `rejected` examples: hard negatives preserved for audit and future reranking.
- `unknown` clusters: first-class unresolved people, not forced into a known identity.

Only `verified` examples are used by the current resolver for positive
nearest-neighbour matching. Candidate and rejected examples are stored, but they
do not train centroids or classifiers.

## Current API

Primary endpoints:

- `POST /people` creates a known person.
- `GET /people` lists known people with verified, candidate, and rejected evidence.
- `POST /people/{person_id}/embeddings` adds an embedding, defaulting to `verified`.
- `POST /resolve` processes media and returns observations, clusters, candidates, and active-speaker links.
- `GET /jobs/{job_id}` returns a previous resolution job.
- `GET /clusters` lists unresolved speaker or face clusters.
- `POST /clusters/{cluster_id}/label` labels a cluster as a real person and can promote its evidence to verified.
- `POST /clusters/{cluster_id}/reject` rejects a candidate cluster, optionally storing hard negatives for a person.
- `POST /clusters/{cluster_id}/merge` merges two same-modality clusters.
- `POST /clusters/{cluster_id}/split` moves selected observations into a new cluster.
- `POST /observations/{observation_id}/review` confirms or rejects one observation for a person.
- `POST /rescore` re-scores older unresolved clusters after the registry changes.

`POST /resolve` accepts:

```json
{
  "media_uri": "file:///recordings/interview-001.mp4"
}
```

The included `DemoMediaProcessor` returns deterministic synthetic voice and face
observations so the API can be exercised before ML integrations are installed.

## Component Plan

| Component | Purpose |
| --- | --- |
| InsightFace | Detect faces, track faces, and generate face embeddings. |
| pyannote | Diarise audio, segment speech, and generate or support voice embeddings. |
| Deepgram | Generate transcripts and word-level timestamps. |
| Human review | Confirm, reject, merge, split, and label identities. |
| Registry | Store verified, candidate, rejected, and unknown identity evidence. |

Implementation adapters should feed the domain model in
`src/identity_resolution/models.py` rather than directly writing identity labels.

## Run Locally

Create an environment and install the API dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
uvicorn identity_resolution.api:app --reload
```

Then open:

```text
http://127.0.0.1:8000/docs
```

Run the core tests:

```powershell
python -m unittest discover -s tests
```

## Production Storage Direction

The current registry is in-memory so the API shape can evolve quickly. Before
real use, move the registry to durable storage:

- Postgres for identities, observations, review events, jobs, and audit history.
- pgvector, Qdrant, Milvus, or Weaviate for verified face and voice embeddings.
- Object storage for source media, face crops, audio snippets, and review assets.

Keep model guesses, human decisions, and training examples separate in storage.
That separation is the main safety rail for an incrementally learning identity
system.

