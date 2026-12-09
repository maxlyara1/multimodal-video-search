# Multimodal Video Search (Video-RAG)

[![CI](https://github.com/maxlyara1/multimodal-video-search/actions/workflows/ci.yml/badge.svg)](https://github.com/maxlyara1/multimodal-video-search/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector_Search-DC244C)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Multimodal semantic video retrieval and grounded question-answering pipeline over speech transcripts (`Whisper Turbo`), on-screen text (`EasyOCR`), and visual frame descriptions (`BLIP-base` + `spaCy`), indexed in `Qdrant` with `Qwen/Qwen3-Embedding-0.6B` and served via an asynchronous `FastAPI` + SSE web player.

---

## 1. Problem Statement

Metadata-only video search fails whenever the target concept appears strictly inside spoken dialogue, slide/code text on screen, or silent visual actions. This system implements content-level temporal localization and grounded answer synthesis across three complementary modalities:

- **Speech (`ASR`)**: Segment-level Russian/multilingual audio transcription via local `OpenAI Whisper` (`turbo`) with parallel chunked decoding.
- **On-Screen Text (`OCR`)**: Frame sampling (`every 5.0 s`) and Cyrillic/Latin text extraction via `EasyOCR` (`min_confidence = 0.30`).
- **Visual Scene Descriptions**: Frame captioning via `Salesforce/blip-image-captioning-base` paired with `spaCy` (`en_core_web_sm`) entity and relation extraction.

Given a natural-language query, the pipeline decomposes the query by modality, retrieves and fuses candidate temporal intervals, and synthesizes a timestamp-grounded answer.

---

## 2. System Architecture

Adapted from **Video-RAG ([arXiv:2411.13093](https://arxiv.org/abs/2411.13093))** for local feature extraction (`CUDA` / Apple `MPS` / `CPU`) and hybrid vector search:

```mermaid
flowchart TD
    Q[User Query] --> D[Modality Query Decomposer: Gemini]
    D --> R[Modality Sub-Queries & Active Modality Routing]

    V[Video Stream] --> AUX[Feature Extraction: Whisper + EasyOCR + BLIP]
    AUX --> EMB[Qwen3-Embedding-0.6B: 1024-d Vectors]
    EMB --> DB[(Qdrant Collections: ASR, OCR, Visual)]

    R --> RET[Per-Modality Top-K Retrieval]
    DB --> RET
    RET --> FUS[Late Fusion: Max-per-Modality / RRF + Window Merging]
    FUS --> GEN[Grounded Answer Synthesis with Timestamps]
```

Key architectural choices (`src/pipeline.py`, `configs/config.yaml`):
1. **Query Decomposition & Modality Routing**: Instead of querying every index indiscriminately, the query analyzer generates modality-specific sub-queries (`speech` vs. `visual/OCR`) and suppresses irrelevant modalities before score fusion.
2. **Dense Indexing (`Qwen/Qwen3-Embedding-0.6B`)**: Extracted ASR segments, OCR strings, and visual captions are embedded into `1024`-dimensional vectors (`HuggingFace TEI` or local PyTorch `MPS`/`CUDA`) and persisted in separate `Qdrant` collections along with JSON feature artifacts (`data/artifacts/`) for fast index reconstruction.
3. **Late Fusion (`Max-per-Modality` vs. `RRF` vs. `Sum`)**: Candidate intervals (`per_modality_top_k = 12`, `merge_gap_sec = 6.0`) are combined using weighted `Max-per-Modality` (`asr = 1.0`, `ocr = 0.8`, `visual = 0.7`) or Reciprocal Rank Fusion (`rrf_k = 60`).

---

## 3. Empirical Evaluation (`N = 50` Queries Across `31` Videos)

Evaluated on the reproducible `benchmark/` suite (`31` videos covering tutorials, cooking, vlogs, and technical demos; `50` queries: `20` speech, `10` OCR, `20` visual). To isolate retrieval and fusion quality from external LLM API variance, `benchmark/tasks.json` uses fixed per-query modality decompositions (`asr_query`, `ocr_query`, `visual_query`) and evaluates **video-level `Hit@K`** across the `31`-video corpus:

| Retrieval & Fusion Strategy | Modality Selection | Video-Level `Hit@1` | Video-Level `Hit@3` | Mean Local Search Latency (`s`) |
| :--- | :---: | :---: | :---: | :---: |
| `asr_only` (Speech Transcripts Baseline) | Speech only | `66.0%` | `80.0%` | `0.29` |
| `multimodal_sum` (Score Sum) | Fixed per query | `70.0%` | `94.0%` | `0.41` |
| `multimodal_max_norouting` (Max-per-Modality, All Modalities Active) | None | `76.0%` | `88.0%` | `0.66` |
| `multimodal_rrf` (Reciprocal Rank Fusion) | Fixed per query | `88.0%` | `94.0%` | `0.40` |
| **`multimodal_max` (Max-per-Modality)** | **Fixed per query** | **`90.0%`** | **`96.0%`** | **`0.42`** |

Combining active modality selection with `Max-per-Modality` late fusion lifts video-level `Hit@1` by **`+24.0 percentage points`** over the speech-only baseline (`66.0% -> 90.0%`) and **`+14.0 percentage points`** over unrouted max-score fusion (`76.0% -> 90.0%`). End-to-end automated routing via Gemini is excluded from this isolated benchmark; manual query-tuning variants that risked target-corpus leakage were explicitly rejected (see [`benchmark/rejected_query_tuning_experiment.md`](benchmark/rejected_query_tuning_experiment.md)). Detailed per-query breakdowns are recorded in [`benchmark_results.md`](benchmark_results.md) and [`metrics.json`](metrics.json).

---

## 4. Web Player UI

The local `FastAPI` + SSE web interface supports drag-and-drop video ingestion with live background extraction logs, semantic search with automatic timestamp seeking, and grounded multimodal evidence cards (shown below on the Russian demo corpus):

![Multimodal Video Search Web UI](static/mvp_ui_screenshot.png)

---

## 5. Repository Structure

```text
multimodal-video-search/
|-- app.py                         # FastAPI backend with SSE ingestion logs & search endpoints
|-- static/                        # Web video player UI with timestamp jump & drag-and-drop upload
|-- configs/config.yaml            # Extraction, embedding, Qdrant, fusion, and LLM parameters
|-- src/
|   |-- pipeline.py                # End-to-end VideoRAGPipeline coordinator
|   |-- modules/                   # asr.py (Whisper), ocr.py (EasyOCR), visual.py (BLIP + spaCy)
|   |-- retrieval/                 # Qdrant store, local PyTorch & HuggingFace TEI embedders
|   '-- generation/                # Query decomposition & grounded answer generation (Gemini API)
|-- scripts/
|   |-- reindex_from_artifacts.py  # Rebuilds Qdrant collections from cached JSON feature artifacts
|   |-- run_benchmark.py           # Reproduces Hit@1 / Hit@3 evaluation on benchmark/tasks.json
|   |-- build_index.py             # Indexes raw video files end-to-end
|   '-- smoke_test.py              # Offline/online pipeline sanity checks
'-- benchmark/                     # dataset_manifest.json (31 videos) & tasks.json (50 queries)
```

---

## 6. Quickstart & Reproducible Benchmark

### Installation

```bash
git clone https://github.com/maxlyara1/multimodal-video-search.git
cd multimodal-video-search

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

cp .env.example .env
# Populate GOOGLE_API_KEYS in .env for query decomposition / answer generation
```

### Launch Interactive Web Application

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

### Index Your Own Videos or Reproduce Benchmark

Source video files (`data/videos/`) and cached JSON feature artifacts (`data/artifacts/`) are `.gitignore`d for copyright and repository size hygiene. To index your own local `.mp4` videos end-to-end (extraction + `Qdrant` indexing):

```bash
PYTHONPATH=. EMBEDDING_BACKEND=local python scripts/build_index.py
```

If cached JSON feature artifacts matching `benchmark/dataset_manifest.json` are present in `data/artifacts/`, rebuild the `Qdrant` collections and reproduce the `50`-query evaluation directly:

```bash
PYTHONPATH=. EMBEDDING_BACKEND=local python scripts/reindex_from_artifacts.py
PYTHONPATH=. EMBEDDING_BACKEND=local python scripts/run_benchmark.py
```

### Docker

```bash
docker build -t multimodal-video-search .
docker run -p 8000:8000 --env-file .env multimodal-video-search
```

---

## 7. Provenance & Attribution

- Architectural concepts build upon **Video-RAG: Visually-aligned Retrieval-Augmented Long Video Comprehension** ([arXiv:2411.13093](https://arxiv.org/abs/2411.13093), see [`NOTICE.md`](NOTICE.md)).
- Originated as a streaming-platform hackathon prototype (joint ITMO x Central University AI track, 2026) and was subsequently re-architected from scratch as a standalone, domain-agnostic system with zero proprietary data or external platform dependencies. See [`CONTRIBUTORS.md`](CONTRIBUTORS.md) and [`PROJECT_HISTORY.md`](PROJECT_HISTORY.md).

---

## License

MIT License. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
