# Notice & Attribution

`multimodal-video-search` is an independent engineering implementation inspired by the retrieval architecture introduced in:

> **Video-RAG: Visually-aligned Retrieval-Augmented Long Video Comprehension**
> Reference: `arXiv:2411.13093` (`https://github.com/Leon1207/Video-RAG-master`)

## Key Architectural Differences

1. Self-contained pipeline targeting Russian and multilingual video corpora with cached JSON extraction artifacts and reproducible `Qdrant` indexing.
2. Replaces raw video-frame VLM prompting at answer time with local feature extraction (`Whisper Turbo` parallel chunked ASR, `EasyOCR` Cyrillic/Latin text extraction, and `BLIP-base` + `spaCy` visual scene captions) paired with text-grounded synthesis via `Gemini API`.
3. Uses `Qwen/Qwen3-Embedding-0.6B` (`1024`-d) via local PyTorch (`CUDA` / Apple `MPS` / `CPU`) or `HuggingFace TEI`.
4. Implements modality-routed late fusion (`Max-per-Modality` and Reciprocal Rank Fusion `RRF`) and an asynchronous `FastAPI` + SSE web player interface.

## Third-Party Component Licenses

- **FastAPI / Uvicorn**: MIT License / BSD-3-Clause
- **Qdrant Client**: Apache License 2.0
- **EasyOCR**: Apache License 2.0
- **OpenAI Whisper**: MIT License
- **Hugging Face Transformers**: Apache License 2.0
- **spaCy**: MIT License
