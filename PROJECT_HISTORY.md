# Project History

Evolution from initial literature review to a standalone, domain-agnostic multimodal video retrieval engine:

1. **Stage 1 - Literature Review**: Analysis of *Video-RAG: Visually-aligned Retrieval-Augmented Long Video Comprehension* (`arXiv:2411.13093`) and collection of public short-form demonstration clips.
2. **Stage 2 - Hackathon Prototype (2026)**: Initial multi-window (`30/10`, `59/15`, `90/30` s) search prototype developed during the joint ITMO x Central University AI hackathon for a consumer video-streaming search track.
3. **Stage 3 - Domain-Agnostic Decoupling**: Complete removal of competition-specific schemas and external metadata dependencies; introduction of JSON feature artifact caching for deterministic re-indexing on arbitrary local video files.
4. **Stage 4 - `multimodal-video-search` Architecture**: Unified `VideoRAGPipeline` built on `Qwen3-Embedding-0.6B`, `Whisper Turbo`, `EasyOCR`, and `BLIP-base`, asynchronous `FastAPI` + SSE player UI, and a `50`-query / `31`-video ablation benchmark comparing `ASR-only`, `Sum`, `RRF`, and modality-routed `Max-per-Modality` fusion.
