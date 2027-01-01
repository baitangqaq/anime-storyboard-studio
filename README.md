# 🎬 Anime Storyboard & Multimodal Asset Studio

A lightweight, zero-bloat local Web workbench for **anime cinematography analysis, visual storytelling storyboard choreography, prompt-to-image QA auditing, and multi-channel creative asset retrieval**.

- **Zero heavy frameworks**: Pure Python stdlib `ThreadingHTTPServer` + `SQLite (WAL)` + `NumPy` + `Pillow` + Vanilla JS.
- **Portable & disk-safe**: All local databases, caches, and exports stay strictly under relative `./data`, `./cache`, `./exports`.
- **Dual-Channel Architecture**:
  - **Channel A (Single-Frame Creative & Prompt Library)**: High-speed streaming PNG metadata parser (NovelAI V3–V5 standard & stealth alpha/RGB chunks, SD WebUI, ComfyUI) + mathematically exact `>=95%` Jaccard duplicate folding (`batch_dedup_scanner.py`) + Multi-Channel RRF Retrieval + 6-Facet Orthogonal Taxonomy (`taxonomy.py`) + VLM semantic audit & visual vectorization (`llm_vision_auditor.py`).
  - **Channel B (Sequential Storyboard & Cinematography Skeletons)**: Large-stage sequence viewer + Contact Sheet generator + reusable IP-agnostic Action Block skeletons (`scale / yaw / pitch / layout / beat / state_in → state_out`).
  - **Online Gallery & Multi-Source Importer**: Multi-strategy backend image proxy with disk caching (`Safebooru / Danbooru / Yande.re`, `Pixiv`, `X/Twitter`) + companion Edge MV3 extension (`edge_pixiv_x_grabber/`).

## Quick Start

```bash
pip install -r requirements.txt
python server.py --port 8765
```

Open `http://127.0.0.1:8765` in your browser. A 24-entry SFW cinematography sample codex is pre-loaded from `sample_data/demo_codex.jsonl` so you can test RRF retrieval and 6-facet filtering immediately.

## Architecture & Optimization RFC

See [`docs/ARCHITECTURE_RFC_FOR_ASTRA.md`](docs/ARCHITECTURE_RFC_FOR_ASTRA.md) for our active technical discussion on:
1. **Intra-topic differentiation ("同题差异化")** across 23k+ unstructured multimodal creative assets (comparing RQ-VAE Semantic IDs, Disentangled SAE, MAP-Elites + DPP, and LLM Contrastive Concept Induction).
2. **Multi-layer low-cost annotation pipeline** (L0 deterministic → L1 local debiased geometry embeddings → L2 active-learning VLM audit → L3 sequential camera-transition graphs).
3. **Engineering optimization targets** for `retriever_a.py`, `studio_db.py`, `server.py`, and `static/index.html`.

## Repository Structure

```text
├── server.py                 # ThreadingHTTPServer API & static host
├── studio_db.py              # SQLite WAL schema & portable config
├── taxonomy.py               # 6-Facet MECE cinematography taxonomy
├── retriever_a.py            # Multi-channel RRF + relative-percentile + MMR engine
├── meta_parser.py            # PNG/WebP/Stealth LSB metadata & tag extractor
├── batch_dedup_scanner.py    # Streaming PNG header scanner & exact Jaccard dedup
├── llm_vision_auditor.py     # OpenAI-compatible VLM QA & vector pipeline
├── media_importer.py         # Multi-site Booru / Pixiv / X importer & caching proxy
├── capsule_builder.py        # Storyboard context capsule Markdown exporter
├── static/index.html         # Multi-tab local Web UI
├── edge_pixiv_x_grabber/     # Companion Edge Manifest V3 browser extension
├── sample_data/              # Clean synthetic SFW sample codex
└── docs/                     # Architecture RFC & design specs
```
