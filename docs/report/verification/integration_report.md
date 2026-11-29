# Integration report: `feat/llm-rag-agents` into `integration/final` (2026-11-29)

Branch `integration/final` = `backup/pre-merge-2026-11-28` (tag `pre-merge-2026-11-28`) + `--no-ff` merge of
`origin/feat/llm-rag-agents` (merge commit `b5cb50c`) + wiring commits. Nothing pushed; `main` and the
colleague's branch untouched.

## Test results

| Suite | Where | Result |
|---|---|---|
| pytest (all: API, audio, golden v2 snapshot, agents, LLM, RAG, new gateway + Chroma tests) | local `.venv` | **82 passed, 1 skipped** (skip is the retired v1 registry test), 68% line coverage |
| Baseline pytest on the merge before wiring | local `.venv` | 77 passed, 1 skipped |
| Vitest component tests | local | **42/42 passed** (lines 87%, statements 77%) |
| Playwright `monitor_v3` value checks | clean clone, `docker compose up --build -d` | **12/12 tests, 302/302 value checks OK** |
| Restart persistence (`docker compose restart`) | clean clone | 3 experiments / 256 runs before and after; `/benchmark` payload identical |
| Agents profile health | clean clone, `--profile agents` | all 7 services healthy |
| Gateway `/health` | | ok, both upstreams 200 |
| Gateway `/analyze_pcg` | | 5 model predictions identical to the direct API |
| Gateway `/explain` (RAG + LLM) | | 200; 3 ESC 2025 passages with source + score; real Ollama `/api/chat` call (14 s) |

No assertion of the existing suites was edited.

## Image sizes

| Image | Size |
|---|---|
| audio-engine (TensorFlow, no PyTorch/PEFT: checked) | 3.45 GB |
| mlflow | 1.27 GB |
| react-frontend | 93 MB |
| vector-db (chromadb/chroma:1.5.9) | 826 MB |
| llm-server (ollama/ollama:0.12.6) | 5.41 GB |
| agent-orchestrator (CPU PyTorch, sentence-transformers, LangGraph) | 3.51 GB |
| api-gateway | 238 MB |

## First start and resources (agents profile)

- The fine-tuned GGUF is **not in git** (Colab output). `llm-server` pulls `OLLAMA_BASE_MODEL` once into `ollama-data`:
  `qwen2.5:1.5b-instruct` = 986 MB (pull took 6 m 19 s here); `qwen2.5:7b-instruct` ≈ 4.7 GB.
- Cold `docker compose --profile agents up --build -d`: 12 m 28 s on this machine (core images already built).
- First `/explain`: 5 m 30 s (parses both ESC PDFs, downloads the embedding model, indexes Chroma). Later: ~12 s.
- RAM in use with 1.5B model: orchestrator 1.4 GB, llm-server 1.6 GB, mlflow 1.8 GB, audio-engine 0.6 GB, rest < 0.1 GB.
  With 7B add ~5 GB for llm-server.
- Disk: about 25 GB free for a fresh machine (images ~15 GB + model + build headroom).

## Bugs found and fixed during verification

- Windows checkouts (`core.autocrlf=true`) turned `docker/react-frontend/40-runtime-config.sh` into CRLF, so the
  React container restart-looped in a clean clone. Fixed with `.gitattributes` (`*.sh eol=lf`) and a CR-strip in the Dockerfile.
- Colleague's compose: orchestrator listened on 8004 but was published on 8001; vector-db Dockerfile was Qdrant while
  compose mounted a Chroma volume; llm-server would fail because the GGUF is absent; ESC PDFs were excluded from the
  image by `.dockerignore`. All fixed (see commit `7f9330e`).

## Not verified / assumptions

- 7B model not run locally (Docker has 8 GB RAM here); 1.5B used. The teacher default stays 7B.
- The `docker/llm-server` GGUF path (fine-tuned model present) is untested: no GGUF exists yet.
- The GitHub Actions workflow was not executed (nothing pushed). It is written to pass on a clean checkout.
- Sample-button wavs (`samples/*.wav`) are git-ignored by design; a clean clone needs them copied in
  (see `samples/README.md`), otherwise 10 of the 12 Playwright tests fail on missing files.
- RAG retrieval quality: hits are real ESC passages but sometimes reference-list chunks; worth filtering bibliographies.
