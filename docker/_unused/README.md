# docker/_unused

Kept for reference only. **Nothing here is built or referenced by `docker/docker-compose.yml`.**

The canonical layout is one folder per service: `docker/<service>/Dockerfile`.
These files came from the `feat/llm-rag-agents` branch and duplicated that layout
(moved here on 2026-11-28 during the integration merge, nothing was deleted):

| File | Replaced by |
|---|---|
| `Dockerfile.agent-orchestrator` | `docker/agent-orchestrator/Dockerfile` |
| `Dockerfile.api-gateway` | `docker/api-gateway/Dockerfile` (now builds `api_gateway/`) |
| `Dockerfile.audio-engine` | `docker/audio-engine/Dockerfile` |
| `Dockerfile.llm-server` + `ollama/` | `docker/llm-server/` |
| `Dockerfile.mlflow` | `docker/mlflow-server/Dockerfile` |
| `Dockerfile.vector-db` + `vector-db-qdrant-config.yaml` | `docker/vector-db/Dockerfile` (ChromaDB) |

## Qdrant alternative

Compose wires **ChromaDB** only. The Qdrant code is still in the repo and tested
(`rag_engine/vector_store/qdrant_store.py`, `docker/qdrant/config.yaml`, the
in-memory Qdrant tests in `tests/`). To try it, run a Qdrant container and set
`RAG_VECTOR_STORE=qdrant`, `QDRANT_HOST`, `QDRANT_PORT` on the orchestrator.
