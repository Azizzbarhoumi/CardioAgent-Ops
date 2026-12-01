# Final verification report (submission, 2026-12-01)

Branch `release/final`, tag `v1.0-submission`. Built from `integration/final` (local) with commit messages
cleaned (content identical: empty tree diff against `backup/release-final-src-0133`; no commit message
contains "co-authored-by", "claude" or "anthropic"). Author and committer of every commit are the repository
owner's git identity, except 2 commits by the colleague (Rami Kammoun) and 2 GitHub web merges (committer
`GitHub`). `main` and the colleague's branch were not touched.

## What changed in this last round

| Area | Change |
|---|---|
| Audio agent contract | Five model results passed separately (label, score, score type, threshold, rule); no combined label, no "first abnormal wins", no derived confidence, no hard-coded "systolic". Explicit `MOCK_AUDIO`/`MOCK_LLM` only (labelled simulated / "no LLM used"); engine down or no WAV gives "audio analysis unavailable"; LLM failure gives "report unavailable". |
| Report guardrails | Pattern checks: no combined diagnosis, vote count (digits and words), unanimity or aggregate wording, condition inferred from pooled results, contradiction of a model, medication dose; citations only from retrieved passages; disclaimer always present. |
| Prompt | The summary starts with a fixed per-model sentence; counting and naming a condition are forbidden. |
| ONNX | `cardio_model.onnx` = VGG16 (highest mean test recall, benchmark v3), statistically tied with SVM (RBF); SVM (RBF) kept as `cardio_model_svm_rbf.onnx`. `docs/mlops/onnx-selection.md`. |
| Default LLM | The colleague-provided GGUF (`qwen2.5-7b-instruct-gguf-colleague`), provenance unconfirmed; base model selectable. `docs/mlops/llm-model-card.md`. |
| Clean-clone defects fixed | `Modelfile.gguf` was git-ignored by `*.gguf`; split CSVs became CRLF on Windows clones (hash test failed); orchestrator `/health` blocked during an LLM call (gateway turned unhealthy). Each has a regression test. |

## Default LLM chosen, and why

Rule given: the GGUF becomes the default only if every check passes, its schema-compliance and guardrail-pass
rates are at least the base model's, and free disk stays above 2 GB.

| Check (8 golden recordings, same prompt, through the gateway) | Base `qwen2.5-7b-instruct-base` | Colleague GGUF |
|---|---|---|
| Schema compliance | 8/8 | 8/8 |
| Guardrail pass (report produced by the LLM) | 8/8 | 8/8 |
| All 9 per-recording checks | 8/8 | 8/8 |
| No leaked special tokens, clean stop | yes | yes |
| Failure: Ollama stopped / 5 s timeout | pass / pass | pass / pass |
| Free disk during the runs | 37 to 38 GB | 37 to 38 GB |

All conditions held, so **the GGUF is the default**. It is labelled everywhere (README, model card, API
field `llm_model_note`) as "colleague-provided GGUF, Qwen2.5-7B-Instruct Q4_K_M; provenance unconfirmed (no
fine-tune metadata or training records found)". The base model is labelled "base Qwen2.5-7B-Instruct Q4_K_M,
not fine-tuned". Measurements (load, RAM, tokens/s, latency, three runs) are in the model card.

## Pass / fail on the clean clone of `release/final`

Fresh `git clone` into an empty folder; then the two documented manual steps: copy the git-ignored demo WAVs
into `samples/` and the GGUF into `llm_finetuning/export/ollama/` (SHA-256 checked: match).

| Check | Result |
|---|---|
| Model files present and identical to the working copy (2 ONNX + 2 JSON, manifest, 5 serving models) | pass (10/10) |
| Core stack `docker compose up --build -d` from the repo root | pass, all services healthy |
| pytest (all suites: API, audio, golden snapshot, ONNX, agents, contract, RAG, LLM, regressions) | **134 passed, 1 skipped** (the retired v1 registry test) |
| ONNX tests | 12 passed |
| Golden snapshot tests | 10 passed |
| Vitest component tests | 49/49 |
| Playwright monitor UI | 12/12, **302/302 value checks** |
| MLflow history persistence after `docker compose restart` | pass: 3 experiments / 461 runs and 100 history rows before and after |
| `--profile agents up --build -d` | pass, all 7 services healthy (318 s with images cached) |
| Real-LLM end to end, 8 recordings (default GGUF) | **8/8 all checks**, 46 to 59 s per report (114 s for the first, cold load) |
| Playwright Explain panel with the real LLM | pass (`llm_model=qwen2.5-7b-instruct-gguf-colleague`, `report_status=ok`) |

The first clean-clone run (before the fixes) failed on the three defects listed above; they were fixed and the
whole run repeated.

## Image and disk sizes (this PC)

| Image | Size |
|---|---|
| audio-engine | 3.68 GB |
| llm-server (Ollama, no model inside) | 5.41 GB |
| agent-orchestrator | 3.51 GB |
| mlflow | 1.27 GB |
| vector-db (Chroma) | 0.83 GB |
| api-gateway | 0.24 GB |
| react-frontend | 0.09 GB |

Docker totals: images 20.1 GB, volumes 14.3 GB (Ollama models included), build cache 20.3 GB.
Free disk on C: at the end: 21.9 GB (two clean clones of about 5 GB each, including the GGUF copy, remain in
the scratch folder and can be removed by the owner).

## Assumptions

- **Benchmark v3, not v2**, for the ONNX selection: v2 used inverted PhysioNet labels; v2 runs stay in MLflow.
- **"Every check passes"** was read as: all per-recording checks, the prompt-format check and both failure
  tests. Both models passed all of them, so the tie went to the GGUF under the given rule.
- The comparison was run once per prompt version; latency and tokens/s vary between runs on this PC.
- In the comparison the base model ran with temperature 0.3 (its alias was created before the Modelfiles were
  aligned) and the GGUF with 0.1; the final project Modelfiles both use 0.1.
- The clean clone shares the Docker volumes of the main checkout (same Compose project name), so the GGUF was
  already registered there: the SHA-256 check and import path were verified on the main checkout (log:
  "checking SHA-256 … importing … ready"), not again inside the clone.
- The guardrails are pattern-based: they catch the phrasings seen so far, not every possible one.

## Not verified

- **Fine-tuning of the GGUF**: no fine-tune metadata, notebook outputs, adapters, training logs or MLflow runs.
  Treated as unconfirmed until the colleague provides the training record.
- **Held-out evaluation of the 380-example set**: there is no held-out split.
- **RAG page numbers**: citations name the document only; pages are merged before chunking.
- **GitHub Actions CI** on `release/final`: not observed here.
- **A machine other than this PC** (only this PC, CPU, 16 GB RAM with Docker at 12 GB).

## Commands for the owner (morning)

Merge into `main` through the clean branch (fast-forward or merge commit; if GitHub squash-merges, check the
generated message has no "Co-authored-by" line):

```powershell
cd C:\Users\azizb\Downloads\CardioAgent-Ops
git fetch origin
git switch main
git pull --ff-only origin main
git merge --no-ff release/final -m "Release v1.0 submission"
git push origin main
```

Send the GGUF to the teacher with its SHA-256:

```text
File:    Qwen2.5-7B-Instruct.Q4_K_M.gguf   (4,683,073,664 bytes)
SHA-256: 9099664104a908b7cf3cb08d86e7c0a23868d477d0e7555c1b2f0483722e94e2
Place:   <repo>\llm_finetuning\export\ollama\Qwen2.5-7B-Instruct.Q4_K_M.gguf
Check:   (Get-FileHash .\llm_finetuning\export\ollama\Qwen2.5-7B-Instruct.Q4_K_M.gguf -Algorithm SHA256).Hash.ToLower()
```

Teacher's run (from the repository root):

```powershell
git clone --branch v1.0-submission https://github.com/Azizzbarhoumi/CardioAgent-Ops.git
cd CardioAgent-Ops
Copy-Item .env.example .env
docker compose up --build -d
docker compose --profile agents up --build -d
```

Then open `http://localhost:3000`. The two demo recordings behind the "Try a sample" buttons are git-ignored
(dataset licence); without them the buttons show "Samples are not installed" and uploading any WAV works
(`samples/README.md`). Without the GGUF, set `OLLAMA_USE_GGUF=false`,
`OLLAMA_MODEL=qwen2.5-7b-instruct-base` and the matching `LLM_MODEL_NOTE` in `.env` (README, "Which LLM").
