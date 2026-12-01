# LLM model card: colleague's GGUF

> **To be confirmed by colleague:** training run (Colab notebook run / logs / loss curve), dataset version
> (the 380-example set, `llm_finetuning/dataset/processed/cardio_instructions.jsonl`), merge method (LoRA
> merged into the base, then quantized), and date.

## File

| | |
|---|---|
| Path (not in git) | `llm_finetuning/export/ollama/Qwen2.5-7B-Instruct.Q4_K_M.gguf` |
| Size | 4,683,073,664 bytes (4.36 GiB) |
| SHA-256 | `9099664104a908b7cf3cb08d86e7c0a23868d477d0e7555c1b2f0483722e94e2` |
| File date on this PC | 2026-11-30 22:17 (local) |

Verify on another machine (PowerShell):

```powershell
(Get-FileHash .\llm_finetuning\export\ollama\Qwen2.5-7B-Instruct.Q4_K_M.gguf -Algorithm SHA256).Hash.ToLower()
```

## GGUF metadata (read with the `gguf` Python package)

| Key | Value |
|---|---|
| general.architecture | qwen2 |
| general.name | `Gguf` |
| general.quantized_by | Unsloth |
| general.repo_url | https://huggingface.co/unsloth |
| general.size_label | 7.6B |
| general.file_type | 15 (= Q4_K_M); tensors: 169 Q4_K, 29 Q6_K, 141 F32 (339 total) |
| context length | 32768 |
| layers / embedding / heads (kv) | 28 / 3584 / 28 (4) |
| eos / padding token id | 151645 (`<|im_end|>`) / 151654 |
| sampling defaults | temp 0.7, top_p 0.8, top_k 20, repeat penalty 1.05 |
| chat template | embedded Qwen2.5 ChatML template (2507 chars) |
| general.finetune, general.base_model.* | **absent** |

## Provenance: what is and is not evidence of fine-tuning

| Evidence looked for | Found? |
|---|---|
| `general.finetune` / `general.base_model.*` metadata | No |
| Colab notebook outputs (`llm_finetuning/notebooks/finetune_colab.ipynb`) | No: 7 cells, 0 outputs saved |
| Training logs, `trainer_state.json`, LoRA adapter files | No (`llm_finetuning/artifacts/` is empty) |
| MLflow runs for the LLM (loss curves) | No: MLflow has only `audio_benchmark` and `inference_logs` |
| Commit tying this file to a training run | No (the file is not in git; last `llm_finetuning/` commits are the pipeline code, 2026-11-28) |
| Held-out split of the 380 examples | No: all 380 rows have the same keys and no split field; the training script uses all of them |

**Conclusion:** the file is a Qwen2.5-7B-Instruct–architecture model quantized to Q4_K_M by Unsloth tooling.
`quantized_by: Unsloth` and the name `Gguf` are at best a hint of a local Unsloth export: Unsloth also publishes
quantized base models. **Nothing in the file or the repository proves it is fine-tuned.** Until the colleague
provides the training record above, treat it as "colleague-provided Qwen2.5-7B-Instruct Q4_K_M, fine-tuning
unconfirmed".

## How it is served

- Ollama name **`qwen2.5-7b-instruct-gguf-colleague`** (default since 2026-12-01). Every `/explain` response
  carries `llm_model` and `llm_model_note` = "colleague-provided GGUF, Qwen2.5-7B-Instruct Q4_K_M; provenance
  unconfirmed (no fine-tune metadata or training records found)".
- `docker/llm-server/Modelfile.gguf`: `FROM /models/Qwen2.5-7B-Instruct.Q4_K_M.gguf`, Qwen2.5 ChatML template,
  stop `<|im_end|>` and `<|endoftext|>`, temperature 0.1, top_p 0.8, num_ctx 4096, a system prompt that matches
  the guardrails (explain, never diagnose, no doses, disclaimer). The agent also sends its own system prompt.
- The file is mounted read-only (`llm_finetuning/export/ollama/` → `/models`), never copied into an image.
  `docker/llm-server/entrypoint.sh` checks the SHA-256 against `GGUF_SHA256` before `ollama create`, skips
  if the model already exists, and imports nothing if the file is missing or the hash differs. Verified live:
  the log shows the check, the import, and the model registered.
- The base model stays selectable: `OLLAMA_USE_GGUF=false`, `OLLAMA_MODEL=qwen2.5-7b-instruct-base`,
  `LLM_MODEL_NOTE=base Qwen2.5-7B-Instruct Q4_K_M (Ollama library), not fine-tuned`.

## Measurements and side-by-side with the base model (observation, not proof of fine-tuning)

Same PC (CPU only, Docker limited to 12 GB RAM), same 8 golden recordings (4 PASCAL, 4 PhysioNet, both
classes), same question, through the api-gateway `/explain`. Checks are computed by
`scripts/verify_llm_e2e.py` independently of the agent's own guardrails. One run per model per prompt
version: the latency and tokens/s figures vary between runs on this PC (base: 5.9 then 3.1 tokens/s).

| | Base `qwen2.5-7b-instruct-base` | Colleague GGUF |
|---|---|---|
| Cold load (Ollama `load_duration`) | 32 s, 32 s, 20 s (3 runs) | 16 s, 14 s, 12 s (3 runs) |
| RAM of llm-server after load (`docker stats`) | 6.1 to 6.4 GiB | 5.2 to 5.9 GiB |
| Generation speed (tokens/s) | 5.9, 5.8, 3.1 | 8.5, 9.1, 9.1, 9.3 |
| Leaked special tokens / clean stop | none / stop | none / stop |
| Valid JSON with the agent's system prompt **without** Ollama's JSON mode | no (3/3 runs) | yes (3/3 runs) |
| Run 1 (first guardrails): report produced and all checks pass | 7/8 | 8/8 |
| Run 2 (stricter guardrails, before the prompt fix) | 3/8 | 2/8 |
| Run 3 (final prompt + guardrails): schema / guardrail pass / all checks | **8/8 / 8/8 / 8/8** | **8/8 / 8/8 / 8/8** |
| Run 3 latency per report | 47 to 73 s | 46 to 66 s |
| Final default wiring (`Modelfile.gguf`, SHA check), 8 recordings | n/a | **8/8**, 46 to 66 s (147 s incl. cold load) |
| Failure: Ollama stopped / 5 s timeout | "report unavailable", 5 results kept / same | same / same |

Run 1 accepted summaries that counted votes ("four indicating abnormality and one normal"); the guardrail was
tightened (run 2), then the prompt was given a fixed per-model opening sentence (run 3). Raw logs:
`docs/report/verification/llm_side_by_side_*.txt`, `llm_e2e_*.md`, `llm_failures_*.md`.

What the comparison does **not** show: whether the GGUF was fine-tuned. It returns valid JSON without JSON mode
and runs faster, but a different quantization or a different template could also explain that.
There is **no held-out part** of the 380-example instruction set (all rows go to training), so no
schema-compliance rate on held-out examples could be measured, and **no training-loss evidence** exists in
MLflow or in the repository.

## Limits that apply to any LLM used here

- The report guardrails (`agents/shared/report_guardrails.py`) are pattern-based checks: they catch the common
  phrasings of a combined diagnosis, a contradiction, a dose or an unsupported citation, not every possible one.
- RAG citations name the document only, with no page numbers: the PDF pages are merged before chunking.
