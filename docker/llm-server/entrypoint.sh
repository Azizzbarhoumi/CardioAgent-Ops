#!/bin/sh
# llm-server entrypoint: start Ollama and make sure model "$OLLAMA_MODEL" exists (idempotent).
#
# OLLAMA_USE_GGUF=false: pull "$OLLAMA_BASE_MODEL" from the Ollama library and register it as
#   "$OLLAMA_MODEL" with /opt/cardio/Modelfile. This is the BASE model: NOT fine-tuned.
# Default (OLLAMA_USE_GGUF=true): import the colleague-provided GGUF mounted read-only at /models after checking its
#   SHA-256 against $GGUF_SHA256 (docs/mlops/llm-model-card.md). Provenance unconfirmed. If the file is
#   missing or the hash differs, nothing is imported and the service stays unhealthy (no silent fallback).
# Models live in the `ollama-data` volume, so the download / import happens once.
set -e
MODEL="${OLLAMA_MODEL:-qwen2.5-7b-instruct-gguf-colleague}"
BASE="${OLLAMA_BASE_MODEL:-qwen2.5:7b-instruct}"
GGUF_FILE="/models/${GGUF_FILE:-Qwen2.5-7B-Instruct.Q4_K_M.gguf}"
EXPECTED_SHA="${GGUF_SHA256:-9099664104a908b7cf3cb08d86e7c0a23868d477d0e7555c1b2f0483722e94e2}"

ollama serve &
SERVER_PID=$!
until ollama list >/dev/null 2>&1; do sleep 1; done

if ollama list | awk 'NR>1{print $1}' | grep -q "^${MODEL}\(:latest\)\?$"; then
  echo ">>> model ${MODEL} already registered"
elif [ "${OLLAMA_USE_GGUF:-true}" = "true" ]; then
  if [ ! -f "${GGUF_FILE}" ]; then
    echo ">>> ERROR: OLLAMA_USE_GGUF=true but ${GGUF_FILE} is missing (place it in llm_finetuning/export/ollama/)"
    wait $SERVER_PID
  fi
  echo ">>> checking SHA-256 of ${GGUF_FILE} (4.4 GB, takes a minute)"
  ACTUAL_SHA=$(sha256sum "${GGUF_FILE}" | awk '{print $1}')
  if [ "${ACTUAL_SHA}" != "${EXPECTED_SHA}" ]; then
    echo ">>> ERROR: SHA-256 mismatch: got ${ACTUAL_SHA}, expected ${EXPECTED_SHA}. Not importing."
    wait $SERVER_PID
  fi
  echo ">>> importing the colleague-provided GGUF as ${MODEL} (provenance unconfirmed)"
  ollama create "${MODEL}" -f /opt/cardio/Modelfile.gguf
else
  echo ">>> pulling base model ${BASE} (not fine-tuned) as ${MODEL}"
  ollama pull "${BASE}"
  sed "s|^FROM .*|FROM ${BASE}|" /opt/cardio/Modelfile > /tmp/Modelfile
  ollama create "${MODEL}" -f /tmp/Modelfile
fi
touch /tmp/model-ready
echo ">>> llm-server ready (model ${MODEL})"
wait $SERVER_PID
