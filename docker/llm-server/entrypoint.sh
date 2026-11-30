#!/bin/sh
# llm-server entrypoint: start Ollama and make sure model "$OLLAMA_MODEL" exists.
#
# Default: pull the base model "$OLLAMA_BASE_MODEL" and register it as "$OLLAMA_MODEL" with the
# CardioAgent system prompt (docker/llm-server/Modelfile). The default name says "base": it is NOT
# fine-tuned. A colleague-provided GGUF in /models (= llm_finetuning/export/ollama, not in git) is
# imported only with OLLAMA_USE_GGUF=true (branch feat/use-colleague-gguf); its provenance is unverified
# (docs/mlops/llm-model-card.md).
# The model lives in the `ollama-data` volume, so the download happens once.
set -e
MODEL="${OLLAMA_MODEL:-qwen2.5-7b-instruct-base}"
BASE="${OLLAMA_BASE_MODEL:-qwen2.5:7b-instruct}"

ollama serve &
SERVER_PID=$!
until ollama list >/dev/null 2>&1; do sleep 1; done

if ollama list | awk 'NR>1{print $1}' | grep -q "^${MODEL}\(:latest\)\?$"; then
  echo ">>> model ${MODEL} already registered"
elif [ "${OLLAMA_USE_GGUF:-false}" = "true" ] && ls /models/*.gguf >/dev/null 2>&1; then
  echo ">>> registering the colleague-provided GGUF from /models (provenance unverified)"
  (cd /models && ollama create "${MODEL}" -f Modelfile)
else
  echo ">>> pulling base model ${BASE} (not fine-tuned) as ${MODEL}"
  ollama pull "${BASE}"
  sed "s|^FROM .*|FROM ${BASE}|" /opt/cardio/Modelfile > /tmp/Modelfile
  ollama create "${MODEL}" -f /tmp/Modelfile
fi
touch /tmp/model-ready
echo ">>> llm-server ready (model ${MODEL})"
wait $SERVER_PID
