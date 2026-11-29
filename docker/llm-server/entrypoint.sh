#!/bin/sh
# llm-server entrypoint: start Ollama and make sure model "$OLLAMA_MODEL" exists.
#
# 1. If the fine-tuned GGUF (Colab output, not in git) is present in
#    /models (= llm_finetuning/export/ollama), register it from that Modelfile.
# 2. Otherwise pull the base model "$OLLAMA_BASE_MODEL" and register it under
#    the same name with the CardioAgent system prompt (docker/llm-server/Modelfile).
# The model lives in the `ollama-data` volume, so the download happens once.
set -e
MODEL="${OLLAMA_MODEL:-cardio-qwen}"
BASE="${OLLAMA_BASE_MODEL:-qwen2.5:7b-instruct}"

ollama serve &
SERVER_PID=$!
until ollama list >/dev/null 2>&1; do sleep 1; done

if ollama list | awk 'NR>1{print $1}' | grep -q "^${MODEL}\(:latest\)\?$"; then
  echo ">>> model ${MODEL} already registered"
elif ls /models/*.gguf >/dev/null 2>&1; then
  echo ">>> registering fine-tuned GGUF from /models"
  (cd /models && ollama create "${MODEL}" -f Modelfile)
else
  echo ">>> fine-tuned GGUF not found in /models; pulling base model ${BASE}"
  ollama pull "${BASE}"
  sed "s|^FROM .*|FROM ${BASE}|" /opt/cardio/Modelfile > /tmp/Modelfile
  ollama create "${MODEL}" -f /tmp/Modelfile
fi
touch /tmp/model-ready
echo ">>> llm-server ready (model ${MODEL})"
wait $SERVER_PID
