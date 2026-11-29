# ──────────────────────────────────────────────
# Service 1: llm-server (Ollama). Serves the QLoRA fine-tuned GGUF when it is
# exported to llm_finetuning/export/ollama, otherwise a pulled base model.
# ──────────────────────────────────────────────
FROM ollama/ollama:0.12.6

COPY docker/llm-server/Modelfile /opt/cardio/Modelfile
COPY docker/llm-server/entrypoint.sh /opt/cardio/entrypoint.sh
RUN sed -i 's/\r$//' /opt/cardio/entrypoint.sh && chmod +x /opt/cardio/entrypoint.sh

EXPOSE 11434
# Healthy only once the model is registered (first start downloads it).
HEALTHCHECK --interval=20s --timeout=10s --start-period=1800s --retries=5 \
    CMD test -f /tmp/model-ready && ollama list >/dev/null || exit 1

ENTRYPOINT ["/opt/cardio/entrypoint.sh"]
